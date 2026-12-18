//! Agent Client Protocol (ACP) JSON-RPC 2.0 server running over any `AsyncBufRead + AsyncWrite`
//! (isolating stdout strictly for JSON-RPC frames; RFC-0001 §4.4 Slot 6).

use crate::protocol::{
    map_engine_event_to_acp, AcpAgentCapabilities, AcpClientCapabilities, AcpError, AgentInfo,
    CancelParams, CancelResult, ForkSessionParams, ForkSessionResult, InitializeParams,
    InitializeResult, JsonRpcError, JsonRpcNotification, JsonRpcRequest, JsonRpcResponse,
    LoadSessionParams, LoadSessionResult, NewSessionParams, NewSessionResult, PromptParams,
    PromptResult, SteeringParams, SteeringResult, ACP_PROTOCOL_VERSION, ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_PARSE, JSONRPC_VERSION, MAX_ACP_LINE_BYTES,
};
use async_trait::async_trait;
use oms_contracts::{
    BranchId, EffectLifecycleState, EngineEvent, LeaseEpoch, LogicalCallId, ProviderFinishReason,
    RunId, SessionId, ToolOutcome, ToolOutput, ToolProgressUpdate, ToolResultBlock, TurnId,
};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::{mpsc, Mutex};

/// Backend port invoked by [`AcpServer`] to execute ACP session operations against an OMS runtime.
#[async_trait]
pub trait AcpSessionBackend: Send + Sync {
    async fn new_session(&self, params: NewSessionParams) -> Result<NewSessionResult, AcpError>;
    async fn load_session(&self, params: LoadSessionParams) -> Result<LoadSessionResult, AcpError>;
    async fn fork_session(&self, params: ForkSessionParams) -> Result<ForkSessionResult, AcpError>;
    async fn prompt(
        &self,
        params: PromptParams,
        event_tx: mpsc::Sender<EngineEvent>,
    ) -> Result<PromptResult, AcpError>;
    async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError>;
    async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError>;
}

/// JSON-RPC 2.0 server speaking ACP over arbitrary `AsyncBufRead + AsyncWrite` streams.
///
/// Writes strictly newline-delimited JSON-RPC 2.0 frames to `writer` (never polluting stdout
/// with diagnostic logs) and enforces [`MAX_ACP_LINE_BYTES`] per inbound frame.
pub struct AcpServer<B: AcpSessionBackend> {
    backend: Arc<B>,
    agent_info: AgentInfo,
    agent_capabilities: AcpAgentCapabilities,
    initialized: bool,
    client_capabilities: AcpClientCapabilities,
}

impl<B: AcpSessionBackend> AcpServer<B> {
    /// Create a new ACP JSON-RPC 2.0 server backed by `backend`.
    pub fn new(backend: Arc<B>) -> Self {
        Self {
            backend,
            agent_info: AgentInfo {
                name: "oms-frontend-acp".to_owned(),
                version: env!("CARGO_PKG_VERSION").to_owned(),
            },
            agent_capabilities: AcpAgentCapabilities::default(),
            initialized: false,
            client_capabilities: AcpClientCapabilities::default(),
        }
    }

    /// Return the negotiated IDE client capabilities recorded during `initialize`.
    pub fn client_capabilities(&self) -> &AcpClientCapabilities {
        &self.client_capabilities
    }

    /// Serve newline-delimited JSON-RPC 2.0 requests from `reader` until EOF,
    /// writing responses and `session/update` notifications strictly to `writer`.
    pub async fn serve<R, W>(&mut self, mut reader: R, writer: W) -> Result<(), AcpError>
    where
        R: AsyncBufRead + Unpin + Send,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let writer = Arc::new(Mutex::new(writer));
        let mut line = String::new();

        loop {
            line.clear();
            let bytes_read = read_bounded_line(&mut reader, &mut line, MAX_ACP_LINE_BYTES).await?;
            if bytes_read == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
                Ok(r) => r,
                Err(e) => {
                    let err_resp = JsonRpcResponse::err(
                        crate::protocol::JsonRpcId::Number(0),
                        JsonRpcError {
                            code: ERR_PARSE,
                            message: format!("invalid JSON-RPC frame: {e}"),
                            data: None,
                        },
                    );
                    write_json_line(&writer, &err_resp).await?;
                    continue;
                }
            };

            if req.jsonrpc != JSONRPC_VERSION {
                if let Some(id) = req.id {
                    let err_resp = JsonRpcResponse::err(
                        id,
                        JsonRpcError {
                            code: ERR_INVALID_REQUEST,
                            message: format!("unsupported jsonrpc version `{}`", req.jsonrpc),
                            data: None,
                        },
                    );
                    write_json_line(&writer, &err_resp).await?;
                }
                continue;
            }

            let response = self.dispatch(req, Arc::clone(&writer)).await;
            if let Some(resp) = response {
                write_json_line(&writer, &resp).await?;
            }
        }

        Ok(())
    }

    async fn dispatch<W: AsyncWrite + Unpin + Send + 'static>(
        &mut self,
        req: JsonRpcRequest,
        writer: Arc<Mutex<W>>,
    ) -> Option<JsonRpcResponse> {
        let id = req.id.clone();
        let method = req.method.as_str();

        // Allow `initialize` before initialized; require `initialize` for all other methods.
        if method != "initialize" && !self.initialized {
            return id.map(|req_id| {
                JsonRpcResponse::err(req_id, AcpError::NotInitialized.to_json_rpc_error())
            });
        }

        let outcome: Result<Value, JsonRpcError> = match method {
            "initialize" => self.handle_initialize(req.params),
            "session/new" => match parse_params::<NewSessionParams>(req.params) {
                Ok(p) => self
                    .backend
                    .new_session(p)
                    .await
                    .and_then(to_json_value)
                    .map_err(|e| e.to_json_rpc_error()),
                Err(e) => Err(e),
            },
            "session/load" => match parse_params::<LoadSessionParams>(req.params) {
                Ok(p) => self
                    .backend
                    .load_session(p)
                    .await
                    .and_then(to_json_value)
                    .map_err(|e| e.to_json_rpc_error()),
                Err(e) => Err(e),
            },
            "session/fork" => match parse_params::<ForkSessionParams>(req.params) {
                Ok(p) => self
                    .backend
                    .fork_session(p)
                    .await
                    .and_then(to_json_value)
                    .map_err(|e| e.to_json_rpc_error()),
                Err(e) => Err(e),
            },
            "session/prompt" => match parse_params::<PromptParams>(req.params) {
                Ok(p) => self.handle_prompt(p, writer).await,
                Err(e) => Err(e),
            },
            "_session/steering" => match parse_params::<SteeringParams>(req.params) {
                Ok(p) => self
                    .backend
                    .steer(p)
                    .await
                    .and_then(to_json_value)
                    .map_err(|e| e.to_json_rpc_error()),
                Err(e) => Err(e),
            },
            "session/cancel" => match parse_params::<CancelParams>(req.params) {
                Ok(p) => self
                    .backend
                    .cancel(p)
                    .await
                    .and_then(to_json_value)
                    .map_err(|e| e.to_json_rpc_error()),
                Err(e) => Err(e),
            },
            unknown => Err(JsonRpcError {
                code: ERR_METHOD_NOT_FOUND,
                message: format!("method not found: `{unknown}`"),
                data: None,
            }),
        };

        id.map(|req_id| match outcome {
            Ok(val) => JsonRpcResponse::ok(req_id, val),
            Err(err) => JsonRpcResponse::err(req_id, err),
        })
    }

    fn handle_initialize(&mut self, params: Value) -> Result<Value, JsonRpcError> {
        let parsed: InitializeParams = if params.is_null() {
            InitializeParams::default()
        } else {
            parse_params(params)?
        };
        self.client_capabilities = parsed.client_capabilities;
        self.initialized = true;
        let result = InitializeResult {
            protocol_version: ACP_PROTOCOL_VERSION,
            agent_info: self.agent_info.clone(),
            agent_capabilities: self.agent_capabilities.clone(),
        };
        to_json_value(result).map_err(|e| e.to_json_rpc_error())
    }

    async fn handle_prompt<W: AsyncWrite + Unpin + Send + 'static>(
        &self,
        params: PromptParams,
        writer: Arc<Mutex<W>>,
    ) -> Result<Value, JsonRpcError> {
        let session_id = params.session_id.clone();
        let (tx, mut rx) = mpsc::channel::<EngineEvent>(64);

        let writer_clone = Arc::clone(&writer);
        let sid_clone = session_id.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(event) = rx.recv().await {
                let update = map_engine_event_to_acp(&sid_clone, &event);
                let notif_params = serde_json::to_value(&update).unwrap_or(Value::Null);
                let notif = JsonRpcNotification::new("session/update", notif_params);
                if write_json_line(&writer_clone, &notif).await.is_err() {
                    break;
                }
            }
        });

        let result = self.backend.prompt(params, tx).await;
        // Ensure all streamed `session/update` notifications flush before sending PromptResult!
        let _ = forwarder.await;

        result
            .and_then(to_json_value)
            .map_err(|e| e.to_json_rpc_error())
    }
}

fn parse_params<T: DeserializeOwned>(params: Value) -> Result<T, JsonRpcError> {
    serde_json::from_value(params).map_err(|e| JsonRpcError {
        code: ERR_INVALID_PARAMS,
        message: format!("invalid params: {e}"),
        data: None,
    })
}

fn to_json_value<T: Serialize>(v: T) -> Result<Value, AcpError> {
    serde_json::to_value(v).map_err(|e| AcpError::Io(format!("serialization error: {e}")))
}

async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    out: &mut String,
    max_bytes: usize,
) -> Result<usize, AcpError> {
    let mut buf = Vec::new();
    let mut total = 0usize;
    loop {
        let available = reader
            .fill_buf()
            .await
            .map_err(|e| AcpError::Io(e.to_string()))?;
        if available.is_empty() {
            break;
        }
        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take = match newline_pos {
            Some(pos) => pos + 1,
            None => available.len(),
        };
        total = total.saturating_add(take);
        if total > max_bytes {
            reader.consume(take);
            return Err(AcpError::FrameTooLarge {
                size: total,
                max: max_bytes,
            });
        }
        buf.extend_from_slice(&available[..take]);
        reader.consume(take);
        if newline_pos.is_some() {
            break;
        }
    }
    if buf.is_empty() {
        return Ok(0);
    }
    let s = String::from_utf8(buf)
        .map_err(|e| AcpError::InvalidParams(format!("non-UTF-8 JSON-RPC input: {e}")))?;
    let n = s.len();
    out.push_str(&s);
    Ok(n)
}

async fn write_json_line<W: AsyncWrite + Unpin, T: Serialize>(
    writer: &Arc<Mutex<W>>,
    msg: &T,
) -> Result<(), AcpError> {
    let mut payload =
        serde_json::to_string(msg).map_err(|e| AcpError::Io(format!("serialize failed: {e}")))?;
    payload.push('\n');
    let mut guard = writer.lock().await;
    guard
        .write_all(payload.as_bytes())
        .await
        .map_err(|e| AcpError::Io(e.to_string()))?;
    guard
        .flush()
        .await
        .map_err(|e| AcpError::Io(e.to_string()))?;
    Ok(())
}

// ============================================================================
// Built-in Deterministic In-Memory Backend for Integration Testing & Local Use
// ============================================================================

#[derive(Debug, Clone)]
struct SessionRecord {
    session_id: SessionId,
    branch_id: BranchId,
    lease_epoch: LeaseEpoch,
    next_run_id: RunId,
    next_turn_id: TurnId,
    next_call_id: LogicalCallId,
    steering_messages: Vec<String>,
    cancelled_runs: Vec<u64>,
    prompt_history: Vec<String>,
}

struct BackendState {
    next_session_id: SessionId,
    next_branch_id: BranchId,
    sessions: BTreeMap<String, SessionRecord>,
}

/// Deterministic in-memory [`AcpSessionBackend`] using checked `oms_contracts` IDs.
pub struct InMemoryAcpBackend {
    state: Mutex<BackendState>,
}

impl Default for InMemoryAcpBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryAcpBackend {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(BackendState {
                next_session_id: SessionId::initial(),
                next_branch_id: BranchId::initial(),
                sessions: BTreeMap::new(),
            }),
        }
    }

    /// Inspect recorded live steering messages for a session (useful for tests/diagnostics).
    pub async fn steering_messages(&self, session_id: &str) -> Vec<String> {
        let guard = self.state.lock().await;
        guard
            .sessions
            .get(session_id)
            .map(|s| s.steering_messages.clone())
            .unwrap_or_default()
    }

    /// Inspect cancelled run IDs for a session.
    pub async fn cancelled_runs(&self, session_id: &str) -> Vec<u64> {
        let guard = self.state.lock().await;
        guard
            .sessions
            .get(session_id)
            .map(|s| s.cancelled_runs.clone())
            .unwrap_or_default()
    }
}

#[async_trait]
impl AcpSessionBackend for InMemoryAcpBackend {
    async fn new_session(&self, _params: NewSessionParams) -> Result<NewSessionResult, AcpError> {
        let mut guard = self.state.lock().await;
        let sid = guard.next_session_id;
        guard.next_session_id = sid
            .checked_next()
            .map_err(|e| AcpError::Io(e.to_string()))?;
        let bid = guard.next_branch_id;
        guard.next_branch_id = bid
            .checked_next()
            .map_err(|e| AcpError::Io(e.to_string()))?;

        let key = sid.to_string();
        let rec = SessionRecord {
            session_id: sid,
            branch_id: bid,
            lease_epoch: LeaseEpoch::initial(),
            next_run_id: RunId::initial(),
            next_turn_id: TurnId::initial(),
            next_call_id: LogicalCallId::initial(),
            steering_messages: Vec::new(),
            cancelled_runs: Vec::new(),
            prompt_history: Vec::new(),
        };
        guard.sessions.insert(key.clone(), rec);
        Ok(NewSessionResult {
            session_id: key,
            branch_id: bid.as_u64(),
            lease_epoch: LeaseEpoch::initial().as_u64(),
        })
    }

    async fn load_session(&self, params: LoadSessionParams) -> Result<LoadSessionResult, AcpError> {
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&params.session_id)
            .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?;
        if let Some(branch) = params.branch_id {
            rec.branch_id = BranchId::new(branch);
        }
        rec.lease_epoch = rec
            .lease_epoch
            .checked_next()
            .map_err(|e| AcpError::Io(e.to_string()))?;
        Ok(LoadSessionResult {
            session_id: params.session_id,
            branch_id: rec.branch_id.as_u64(),
            lease_epoch: rec.lease_epoch.as_u64(),
            loaded: true,
        })
    }

    async fn fork_session(&self, params: ForkSessionParams) -> Result<ForkSessionResult, AcpError> {
        let mut guard = self.state.lock().await;
        let parent = guard
            .sessions
            .get(&params.session_id)
            .cloned()
            .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?;

        let new_sid = guard.next_session_id;
        guard.next_session_id = new_sid
            .checked_next()
            .map_err(|e| AcpError::Io(e.to_string()))?;
        let new_bid = guard.next_branch_id;
        guard.next_branch_id = new_bid
            .checked_next()
            .map_err(|e| AcpError::Io(e.to_string()))?;

        let forked_key = new_sid.to_string();
        let forked = SessionRecord {
            session_id: new_sid,
            branch_id: new_bid,
            lease_epoch: LeaseEpoch::initial(),
            next_run_id: RunId::initial(),
            next_turn_id: TurnId::initial(),
            next_call_id: LogicalCallId::initial(),
            steering_messages: Vec::new(),
            cancelled_runs: Vec::new(),
            prompt_history: parent.prompt_history,
        };
        guard.sessions.insert(forked_key.clone(), forked);
        Ok(ForkSessionResult {
            session_id: forked_key,
            parent_session_id: params.session_id,
            branch_id: new_bid.as_u64(),
            lease_epoch: LeaseEpoch::initial().as_u64(),
        })
    }

    async fn prompt(
        &self,
        params: PromptParams,
        event_tx: mpsc::Sender<EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        let prompt_text = params.combined_text();
        let (sid, bid, lease_epoch, run_id, turn_id, call_id) = {
            let mut guard = self.state.lock().await;
            let rec = guard
                .sessions
                .get_mut(&params.session_id)
                .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?;
            let rid = rec.next_run_id;
            rec.next_run_id = rid
                .checked_next()
                .map_err(|e| AcpError::Io(e.to_string()))?;
            let tid = rec.next_turn_id;
            rec.next_turn_id = tid
                .checked_next()
                .map_err(|e| AcpError::Io(e.to_string()))?;
            let cid = rec.next_call_id;
            rec.next_call_id = cid
                .checked_next()
                .map_err(|e| AcpError::Io(e.to_string()))?;
            rec.prompt_history.push(prompt_text.clone());
            (rec.session_id, rec.branch_id, rec.lease_epoch, rid, tid, cid)
        };

        let _ = event_tx
            .send(EngineEvent::SessionReady {
                session_id: sid,
                branch_id: bid,
                lease_epoch,
            })
            .await;
        let _ = event_tx
            .send(EngineEvent::TurnStarted {
                session_id: sid,
                run_id,
                turn_id,
            })
            .await;
        let _ = event_tx
            .send(EngineEvent::AssistantTextDelta {
                session_id: sid,
                turn_id,
                delta: format!("Echo: {prompt_text}"),
            })
            .await;
        let _ = event_tx
            .send(EngineEvent::ToolCallStatus {
                session_id: sid,
                turn_id,
                logical_call_id: call_id,
                tool_name: "read_file".to_owned(),
                state: EffectLifecycleState::Dispatched,
            })
            .await;
        let _ = event_tx
            .send(EngineEvent::ToolProgress(ToolProgressUpdate {
                logical_call_id: call_id,
                message: "reading".to_owned(),
                bytes_processed: Some(64),
                total_bytes: Some(64),
            }))
            .await;
        let _ = event_tx
            .send(EngineEvent::ToolCallFinished {
                session_id: sid,
                turn_id,
                result: ToolResultBlock {
                    logical_call_id: call_id,
                    provider_call_id: None,
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![oms_contracts::ContentBlock::Text {
                                text: "ok".to_owned(),
                            }],
                            details_json: json!({ "bytes": 64 }),
                            is_error: false,
                            artifacts: vec![],
                        },
                    },
                },
            })
            .await;
        let _ = event_tx
            .send(EngineEvent::TurnCompleted {
                session_id: sid,
                run_id,
                turn_id,
                finish_reason: ProviderFinishReason::Stop,
            })
            .await;

        Ok(PromptResult {
            stop_reason: "end_turn".to_owned(),
            run_id: run_id.as_u64(),
            turn_id: turn_id.as_u64(),
        })
    }

    async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&params.session_id)
            .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?;
        let run_id = params
            .run_id
            .unwrap_or_else(|| rec.next_run_id.as_u64().saturating_sub(1).max(1));
        rec.steering_messages.push(params.text);
        Ok(SteeringResult {
            accepted: true,
            session_id: params.session_id,
            run_id,
        })
    }

    async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError> {
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&params.session_id)
            .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?;
        let run_id = params
            .run_id
            .unwrap_or_else(|| rec.next_run_id.as_u64().saturating_sub(1).max(1));
        rec.cancelled_runs.push(run_id);
        Ok(CancelResult {
            cancelled: true,
            session_id: params.session_id,
        })
    }
}
