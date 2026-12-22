//! Agent Client Protocol (ACP) JSON-RPC 2.0 server running over any `AsyncBufRead + AsyncWrite`
//! (isolating stdout strictly for JSON-RPC frames; RFC-0001 §4.4 Slot 6).

use std::{collections::BTreeMap, future::Future, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    BranchId, EffectLifecycleState, EngineEvent, LeaseEpoch, LogicalCallId, ProviderFinishReason,
    RunId, SessionId, ToolOutcome, ToolOutput, ToolProgressUpdate, ToolResultBlock, TurnId,
};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt},
    sync::{Mutex, mpsc},
    task::JoinSet,
};

use crate::protocol::{
    ACP_PROTOCOL_VERSION, AcpAgentCapabilities, AcpClientCapabilities, AcpError, AgentInfo,
    CancelParams, CancelResult, ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, ERR_PARSE, ForkSessionParams, ForkSessionResult, InitializeParams,
    InitializeResult, JSONRPC_VERSION, JsonRpcError, JsonRpcNotification, JsonRpcRequest,
    JsonRpcResponse, LoadSessionParams, LoadSessionResult, MAX_ACP_LINE_BYTES, NewSessionParams,
    NewSessionResult, PromptParams, PromptResult, SteeringParams, SteeringResult,
    map_engine_event_to_acp,
};

/// Canonicalize numeric session ID aliases (`sess-<n>`, `session:<n>`, `session-<n>`,
/// or bare positive `<n>`) into a single key `sess-<n>` for per-session concurrency
/// tracking (`H23`), so alias forms like `sess-1` and `1` can never bypass prompt
/// serialization.
pub fn canonical_session_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let num_str = trimmed
        .strip_prefix("sess-")
        .or_else(|| trimmed.strip_prefix("session:"))
        .or_else(|| trimmed.strip_prefix("session-"))
        .unwrap_or(trimmed);
    if let Ok(num) = num_str.parse::<u64>() {
        if num > 0 {
            return format!("sess-{num}");
        }
    }
    trimmed.to_owned()
}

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
    ///
    /// Spawns `session/prompt` turns onto tracked per-session background tasks wired to a
    /// serialized outbound `mpsc` writer channel so incoming `session/cancel` and
    /// `_session/steering` frames are dispatched concurrently while a prompt is in flight.
    pub async fn serve<R, W>(&mut self, mut reader: R, writer: W) -> Result<(), AcpError>
    where
        R: AsyncBufRead + Unpin + Send,
        W: AsyncWrite + Unpin + Send + 'static,
        B: 'static,
    {
        let (out_tx, mut out_rx) = mpsc::channel::<String>(256);
        let writer_task = tokio::spawn(async move {
            let mut writer = writer;
            while let Some(payload) = out_rx.recv().await {
                writer
                    .write_all(payload.as_bytes())
                    .await
                    .map_err(|error| AcpError::Io(error.to_string()))?;
                writer
                    .flush()
                    .await
                    .map_err(|error| AcpError::Io(error.to_string()))?;
            }
            Ok::<(), AcpError>(())
        });

        let mut active_prompts: BTreeMap<String, tokio::task::JoinHandle<()>> = BTreeMap::new();
        let mut background_tasks: Vec<tokio::task::JoinHandle<()>> = Vec::new();
        let mut line = String::new();
        let mut read_err: Option<AcpError> = None;

        loop {
            line.clear();
            let bytes_read =
                match read_bounded_line(&mut reader, &mut line, MAX_ACP_LINE_BYTES).await {
                    Ok(n) => n,
                    Err(err) => {
                        read_err = Some(err);
                        break;
                    }
                };
            if bytes_read == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
                Ok(request) => request,
                Err(error) => {
                    let err_resp = JsonRpcResponse::err(
                        crate::protocol::JsonRpcId::Number(0),
                        JsonRpcError {
                            code: ERR_PARSE,
                            message: format!("invalid JSON-RPC frame: {error}"),
                            data: None,
                        },
                    );
                    send_json_line(&out_tx, &err_resp).await?;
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
                    send_json_line(&out_tx, &err_resp).await?;
                }
                continue;
            }

            // Reap finished per-session prompt tasks and async session management tasks.
            active_prompts.retain(|_, handle| !handle.is_finished());
            background_tasks.retain(|handle| !handle.is_finished());

            if req.method == "session/prompt" {
                let id = req.id.clone();
                if !self.initialized {
                    if let Some(req_id) = id {
                        let resp = JsonRpcResponse::err(
                            req_id,
                            AcpError::NotInitialized.to_json_rpc_error(),
                        );
                        send_json_line(&out_tx, &resp).await?;
                    }
                    continue;
                }

                let params = match parse_params::<PromptParams>(req.params) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        if let Some(req_id) = id {
                            let resp = JsonRpcResponse::err(req_id, err);
                            send_json_line(&out_tx, &resp).await?;
                        }
                        continue;
                    }
                };

                let canonical_sid = canonical_session_key(&params.session_id);
                if active_prompts
                    .get(&canonical_sid)
                    .is_some_and(|handle| !handle.is_finished())
                {
                    if let Some(req_id) = id {
                        let resp = JsonRpcResponse::err(
                            req_id,
                            JsonRpcError {
                                code: ERR_INVALID_REQUEST,
                                message: format!(
                                    "a prompt turn is already in flight for session `{}`",
                                    params.session_id
                                ),
                                data: None,
                            },
                        );
                        send_json_line(&out_tx, &resp).await?;
                    }
                    continue;
                }

                let backend = Arc::clone(&self.backend);
                let prompt_out_tx = out_tx.clone();
                let handle = tokio::spawn(async move {
                    let outcome = run_prompt_task(backend, params, prompt_out_tx.clone()).await;
                    if let Some(req_id) = id {
                        let resp = match outcome {
                            Ok(val) => JsonRpcResponse::ok(req_id, val),
                            Err(err) => JsonRpcResponse::err(req_id, err),
                        };
                        #[expect(
                            clippy::let_underscore_must_use,
                            reason = "the send fails only when the writer task has stopped, so no response can be delivered"
                        )]
                        let _ = send_json_line(&prompt_out_tx, &resp).await;
                    }
                });
                active_prompts.insert(canonical_sid, handle);
                continue;
            }

            // Spawn session lifecycle calls (`session/load`, `session/new`, `session/fork`)
            // off the JSON-RPC reader loop so a slow or contended `session/load` can never
            // head-of-line block `session/cancel` or `_session/steering` (`H24`).
            if matches!(
                req.method.as_str(),
                "session/load" | "session/new" | "session/fork"
            ) {
                let id = req.id.clone();
                if !self.initialized {
                    if let Some(req_id) = id {
                        let resp = JsonRpcResponse::err(
                            req_id,
                            AcpError::NotInitialized.to_json_rpc_error(),
                        );
                        send_json_line(&out_tx, &resp).await?;
                    }
                    continue;
                }

                let backend = Arc::clone(&self.backend);
                let resp_tx = out_tx.clone();
                #[expect(
                    clippy::unreachable,
                    reason = "the enclosing matches! admits only the three methods matched here"
                )]
                let handle = match req.method.as_str() {
                    "session/load" => match parse_params::<LoadSessionParams>(req.params) {
                        Ok(params) => tokio::spawn(async move {
                            let outcome =
                                run_backend_call(async move { backend.load_session(params).await })
                                    .await;
                            if let Some(req_id) = id {
                                let resp = match outcome {
                                    Ok(val) => JsonRpcResponse::ok(req_id, val),
                                    Err(err) => JsonRpcResponse::err(req_id, err),
                                };
                                #[expect(
                                    clippy::let_underscore_must_use,
                                    reason = "the send fails only when the writer task has stopped, so no response can be delivered"
                                )]
                                let _ = send_json_line(&resp_tx, &resp).await;
                            }
                        }),
                        Err(err) => {
                            if let Some(req_id) = id {
                                let resp = JsonRpcResponse::err(req_id, err);
                                send_json_line(&out_tx, &resp).await?;
                            }
                            continue;
                        }
                    },
                    "session/new" => match parse_params::<NewSessionParams>(req.params) {
                        Ok(params) => tokio::spawn(async move {
                            let outcome =
                                run_backend_call(async move { backend.new_session(params).await })
                                    .await;
                            if let Some(req_id) = id {
                                let resp = match outcome {
                                    Ok(val) => JsonRpcResponse::ok(req_id, val),
                                    Err(err) => JsonRpcResponse::err(req_id, err),
                                };
                                #[expect(
                                    clippy::let_underscore_must_use,
                                    reason = "the send fails only when the writer task has stopped, so no response can be delivered"
                                )]
                                let _ = send_json_line(&resp_tx, &resp).await;
                            }
                        }),
                        Err(err) => {
                            if let Some(req_id) = id {
                                let resp = JsonRpcResponse::err(req_id, err);
                                send_json_line(&out_tx, &resp).await?;
                            }
                            continue;
                        }
                    },
                    "session/fork" => match parse_params::<ForkSessionParams>(req.params) {
                        Ok(params) => tokio::spawn(async move {
                            let outcome =
                                run_backend_call(async move { backend.fork_session(params).await })
                                    .await;
                            if let Some(req_id) = id {
                                let resp = match outcome {
                                    Ok(val) => JsonRpcResponse::ok(req_id, val),
                                    Err(err) => JsonRpcResponse::err(req_id, err),
                                };
                                #[expect(
                                    clippy::let_underscore_must_use,
                                    reason = "the send fails only when the writer task has stopped, so no response can be delivered"
                                )]
                                let _ = send_json_line(&resp_tx, &resp).await;
                            }
                        }),
                        Err(err) => {
                            if let Some(req_id) = id {
                                let resp = JsonRpcResponse::err(req_id, err);
                                send_json_line(&out_tx, &resp).await?;
                            }
                            continue;
                        }
                    },
                    _ => unreachable!(),
                };
                background_tasks.push(handle);
                continue;
            }

            let response = self.dispatch(req).await;
            if let Some(resp) = response {
                send_json_line(&out_tx, &resp).await?;
            }
        }

        if let Some(err) = read_err {
            for (_, handle) in active_prompts {
                handle.abort();
            }
            for handle in background_tasks {
                handle.abort();
            }
            drop(out_tx);
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the read error returned below is the one to report"
            )]
            let _ = writer_task.await;
            return Err(err);
        }

        // Wait for all in-flight prompt turns and background session calls to finish and
        // enqueue their final responses before closing the serialized outbound writer channel.
        for (_, handle) in active_prompts {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "one failed task must not stop the remaining tasks from being joined"
            )]
            let _ = handle.await;
        }
        for handle in background_tasks {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "one failed task must not stop the remaining tasks from being joined"
            )]
            let _ = handle.await;
        }
        drop(out_tx);
        writer_task
            .await
            .map_err(|error| AcpError::Io(format!("ACP writer task panicked: {error}")))??;

        Ok(())
    }

    async fn dispatch(&mut self, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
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
            "_session/steering" => match parse_params::<SteeringParams>(req.params) {
                Ok(request) => self
                    .backend
                    .steer(request)
                    .await
                    .and_then(to_json_value)
                    .map_err(|error| error.to_json_rpc_error()),
                Err(error) => Err(error),
            },
            "session/cancel" => match parse_params::<CancelParams>(req.params) {
                Ok(request) => self
                    .backend
                    .cancel(request)
                    .await
                    .and_then(to_json_value)
                    .map_err(|error| error.to_json_rpc_error()),
                Err(error) => Err(error),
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
        to_json_value(result).map_err(|error| error.to_json_rpc_error())
    }
}

/// Run a backend call in its own task, so that a panic becomes an error response instead of
/// leaving the client waiting for a reply that never comes.
///
/// Dropping the returned future aborts the call.
async fn run_backend_call<T, F>(call: F) -> Result<Value, JsonRpcError>
where
    T: Serialize + Send + 'static,
    F: Future<Output = Result<T, AcpError>> + Send + 'static,
{
    let mut calls = JoinSet::new();
    calls.spawn(call);
    match calls.join_next().await {
        Some(Ok(outcome)) => outcome
            .and_then(to_json_value)
            .map_err(|error| error.to_json_rpc_error()),
        // The panic message can hold request data, so it stays on stderr.
        Some(Err(_)) | None => Err(JsonRpcError {
            code: ERR_INTERNAL,
            message: "the agent stopped working on this request because of an internal error"
                .to_owned(),
            data: None,
        }),
    }
}

async fn run_prompt_task<B: AcpSessionBackend + 'static>(
    backend: Arc<B>,
    params: PromptParams,
    out_tx: mpsc::Sender<String>,
) -> Result<Value, JsonRpcError> {
    let session_id = params.session_id.clone();
    let (tx, mut rx) = mpsc::channel::<EngineEvent>(64);

    let forward_tx = out_tx.clone();
    let sid_clone = session_id.clone();
    let forwarder = tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            let update = map_engine_event_to_acp(&sid_clone, &event);
            let notif_params = serde_json::to_value(&update).unwrap_or(Value::Null);
            let notif = JsonRpcNotification::new("session/update", notif_params);
            if send_json_line(&forward_tx, &notif).await.is_err() {
                break;
            }
        }
    });

    let result = run_backend_call(async move { backend.prompt(params, tx).await }).await;
    // Ensure all streamed `session/update` notifications enqueue before sending PromptResult!
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the forwarder only relays updates; the prompt result is reported regardless"
    )]
    let _ = forwarder.await;

    result
}

fn parse_params<T: DeserializeOwned>(params: Value) -> Result<T, JsonRpcError> {
    serde_json::from_value(params).map_err(|error| JsonRpcError {
        code: ERR_INVALID_PARAMS,
        message: format!("invalid params: {error}"),
        data: None,
    })
}

fn to_json_value<T: Serialize>(value: T) -> Result<Value, AcpError> {
    serde_json::to_value(value)
        .map_err(|error| AcpError::Io(format!("serialization error: {error}")))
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
            .map_err(|error| AcpError::Io(error.to_string()))?;
        if available.is_empty() {
            break;
        }
        let newline_pos = available.iter().position(|&byte| byte == b'\n');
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
        #[expect(clippy::indexing_slicing, reason = "take is at most available.len()")]
        buf.extend_from_slice(&available[..take]);
        reader.consume(take);
        if newline_pos.is_some() {
            break;
        }
    }
    if buf.is_empty() {
        return Ok(0);
    }
    let text = String::from_utf8(buf)
        .map_err(|error| AcpError::InvalidParams(format!("non-UTF-8 JSON-RPC input: {error}")))?;
    let n = text.len();
    out.push_str(&text);
    Ok(n)
}

async fn send_json_line<T: Serialize>(tx: &mpsc::Sender<String>, msg: &T) -> Result<(), AcpError> {
    let mut payload = serde_json::to_string(msg)
        .map_err(|error| AcpError::Io(format!("serialize failed: {error}")))?;
    payload.push('\n');
    tx.send(payload)
        .await
        .map_err(|_| AcpError::Io("ACP outbound writer channel closed".to_owned()))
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
            .map_or_default(|record| record.steering_messages.clone())
    }

    /// Inspect cancelled run IDs for a session.
    pub async fn cancelled_runs(&self, session_id: &str) -> Vec<u64> {
        let guard = self.state.lock().await;
        guard
            .sessions
            .get(session_id)
            .map_or_default(|record| record.cancelled_runs.clone())
    }
}

#[async_trait]
impl AcpSessionBackend for InMemoryAcpBackend {
    async fn new_session(&self, _params: NewSessionParams) -> Result<NewSessionResult, AcpError> {
        let mut guard = self.state.lock().await;
        let sid = guard.next_session_id;
        guard.next_session_id = sid
            .checked_next()
            .map_err(|error| AcpError::Io(error.to_string()))?;
        let bid = guard.next_branch_id;
        guard.next_branch_id = bid
            .checked_next()
            .map_err(|error| AcpError::Io(error.to_string()))?;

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
            .map_err(|error| AcpError::Io(error.to_string()))?;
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

        let forked_session_id = guard.next_session_id;
        guard.next_session_id = forked_session_id
            .checked_next()
            .map_err(|error| AcpError::Io(error.to_string()))?;
        let forked_branch_id = guard.next_branch_id;
        guard.next_branch_id = forked_branch_id
            .checked_next()
            .map_err(|error| AcpError::Io(error.to_string()))?;

        let forked_key = forked_session_id.to_string();
        let forked = SessionRecord {
            session_id: forked_session_id,
            branch_id: forked_branch_id,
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
            branch_id: forked_branch_id.as_u64(),
            lease_epoch: LeaseEpoch::initial().as_u64(),
        })
    }

    #[expect(
        clippy::let_underscore_must_use,
        reason = "event sends fail only when the receiver is gone, and the turn result is still returned"
    )]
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
                .map_err(|error| AcpError::Io(error.to_string()))?;
            let tid = rec.next_turn_id;
            rec.next_turn_id = tid
                .checked_next()
                .map_err(|error| AcpError::Io(error.to_string()))?;
            let cid = rec.next_call_id;
            rec.next_call_id = cid
                .checked_next()
                .map_err(|error| AcpError::Io(error.to_string()))?;
            rec.prompt_history.push(prompt_text.clone());
            (
                rec.session_id,
                rec.branch_id,
                rec.lease_epoch,
                rid,
                tid,
                cid,
            )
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
