//! Agent Client Protocol (ACP) JSON-RPC 2.0 server running over any `AsyncBufRead + AsyncWrite`
//! (isolating stdout strictly for JSON-RPC frames; RFC-0001 §4.4 Slot 6).

mod in_memory;
mod line_io;
mod turn;

use std::{collections::BTreeMap, future::Future, sync::Arc};

use async_trait::async_trait;
use oms_contracts::EngineEvent;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use tokio::{
    io::{AsyncBufRead, AsyncWrite},
    sync::{mpsc, oneshot},
    task::{JoinHandle, JoinSet},
};

pub use self::in_memory::InMemoryAcpBackend;
use self::{
    line_io::{Inbound, parse_request, read_message, send_json_line, write_messages},
    turn::{TurnState, run_turn},
};
use crate::protocol::{
    ACP_PROTOCOL_VERSION, AcpAgentCapabilities, AcpClientCapabilities, AcpError, AgentInfo,
    CancelParams, CancelResult, ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, ForkSessionParams, ForkSessionResult, InitializeParams, InitializeResult,
    JSONRPC_VERSION, JsonRpcError, JsonRpcId, JsonRpcRequest, JsonRpcResponse, LoadSessionParams,
    LoadSessionResult, MAX_ACP_LINE_BYTES, NewSessionParams, NewSessionResult, PromptParams,
    PromptResult, SteeringParams, SteeringResult,
};

/// Canonicalize numeric session ID aliases (`sess-<n>`, `session:<n>`, `session-<n>`,
/// or bare positive `<n>`) into a single key `sess-<n>` for per-session concurrency
/// tracking, so alias forms like `sess-1` and `1` can never bypass prompt serialization.
pub fn canonical_session_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let num_str = trimmed
        .strip_prefix("sess-")
        .or_else(|| trimmed.strip_prefix("session:"))
        .or_else(|| trimmed.strip_prefix("session-"))
        .unwrap_or(trimmed);
    // `parse` alone also accepts a sign.
    if num_str.starts_with(|first: char| first.is_ascii_digit()) {
        if let Ok(num @ 1..) = num_str.parse::<u64>() {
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
    /// Run a turn. Events go to `event_tx` in order, the first one only after [`Self::cancel`] can
    /// stop the turn. If `event_tx` is closed, the client is gone and the turn should end.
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
/// with diagnostic logs) and refuses inbound frames above [`MAX_ACP_LINE_BYTES`].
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
    ///
    /// At EOF the open requests are still answered. If reading or writing fails, the client is
    /// gone: every running turn finds its event channel closed and has to end by itself, so that
    /// it can record what its tools did.
    pub async fn serve<R, W>(&mut self, reader: R, writer: W) -> Result<(), AcpError>
    where
        R: AsyncBufRead + Unpin + Send,
        W: AsyncWrite + Unpin + Send + 'static,
        B: 'static,
    {
        let (out_tx, out_rx) = mpsc::channel::<String>(256);
        let (client_here, client_gone) = oneshot::channel();
        let writer_task = tokio::spawn(write_messages(writer, out_rx, client_gone));

        let mut tasks: Vec<JoinHandle<()>> = Vec::new();
        let read = self.answer_requests(reader, &out_tx, &mut tasks).await;
        if read.is_ok() {
            tokio::select! {
                () = out_tx.closed() => {}
                () = join_all(tasks) => {}
            }
        }
        drop(client_here);
        drop(out_tx);
        writer_task
            .await
            .map_err(|error| AcpError::Io(format!("ACP writer task panicked: {error}")))??;
        read
    }

    /// Read and answer requests until the input ends or the writer has stopped. Calls that still
    /// run then are in `tasks`.
    async fn answer_requests<R>(
        &mut self,
        mut reader: R,
        out_tx: &mpsc::Sender<String>,
        tasks: &mut Vec<JoinHandle<()>>,
    ) -> Result<(), AcpError>
    where
        R: AsyncBufRead + Unpin + Send,
        B: 'static,
    {
        let mut active_turns: BTreeMap<String, Arc<TurnState>> = BTreeMap::new();
        loop {
            let inbound = tokio::select! {
                () = out_tx.closed() => return Ok(()),
                inbound = read_message(&mut reader, MAX_ACP_LINE_BYTES) => inbound?,
            };
            let line = match inbound {
                Inbound::Message(line) => line,
                Inbound::Unreadable(error) => {
                    let answer = JsonRpcResponse::err(JsonRpcId::Null, error.to_json_rpc_error());
                    send_json_line(out_tx, &answer).await?;
                    continue;
                }
                Inbound::EndOfInput => return Ok(()),
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            let req = match parse_request(trimmed) {
                Ok(request) => request,
                Err(answer) => {
                    if let Some(answer) = answer {
                        send_json_line(out_tx, &answer).await?;
                    }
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
                    send_json_line(out_tx, &err_resp).await?;
                }
                continue;
            }

            active_turns.retain(|_, turn| !turn.has_ended());
            tasks.retain(|task| !task.is_finished());

            // Calls that can take long run in their own tasks, so that a slow or contended
            // `session/load` never keeps `session/cancel` or `_session/steering` waiting.
            let id = req.id.clone();
            let started = match req.method.as_str() {
                "session/prompt" => self.start_prompt(req, out_tx, &mut active_turns),
                "session/load" => {
                    self.start_call(req, out_tx, parse_params, |backend, params| async move {
                        backend.load_session(params).await
                    })
                }
                "session/new" => self.start_call(
                    req,
                    out_tx,
                    parse_optional_params,
                    |backend, params| async move { backend.new_session(params).await },
                ),
                "session/fork" => {
                    self.start_call(req, out_tx, parse_params, |backend, params| async move {
                        backend.fork_session(params).await
                    })
                }
                _ => {
                    if let Some(resp) = self.dispatch(req, &active_turns).await {
                        send_json_line(out_tx, &resp).await?;
                    }
                    continue;
                }
            };
            match started {
                Ok(task) => tasks.push(task),
                Err(error) => {
                    if let Some(req_id) = id {
                        send_json_line(out_tx, &JsonRpcResponse::err(req_id, error)).await?;
                    }
                }
            }
        }
    }

    /// Start the prompt of `req` in its own task, unless its session already has one.
    fn start_prompt(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
        active_turns: &mut BTreeMap<String, Arc<TurnState>>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let params = parse_params::<PromptParams>(req.params)?;
        let canonical_sid = canonical_session_key(&params.session_id);
        if active_turns
            .get(&canonical_sid)
            .is_some_and(|turn| !turn.has_ended())
        {
            return Err(JsonRpcError {
                code: ERR_INVALID_REQUEST,
                message: format!(
                    "a prompt turn is already in flight for session `{}`",
                    params.session_id
                ),
                data: None,
            });
        }
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        let turn = Arc::new(TurnState::default());
        active_turns.insert(canonical_sid, Arc::clone(&turn));
        Ok(tokio::spawn(async move {
            let outcome = run_turn(backend, params, Arc::clone(&turn), out_tx.clone()).await;
            // The client can send its next prompt as soon as it has the answer, before this task
            // has ended.
            turn.end();
            send_answer(&out_tx, req.id, outcome).await;
        }))
    }

    /// Cancel the turn of a session, also one that the backend is only about to start.
    async fn cancel(
        &self,
        request: CancelParams,
        active_turns: &BTreeMap<String, Arc<TurnState>>,
    ) -> Result<CancelResult, AcpError>
    where
        B: 'static,
    {
        // Before the backend is asked, so that the turn cannot start unnoticed in between.
        let early = active_turns
            .get(&canonical_session_key(&request.session_id))
            .filter(|turn| turn.keep_early_cancel(&request));
        let backend = Arc::clone(&self.backend);
        let mut result = run_backend_call(async move { backend.cancel(request).await }).await;
        if let Some(turn) = early {
            match &mut result {
                Ok(answer) if !answer.cancelled => answer.cancelled = true,
                _ => turn.forget_early_cancel(),
            }
        }
        result
    }

    /// Start `call` with the parsed parameters of `req` in its own task.
    fn start_call<P, T, F>(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
        parse: impl FnOnce(Value) -> Result<P, JsonRpcError>,
        call: impl FnOnce(Arc<B>, P) -> F,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
        T: Serialize + Send + 'static,
        F: Future<Output = Result<T, AcpError>> + Send + 'static,
    {
        self.check_initialized()?;
        let running = call(Arc::clone(&self.backend), parse(req.params)?);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            send_answer(&out_tx, req.id, to_outcome(run_backend_call(running).await)).await;
        }))
    }

    /// Every method except `initialize` needs a completed `initialize`.
    fn check_initialized(&self) -> Result<(), JsonRpcError> {
        if self.initialized {
            Ok(())
        } else {
            Err(AcpError::NotInitialized.to_json_rpc_error())
        }
    }

    async fn dispatch(
        &mut self,
        req: JsonRpcRequest,
        active_turns: &BTreeMap<String, Arc<TurnState>>,
    ) -> Option<JsonRpcResponse>
    where
        B: 'static,
    {
        let id = req.id.clone();
        let method = req.method.as_str();

        if method != "initialize" {
            if let Err(error) = self.check_initialized() {
                return id.map(|req_id| JsonRpcResponse::err(req_id, error));
            }
        }

        let outcome: Result<Value, JsonRpcError> = match method {
            "initialize" => self.handle_initialize(req.params),
            "_session/steering" => match parse_params::<SteeringParams>(req.params) {
                Ok(request) => {
                    let backend = Arc::clone(&self.backend);
                    let steering = async move { backend.steer(request).await };
                    to_outcome(run_backend_call(steering).await)
                }
                Err(error) => Err(error),
            },
            "session/cancel" => match parse_params::<CancelParams>(req.params) {
                Ok(request) => to_outcome(self.cancel(request, active_turns).await),
                Err(error) => Err(error),
            },
            unknown => Err(JsonRpcError {
                code: ERR_METHOD_NOT_FOUND,
                message: format!("method not found: `{unknown}`"),
                data: None,
            }),
        };

        id.map(|req_id| response(req_id, outcome))
    }

    fn handle_initialize(&mut self, params: Value) -> Result<Value, JsonRpcError> {
        let parsed: InitializeParams = parse_optional_params(params)?;
        self.client_capabilities = parsed.client_capabilities;
        self.initialized = true;
        let result = InitializeResult {
            protocol_version: ACP_PROTOCOL_VERSION,
            agent_info: self.agent_info.clone(),
            agent_capabilities: self.agent_capabilities.clone(),
        };
        to_outcome(Ok(result))
    }
}

async fn join_all(tasks: Vec<JoinHandle<()>>) {
    for task in tasks {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "one failed task must not stop the remaining tasks from being joined"
        )]
        let _ = task.await;
    }
}

fn response(id: JsonRpcId, outcome: Result<Value, JsonRpcError>) -> JsonRpcResponse {
    match outcome {
        Ok(result) => JsonRpcResponse::ok(id, result),
        Err(error) => JsonRpcResponse::err(id, error),
    }
}

/// Answer the request `id`. A notification has none and gets no answer.
async fn send_answer(
    out_tx: &mpsc::Sender<String>,
    id: Option<JsonRpcId>,
    outcome: Result<Value, JsonRpcError>,
) {
    if let Some(id) = id {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "the send fails only when the writer task has stopped, so no response can be delivered"
        )]
        let _ = send_json_line(out_tx, &response(id, outcome)).await;
    }
}

/// Run a backend call in its own task, so that a panic becomes an error response instead of
/// leaving the client waiting for a reply that never comes.
///
/// Dropping the returned future aborts the call.
async fn run_backend_call<T, F>(call: F) -> Result<T, AcpError>
where
    T: Send + 'static,
    F: Future<Output = Result<T, AcpError>> + Send + 'static,
{
    let mut calls = JoinSet::new();
    calls.spawn(call);
    match calls.join_next().await {
        Some(Ok(outcome)) => outcome,
        // The panic message can hold request data, so it stays on stderr.
        Some(Err(_)) | None => Err(AcpError::Rpc {
            code: ERR_INTERNAL,
            message: "the agent stopped working on this request because of an internal error"
                .to_owned(),
        }),
    }
}

fn parse_params<T: DeserializeOwned>(params: Value) -> Result<T, JsonRpcError> {
    serde_json::from_value(params).map_err(|error| JsonRpcError {
        code: ERR_INVALID_PARAMS,
        message: format!("invalid params: {error}"),
        data: None,
    })
}

fn parse_optional_params<T: DeserializeOwned + Default>(params: Value) -> Result<T, JsonRpcError> {
    if params.is_null() {
        Ok(T::default())
    } else {
        parse_params(params)
    }
}

fn to_outcome<T: Serialize>(result: Result<T, AcpError>) -> Result<Value, JsonRpcError> {
    result
        .and_then(|value| {
            serde_json::to_value(value)
                .map_err(|error| AcpError::Io(format!("serialization error: {error}")))
        })
        .map_err(|error| error.to_json_rpc_error())
}
