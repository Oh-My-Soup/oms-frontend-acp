//! Agent Client Protocol (ACP) JSON-RPC 2.0 server running over any `AsyncBufRead + AsyncWrite`
//! (isolating stdout strictly for JSON-RPC frames; RFC-0001 §4.4 Slot 6).

mod backend;
mod client_channel;
mod in_memory;
mod line_io;
mod turn;

use std::{collections::BTreeMap, future::Future, sync::Arc};

use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufRead, AsyncWrite},
    sync::{mpsc, oneshot},
    task::{JoinHandle, JoinSet},
};

pub use self::{
    backend::AcpSessionBackend,
    client_channel::{
        AcpClientChannel, DEFAULT_CLIENT_REQUEST_TIMEOUT, MAX_PENDING_CLIENT_REQUESTS,
    },
    in_memory::InMemoryAcpBackend,
};
use self::{
    line_io::{Inbound, InboundFrame, parse_inbound, read_message, send_json_line, write_messages},
    turn::{TurnEndGuard, TurnState, run_turn, send_session_update},
};
use crate::{
    images::{AcpImageLimits, AcpImageUriResolver},
    protocol::{
        ACP_CONFIG_MODE_ID, ACP_PROTOCOL_VERSION, AcpAgentCapabilities, AcpAuthMethod,
        AcpClientCapabilities, AcpClientProfile, AcpError, AgentInfo, AuthenticateParams,
        CancelParams, CancelResult, CloseSessionParams, ERR_INTERNAL, ERR_INVALID_PARAMS,
        ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ForkSessionParams, InitializeParams,
        InitializeResult, JSONRPC_VERSION, JsonRpcError, JsonRpcId, JsonRpcRequest,
        JsonRpcResponse, ListSessionsParams, LoadSessionParams, MAX_ACP_LINE_BYTES,
        MAX_AUTH_METHODS, NewSessionParams, PromptParams, ResumeSessionParams, SessionUpdate,
        SetSessionConfigOptionParams, SetSessionModeParams, SteeringParams,
    },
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

/// JSON-RPC 2.0 server speaking ACP over arbitrary `AsyncBufRead + AsyncWrite` streams.
///
/// Writes strictly newline-delimited JSON-RPC 2.0 frames to `writer` (never polluting stdout
/// with diagnostic logs), supports bidirectional server-to-client requests via
/// [`AcpClientChannel`], and refuses inbound frames above [`MAX_ACP_LINE_BYTES`].
pub struct AcpServer<B: AcpSessionBackend> {
    backend: Arc<B>,
    agent_info: AgentInfo,
    agent_capabilities: AcpAgentCapabilities,
    initialized: bool,
    client_capabilities: AcpClientCapabilities,
    client_profile: AcpClientProfile,
    advertised_auth_methods: Vec<AcpAuthMethod>,
    custom_auth_methods: Option<Vec<AcpAuthMethod>>,
    image_limits: AcpImageLimits,
    image_uri_resolver: Option<Arc<dyn AcpImageUriResolver>>,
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
            client_profile: AcpClientProfile::default(),
            advertised_auth_methods: Vec::new(),
            custom_auth_methods: None,
            image_limits: AcpImageLimits::default(),
            image_uri_resolver: None,
        }
    }

    /// Override the decoded byte and count bounds enforced for `PromptCapabilities.image`.
    pub const fn with_image_limits(mut self, limits: AcpImageLimits) -> Self {
        self.image_limits = limits;
        self
    }

    /// Attach a confined [`AcpImageUriResolver`] for workspace-scoped image URIs.
    pub fn with_image_uri_resolver(mut self, resolver: Arc<dyn AcpImageUriResolver>) -> Self {
        self.image_uri_resolver = Some(resolver);
        self
    }

    /// Configure explicit non-secret auth methods advertised during `initialize`.
    pub fn with_auth_methods(mut self, methods: Vec<AcpAuthMethod>) -> Self {
        self.custom_auth_methods = Some(methods);
        self
    }

    /// Return the negotiated IDE client capabilities recorded during `initialize`.
    pub fn client_capabilities(&self) -> &AcpClientCapabilities {
        &self.client_capabilities
    }

    /// Return the full negotiated client capability profile (capabilities, auth, elicitation).
    pub fn client_profile(&self) -> &AcpClientProfile {
        &self.client_profile
    }

    /// Return the auth methods advertised to the client during `initialize`.
    pub fn advertised_auth_methods(&self) -> &[AcpAuthMethod] {
        &self.advertised_auth_methods
    }

    /// Serve newline-delimited JSON-RPC 2.0 requests from `reader` until EOF,
    /// writing responses, `session/update` notifications, and outbound server-to-client requests
    /// strictly to `writer`.
    ///
    /// Spawns long-running session calls onto tracked background tasks wired to a serialized
    /// outbound `mpsc` writer channel so incoming `session/cancel`, `_session/steering`, and
    /// client responses to `session/request_permission` / `fs/*` / `terminal/*` / `elicitation/*`
    /// are dispatched concurrently while a prompt is in flight.
    pub async fn serve<R, W>(&mut self, reader: R, writer: W) -> Result<(), AcpError>
    where
        R: AsyncBufRead + Unpin + Send,
        W: AsyncWrite + Unpin + Send + 'static,
        B: 'static,
    {
        let (out_tx, out_rx) = mpsc::channel::<String>(256);
        let (client_here, client_gone) = oneshot::channel();
        let writer_task = tokio::spawn(write_messages(writer, out_rx, client_gone));

        let client_channel = Arc::new(AcpClientChannel::new(out_tx.clone()));
        self.backend
            .attach_client_channel(Arc::clone(&client_channel))
            .await;

        let mut tasks: Vec<JoinHandle<()>> = Vec::new();
        let read = self
            .answer_requests(reader, &out_tx, &client_channel, &mut tasks)
            .await;

        // No further client responses can arrive once the reader loop exits: wake all pending
        // server->client waiters fail-closed so in-flight turns settle immediately.
        client_channel.close();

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
        client_channel: &Arc<AcpClientChannel>,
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

            let req = match parse_inbound(trimmed) {
                Ok(InboundFrame::Request(request)) => request,
                Ok(InboundFrame::Response(resp)) => {
                    if resp.jsonrpc == JSONRPC_VERSION {
                        client_channel.resolve_response(resp);
                    }
                    continue;
                }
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

            let id = req.id.clone();
            let started = match req.method.as_str() {
                "session/prompt" => self.start_prompt(req, out_tx, &mut active_turns),
                "session/new" => self.start_new_session(req, out_tx),
                "session/load" => self.start_load_session(req, out_tx),
                "session/resume" => self.start_resume_session(req, out_tx),
                "session/fork" => self.start_fork_session(req, out_tx),
                "session/list" => self.start_call(
                    req,
                    out_tx,
                    parse_optional_params,
                    |backend, params: ListSessionsParams| async move {
                        backend.list_sessions(params).await
                    },
                ),
                "session/close" => self.start_close_session(req, out_tx, &active_turns),
                "session/set_mode" => self.start_set_mode(req, out_tx),
                "session/set_config_option" => self.start_set_config_option(req, out_tx),
                "authenticate" => self.start_authenticate(req, out_tx),
                _ => {
                    if let Some(resp) = self.dispatch(req, client_channel, &active_turns).await {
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

    fn start_authenticate(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let params: AuthenticateParams = parse_params(req.params)?;
        if self.advertised_auth_methods.is_empty() {
            return Err(AcpError::Rpc {
                code: ERR_METHOD_NOT_FOUND,
                message: "method not supported by backend: `authenticate`".to_owned(),
            }
            .to_json_rpc_error());
        }
        let matched = self
            .advertised_auth_methods
            .iter()
            .find(|method| method.id() == params.method_id)
            .cloned()
            .ok_or_else(|| {
                AcpError::InvalidParams(format!(
                    "unknown or unadvertised ACP auth method `{}`",
                    params.method_id
                ))
                .to_json_rpc_error()
            })?;
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            let outcome = run_backend_call(async move {
                let mut res = backend.authenticate(params).await?;
                if res.method_type.is_none() {
                    res.method_type = Some(matched.kind_str().to_owned());
                }
                Ok(res)
            })
            .await;
            send_answer(&out_tx, req.id, to_outcome(outcome)).await;
        }))
    }

    fn start_new_session(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let params: NewSessionParams = parse_optional_params(req.params)?;
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            let res = run_backend_call({
                let backend = Arc::clone(&backend);
                async move { backend.new_session(params).await }
            })
            .await;
            finish_session_bootstrap(backend, out_tx, req.id, res, |val| val.session_id.clone())
                .await;
        }))
    }

    fn start_load_session(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let extra_mcp = extract_optional_mcp_servers(&req.params)?;
        let params: LoadSessionParams = parse_params(req.params)?;
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            let res = run_backend_call({
                let backend = Arc::clone(&backend);
                async move {
                    let loaded = backend.load_session(params).await?;
                    if !extra_mcp.is_empty() {
                        backend
                            .configure_session_mcp_servers(&loaded.session_id, extra_mcp)
                            .await?;
                    }
                    Ok(loaded)
                }
            })
            .await;
            finish_session_bootstrap(backend, out_tx, req.id, res, |val| val.session_id.clone())
                .await;
        }))
    }

    fn start_resume_session(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let params: ResumeSessionParams = parse_params(req.params)?;
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            let res = run_backend_call({
                let backend = Arc::clone(&backend);
                async move { backend.resume_session(params).await }
            })
            .await;
            finish_session_bootstrap(backend, out_tx, req.id, res, |val| val.session_id.clone())
                .await;
        }))
    }

    fn start_fork_session(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let extra_mcp = extract_optional_mcp_servers(&req.params)?;
        let params: ForkSessionParams = parse_params(req.params)?;
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            let res = run_backend_call({
                let backend = Arc::clone(&backend);
                async move {
                    let forked = backend.fork_session(params).await?;
                    if !extra_mcp.is_empty() {
                        backend
                            .configure_session_mcp_servers(&forked.session_id, extra_mcp)
                            .await?;
                    }
                    Ok(forked)
                }
            })
            .await;
            finish_session_bootstrap(backend, out_tx, req.id, res, |val| val.session_id.clone())
                .await;
        }))
    }

    fn start_close_session(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
        active_turns: &BTreeMap<String, Arc<TurnState>>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let params: CloseSessionParams = parse_params(req.params)?;
        let cancel_req = CancelParams {
            session_id: params.session_id.clone(),
            run_id: None,
            reason: Some("session closed".to_owned()),
        };
        let active_turn = active_turns
            .get(&canonical_session_key(&params.session_id))
            .filter(|turn| !turn.has_ended())
            .cloned();
        if let Some(turn) = &active_turn {
            turn.keep_early_cancel(&cancel_req);
        }
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            if active_turn.is_some() {
                let cancel_backend = Arc::clone(&backend);
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "best-effort turn cancellation before closing session"
                )]
                let _ =
                    run_backend_call(async move { cancel_backend.cancel(cancel_req).await }).await;
            }
            let outcome =
                run_backend_call(async move { backend.close_session(params).await }).await;
            send_answer(&out_tx, req.id, to_outcome(outcome)).await;
        }))
    }

    fn start_set_mode(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let params: SetSessionModeParams = parse_params(req.params)?;
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            let outcome =
                run_backend_call(async move { backend.set_session_mode(params).await }).await;
            match outcome {
                Ok(res) => {
                    let sid = res.session_id.clone();
                    #[expect(
                        clippy::let_underscore_must_use,
                        reason = "writer closure is handled on response send"
                    )]
                    let _ = send_session_update(
                        &out_tx,
                        &sid,
                        SessionUpdate::CurrentModeUpdate {
                            current_mode_id: res.current_mode_id.clone(),
                        },
                    )
                    .await;
                    if !res.config_options.is_empty() {
                        #[expect(
                            clippy::let_underscore_must_use,
                            reason = "writer closure is handled on response send"
                        )]
                        let _ = send_session_update(
                            &out_tx,
                            &sid,
                            SessionUpdate::ConfigOptionUpdate {
                                config_options: res.config_options.clone(),
                            },
                        )
                        .await;
                    }
                    send_answer(&out_tx, req.id, to_outcome(Ok(res))).await;
                }
                Err(error) => {
                    send_answer(&out_tx, req.id, Err(error.to_json_rpc_error())).await;
                }
            }
        }))
    }

    fn start_set_config_option(
        &self,
        req: JsonRpcRequest,
        out_tx: &mpsc::Sender<String>,
    ) -> Result<JoinHandle<()>, JsonRpcError>
    where
        B: 'static,
    {
        self.check_initialized()?;
        let params: SetSessionConfigOptionParams = parse_params(req.params)?;
        let session_id = params.session_id.clone();
        let is_mode = params.config_id == ACP_CONFIG_MODE_ID;
        let backend = Arc::clone(&self.backend);
        let out_tx = out_tx.clone();
        Ok(tokio::spawn(async move {
            let outcome =
                run_backend_call(async move { backend.set_session_config_option(params).await })
                    .await;
            match outcome {
                Ok(res) => {
                    if is_mode {
                        if let Some(mode_id) = &res.current_mode_id {
                            #[expect(
                                clippy::let_underscore_must_use,
                                reason = "writer closure is handled on response send"
                            )]
                            let _ = send_session_update(
                                &out_tx,
                                &session_id,
                                SessionUpdate::CurrentModeUpdate {
                                    current_mode_id: mode_id.clone(),
                                },
                            )
                            .await;
                        }
                    }
                    if !res.config_options.is_empty() {
                        #[expect(
                            clippy::let_underscore_must_use,
                            reason = "writer closure is handled on response send"
                        )]
                        let _ = send_session_update(
                            &out_tx,
                            &session_id,
                            SessionUpdate::ConfigOptionUpdate {
                                config_options: res.config_options.clone(),
                            },
                        )
                        .await;
                    }
                    send_answer(&out_tx, req.id, to_outcome(Ok(res))).await;
                }
                Err(error) => {
                    send_answer(&out_tx, req.id, Err(error.to_json_rpc_error())).await;
                }
            }
        }))
    }

    /// Start the prompt of `req` in its own task, validating and decoding any
    /// `PromptCapabilities.image` blocks off the reader loop while reserving the per-session turn
    /// slot with a panic-safe [`TurnEndGuard`].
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
        let image_limits = self.image_limits;
        let image_uri_resolver = self.image_uri_resolver.clone();
        let turn = Arc::new(TurnState::default());
        active_turns.insert(canonical_sid, Arc::clone(&turn));
        Ok(tokio::spawn(async move {
            let turn_guard = TurnEndGuard::new(Arc::clone(&turn));
            let outcome = run_turn(
                backend,
                params,
                Arc::clone(&turn),
                out_tx.clone(),
                image_limits,
                image_uri_resolver,
            )
            .await;
            // Release the turn slot BEFORE sending the answer so the client can send its next
            // prompt immediately upon receipt; `TurnEndGuard::drop` also releases it on panic/abort.
            drop(turn_guard);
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
        client_channel: &Arc<AcpClientChannel>,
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
            "initialize" => self.handle_initialize(req.params, client_channel).await,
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

    async fn handle_initialize(
        &mut self,
        params: Value,
        client_channel: &Arc<AcpClientChannel>,
    ) -> Result<Value, JsonRpcError>
    where
        B: 'static,
    {
        let parsed: InitializeParams = parse_optional_params(params.clone())?;
        let profile =
            AcpClientProfile::from_initialize_json(parsed.client_capabilities.clone(), &params);

        let raw_methods = if let Some(configured) = &self.custom_auth_methods {
            configured
                .iter()
                .filter(|method| {
                    !matches!(method, AcpAuthMethod::Terminal { .. }) || profile.auth.terminal
                })
                .cloned()
                .collect()
        } else {
            let backend = Arc::clone(&self.backend);
            let auth_profile = profile.clone();
            run_backend_call(async move { Ok(backend.auth_methods(&auth_profile).await) })
                .await
                .map_err(|error| error.to_json_rpc_error())?
        };
        let mut validated_methods = Vec::with_capacity(raw_methods.len().min(MAX_AUTH_METHODS));
        for method in raw_methods.into_iter().take(MAX_AUTH_METHODS) {
            if matches!(method, AcpAuthMethod::Terminal { .. }) && !profile.auth.terminal {
                continue;
            }
            method
                .validate()
                .map_err(|error| error.to_json_rpc_error())?;
            validated_methods.push(method);
        }

        self.client_capabilities = parsed.client_capabilities;
        self.client_profile = profile.clone();
        self.advertised_auth_methods.clone_from(&validated_methods);
        self.initialized = true;

        client_channel.set_client_profile(profile.clone());
        let init_backend = Arc::clone(&self.backend);
        run_backend_call(async move {
            init_backend.on_initialize(profile).await;
            Ok(())
        })
        .await
        .map_err(|error| error.to_json_rpc_error())?;

        let result = InitializeResult {
            protocol_version: ACP_PROTOCOL_VERSION,
            agent_info: self.agent_info.clone(),
            agent_capabilities: self.agent_capabilities.clone(),
            auth_methods: validated_methods,
            meta: Some(json!({ "steering": { "supported": true } })),
        };
        to_outcome(Ok(result))
    }
}

/// Enrich a `session/new|load|resume|fork` wire response with optional `modes` and `configOptions`,
/// send the response FIRST, and then emit `available_commands_update` if commands are advertised.
async fn finish_session_bootstrap<B, T>(
    backend: Arc<B>,
    out_tx: mpsc::Sender<String>,
    req_id: Option<JsonRpcId>,
    result: Result<T, AcpError>,
    session_id_of: impl FnOnce(&T) -> String,
) where
    B: AcpSessionBackend + 'static,
    T: Serialize,
{
    match result {
        Ok(value) => {
            let sid = session_id_of(&value);
            let snapshot = match run_backend_call({
                let backend = Arc::clone(&backend);
                let sid = sid.clone();
                async move { Ok(backend.session_state_snapshot(&sid).await) }
            })
            .await
            {
                Ok(snapshot) => snapshot,
                Err(error) => {
                    send_answer(&out_tx, req_id, Err(error.to_json_rpc_error())).await;
                    return;
                }
            };
            let mut outcome = to_outcome(Ok(value));
            let mut commands = Vec::new();
            if let Some(snap) = snapshot {
                if let Ok(Value::Object(ref mut map)) = outcome {
                    if let Some(modes) = snap.modes {
                        if !map.contains_key("modes") {
                            if let Ok(modes_val) = serde_json::to_value(modes) {
                                map.insert("modes".to_owned(), modes_val);
                            }
                        }
                    }
                    if !snap.config_options.is_empty() && !map.contains_key("configOptions") {
                        if let Ok(opts_val) = serde_json::to_value(snap.config_options) {
                            map.insert("configOptions".to_owned(), opts_val);
                        }
                    }
                }
                commands = snap.available_commands;
            }
            if commands.is_empty() {
                commands = match run_backend_call({
                    let backend = Arc::clone(&backend);
                    let sid = sid.clone();
                    async move { Ok(backend.available_commands(&sid).await) }
                })
                .await
                {
                    Ok(cmds) => cmds,
                    Err(error) => {
                        send_answer(&out_tx, req_id, Err(error.to_json_rpc_error())).await;
                        return;
                    }
                };
            }

            // Strictly send the session response BEFORE any `session/update` notification so
            // clients never observe a notification for an unknown session ID.
            send_answer(&out_tx, req_id, outcome).await;

            if !commands.is_empty() {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "writer closure means the client disconnected right after receiving the response"
                )]
                let _ = send_session_update(
                    &out_tx,
                    &sid,
                    SessionUpdate::AvailableCommandsUpdate {
                        available_commands: commands,
                    },
                )
                .await;
            }
        }
        Err(error) => {
            send_answer(&out_tx, req_id, Err(error.to_json_rpc_error())).await;
        }
    }
}

fn extract_optional_mcp_servers(params: &Value) -> Result<Vec<Value>, JsonRpcError> {
    let Some(raw) = params
        .get("mcpServers")
        .or_else(|| params.get("mcp_servers"))
    else {
        return Ok(Vec::new());
    };
    if raw.is_null() {
        return Ok(Vec::new());
    }
    raw.as_array().cloned().ok_or_else(|| JsonRpcError {
        code: ERR_INVALID_PARAMS,
        message: "invalid params: `mcpServers` must be an array".to_owned(),
        data: None,
    })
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
