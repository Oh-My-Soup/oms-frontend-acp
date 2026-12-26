//! Live JSON-RPC wire adapters wiring [`crate::bridge::AcpPermissionGate`],
//! [`crate::bridge::AcpClientBridge`], and [`crate::bridge::AcpFormElicitor`] directly onto
//! [`crate::server::AcpClientChannel`].
//!
//! Also provides [`AcpLiveWiring`] and [`LiveAcpBackend`] so runtime backends can drop in
//! interactive `session/request_permission`, structured form elicitations (`elicitation/create`),
//! and attenuated `fs/*` + `terminal/*` client capabilities with strict `R13`/`R16` confinement.

use std::{
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, HostUiRequest, HostUiResponse, RelativeResourcePath,
};
use oms_kernel::CapabilitySet;
use oms_sdk::{Clock, SdkError, SystemClock, TrustedApprovalChannel};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::{
    AcpBridgeError, AcpClientBridge, AcpClientTransport, AcpPermissionGate, AcpPermissionPolicy,
    AcpPermissionRequest, AcpPermissionResponder, AcpTerminalOutput,
    approval_memory::AcpSessionApprovalMemory,
    elicitation::{
        AcpElicitationOutcome, AcpElicitationRequest, AcpFormElicitor,
        elicitation_to_host_ui_response, elicitation_wire_params, host_ui_request_to_elicitation,
        parse_elicitation_response,
    },
};
use crate::{
    commands::AcpSlashCommandOutcome,
    images::DecodedPromptImage,
    protocol::{
        AcpAuthMethod, AcpAvailableCommand, AcpClientProfile, AcpError, AcpMcpCapabilities,
        AcpPromptUsage, AcpSessionStateSnapshot, AuthenticateParams, AuthenticateResult,
        CancelParams, CancelResult, CloseSessionParams, CloseSessionResult, ForkSessionParams,
        ForkSessionResult, ListSessionsParams, ListSessionsResult, LoadSessionParams,
        LoadSessionResult, NewSessionParams, NewSessionResult, PromptParams, PromptResult,
        ResumeSessionParams, ResumeSessionResult, SetSessionConfigOptionParams,
        SetSessionConfigOptionResult, SetSessionModeParams, SetSessionModeResult, SteeringParams,
        SteeringResult,
    },
    server::{AcpClientChannel, AcpSessionBackend, DEFAULT_CLIENT_REQUEST_TIMEOUT},
};

/// Hard maximum text file payload accepted over IDE-delegated `fs/*` calls (2 MiB, `CS-37`).
pub const MAX_CLIENT_BRIDGE_FILE_BYTES: usize = 2 * 1024 * 1024;

/// Hard maximum terminal stdout bytes returned by IDE-delegated `terminal/*` calls (2 MiB, `CS-37`).
pub const MAX_CLIENT_BRIDGE_TERMINAL_BYTES: usize = 2 * 1024 * 1024;

/// Live JSON-RPC wire [`AcpPermissionResponder`] sending `session/request_permission` over
/// [`AcpClientChannel`].
pub struct AcpWirePermissionResponder {
    channel: Arc<AcpClientChannel>,
    session_id: String,
    timeout: Option<Duration>,
}

impl AcpWirePermissionResponder {
    /// Construct a wire permission responder bound to `(channel, session_id)`. Without a
    /// `timeout` it waits until the client answers or disconnects.
    pub fn new(
        channel: Arc<AcpClientChannel>,
        session_id: impl Into<String>,
        timeout: Option<Duration>,
    ) -> Self {
        Self {
            channel,
            session_id: session_id.into(),
            timeout,
        }
    }
}

#[async_trait]
impl AcpPermissionResponder for AcpWirePermissionResponder {
    async fn request_permission(
        &self,
        req: AcpPermissionRequest,
    ) -> Result<Option<Value>, AcpBridgeError> {
        if self.channel.is_closed() {
            return Ok(None);
        }
        let params = json!({
            "sessionId": self.session_id,
            "approvalId": req.approval_id,
            "toolCall": {
                "toolCallId": req.approval_id,
                "name": req.tool_id,
                "title": req.summary,
                "status": "pending",
            },
            "severity": req.severity,
            "options": req.options,
        });
        let raw = self
            .channel
            .send_request("session/request_permission", params, self.timeout)
            .await
            .map_err(|error| AcpBridgeError::Transport(error.to_string()))?;

        // Standard ACP `RequestPermissionResponse` correlates by JSON-RPC request ID and may omit
        // `approvalId` inside `result`. Because `send_request` matched the exact unique `srv-<n>`
        // ID issued for this `req.approval_id`, stamp `approvalId` ONLY when neither `approvalId`
        // nor `approval_id` is already present — preserving mismatch/conflict detection in
        // `AcpPermissionGate::parse_ide_response` (`R16`).
        let mut response = raw;
        if let Some(obj) = response.as_object_mut() {
            if !obj.contains_key("approvalId") && !obj.contains_key("approval_id") {
                obj.insert("approvalId".to_owned(), Value::String(req.approval_id));
            }
        }
        Ok(Some(response))
    }
}

/// Live JSON-RPC wire [`AcpClientTransport`] sending `fs/read_text_file`, `fs/write_text_file`,
/// and `terminal/create|wait_for_exit|output|release` over [`AcpClientChannel`].
pub struct AcpWireClientTransport {
    channel: Arc<AcpClientChannel>,
    timeout: Duration,
}

impl AcpWireClientTransport {
    /// Construct a wire client transport bound to `channel`.
    pub fn new(channel: Arc<AcpClientChannel>, timeout: Duration) -> Self {
        Self { channel, timeout }
    }
}

#[async_trait]
impl AcpClientTransport for AcpWireClientTransport {
    async fn read_text_file(
        &self,
        session_id: &str,
        relative_path: &RelativeResourcePath,
    ) -> Result<String, AcpBridgeError> {
        let params = json!({
            "sessionId": session_id,
            "path": relative_path.as_str(),
        });
        let resp = self
            .channel
            .send_request("fs/read_text_file", params, self.timeout)
            .await
            .map_err(|error| AcpBridgeError::Transport(error.to_string()))?;
        let content = resp.get("content").and_then(Value::as_str).ok_or_else(|| {
            AcpBridgeError::Transport(
                "fs/read_text_file response missing string `content`".to_owned(),
            )
        })?;
        if content.len() > MAX_CLIENT_BRIDGE_FILE_BYTES {
            return Err(AcpBridgeError::Transport(format!(
                "IDE file read exceeds max size ({} > {MAX_CLIENT_BRIDGE_FILE_BYTES} bytes)",
                content.len()
            )));
        }
        Ok(content.to_owned())
    }

    async fn write_text_file(
        &self,
        session_id: &str,
        relative_path: &RelativeResourcePath,
        content: &str,
    ) -> Result<(), AcpBridgeError> {
        if content.len() > MAX_CLIENT_BRIDGE_FILE_BYTES {
            return Err(AcpBridgeError::Transport(format!(
                "IDE file write exceeds max size ({} > {MAX_CLIENT_BRIDGE_FILE_BYTES} bytes)",
                content.len()
            )));
        }
        let params = json!({
            "sessionId": session_id,
            "path": relative_path.as_str(),
            "content": content,
        });
        let _ = self
            .channel
            .send_request("fs/write_text_file", params, self.timeout)
            .await
            .map_err(|error| AcpBridgeError::Transport(error.to_string()))?;
        Ok(())
    }

    async fn create_terminal(
        &self,
        session_id: &str,
        command: &str,
        args: &[String],
    ) -> Result<AcpTerminalOutput, AcpBridgeError> {
        if command.is_empty()
            || command.bytes().any(|byte| byte == 0)
            || args.iter().any(|arg| arg.bytes().any(|byte| byte == 0))
        {
            return Err(AcpBridgeError::InvalidPath(
                "terminal command and args must be non-empty and free of NUL bytes".to_owned(),
            ));
        }

        let create_params = json!({
            "sessionId": session_id,
            "command": command,
            "args": args,
            "outputByteLimit": MAX_CLIENT_BRIDGE_TERMINAL_BYTES,
        });
        let created = self
            .channel
            .send_request("terminal/create", create_params, self.timeout)
            .await
            .map_err(|error| AcpBridgeError::Transport(error.to_string()))?;

        let terminal_id = created
            .get("terminalId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| {
                AcpBridgeError::Transport(
                    "terminal/create response missing string `terminalId`".to_owned(),
                )
            })?
            .to_owned();

        // Compact single-shot response support (when `stdout` is returned inline).
        if let Some(inline_stdout) = created.get("stdout").and_then(Value::as_str) {
            if inline_stdout.len() > MAX_CLIENT_BRIDGE_TERMINAL_BYTES {
                return Err(AcpBridgeError::Transport(
                    "IDE terminal stdout exceeds max bound".to_owned(),
                ));
            }
            let exit_code = created
                .get("exitCode")
                .and_then(Value::as_i64)
                .and_then(|val| i32::try_from(val).ok());
            return Ok(AcpTerminalOutput {
                terminal_id,
                stdout: inline_stdout.to_owned(),
                exit_code,
            });
        }

        // Standard multi-step ACP terminal lifecycle: wait_for_exit -> output -> release.
        let handle_params = json!({
            "sessionId": session_id,
            "terminalId": terminal_id,
        });
        let wait_res = self
            .channel
            .send_request(
                "terminal/wait_for_exit",
                handle_params.clone(),
                self.timeout,
            )
            .await;
        let output_res = match &wait_res {
            Ok(_) => {
                self.channel
                    .send_request("terminal/output", handle_params.clone(), self.timeout)
                    .await
            }
            Err(_) => Err(AcpError::Io("terminal wait_for_exit failed".to_owned())),
        };
        #[expect(
            clippy::let_underscore_must_use,
            reason = "best-effort terminal/release cleanup must always run without masking primary error"
        )]
        let _ = self
            .channel
            .send_request("terminal/release", handle_params, self.timeout)
            .await;

        let wait_val = wait_res.map_err(|error| AcpBridgeError::Transport(error.to_string()))?;
        let out_val = output_res.map_err(|error| AcpBridgeError::Transport(error.to_string()))?;
        let stdout = out_val
            .get("output")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AcpBridgeError::Transport(
                    "terminal/output response missing string `output`".to_owned(),
                )
            })?;
        if stdout.len() > MAX_CLIENT_BRIDGE_TERMINAL_BYTES {
            return Err(AcpBridgeError::Transport(
                "IDE terminal output exceeds max bound".to_owned(),
            ));
        }
        let exit_code = wait_val
            .get("exitCode")
            .and_then(Value::as_i64)
            .or_else(|| {
                out_val
                    .get("exitStatus")
                    .and_then(|status| status.get("exitCode"))
                    .and_then(Value::as_i64)
            })
            .and_then(|val| i32::try_from(val).ok());

        Ok(AcpTerminalOutput {
            terminal_id,
            stdout: stdout.to_owned(),
            exit_code,
        })
    }
}

/// Live JSON-RPC wire [`AcpFormElicitor`] sending `elicitation/create` over [`AcpClientChannel`].
pub struct AcpWireFormElicitor {
    channel: Arc<AcpClientChannel>,
    timeout: Duration,
}

impl AcpWireFormElicitor {
    /// Construct a wire form elicitor bound to `channel`.
    pub fn new(channel: Arc<AcpClientChannel>, timeout: Duration) -> Self {
        Self { channel, timeout }
    }
}

#[async_trait]
impl AcpFormElicitor for AcpWireFormElicitor {
    async fn elicit_form(
        &self,
        req: AcpElicitationRequest,
    ) -> Result<AcpElicitationOutcome, AcpBridgeError> {
        req.validate()?;
        if !self.channel.client_profile().elicitation.form {
            return Ok(AcpElicitationOutcome::Cancelled);
        }
        if self.channel.is_closed() {
            return Ok(AcpElicitationOutcome::Cancelled);
        }
        let params = elicitation_wire_params(&req);
        match self
            .channel
            .send_request("elicitation/create", params, self.timeout)
            .await
        {
            Ok(raw) => Ok(parse_elicitation_response(&raw, &req.requested_schema)),
            Err(_) => Ok(AcpElicitationOutcome::Cancelled),
        }
    }
}

/// Live wiring handle holding the active [`AcpClientChannel`], shared
/// [`AcpSessionApprovalMemory`], and builders for per-session [`AcpPermissionGate`], attenuated
/// [`AcpClientBridge`], and structured [`AcpFormElicitor`].
pub struct AcpLiveWiring {
    channel: Mutex<Option<Arc<AcpClientChannel>>>,
    approval_memory: Arc<AcpSessionApprovalMemory>,
    request_timeout: Duration,
}

impl Default for AcpLiveWiring {
    fn default() -> Self {
        Self::new(DEFAULT_CLIENT_REQUEST_TIMEOUT)
    }
}

impl AcpLiveWiring {
    /// Create a fresh live wiring hub with bounded server-to-client request timeout.
    pub fn new(request_timeout: Duration) -> Self {
        Self {
            channel: Mutex::new(None),
            approval_memory: Arc::new(AcpSessionApprovalMemory::new()),
            request_timeout,
        }
    }

    /// Attach the active [`AcpClientChannel`] provided by [`crate::server::AcpServer`].
    pub fn attach_channel(&self, channel: Arc<AcpClientChannel>) {
        *self.channel.lock().unwrap_or_else(PoisonError::into_inner) = Some(channel);
    }

    /// Return the currently attached [`AcpClientChannel`], if connected.
    pub fn channel(&self) -> Option<Arc<AcpClientChannel>> {
        self.channel
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Access the shared epoch-fenced [`AcpSessionApprovalMemory`].
    pub fn approval_memory(&self) -> Arc<AcpSessionApprovalMemory> {
        Arc::clone(&self.approval_memory)
    }

    /// Return the negotiated client capability profile (or empty defaults if disconnected).
    pub fn client_profile(&self) -> AcpClientProfile {
        self.channel()
            .map_or_else(AcpClientProfile::default, |chan| chan.client_profile())
    }

    /// Construct a fail-closed [`AcpPermissionGate`] wired live to `session/request_permission`
    /// over the active connection and backed by the shared [`AcpSessionApprovalMemory`].
    pub fn permission_gate_for_session(
        &self,
        session_id: impl Into<String>,
        policy: AcpPermissionPolicy,
    ) -> Result<AcpPermissionGate, AcpBridgeError> {
        let channel = self.channel().ok_or_else(|| {
            AcpBridgeError::Transport("ACP client channel not attached".to_owned())
        })?;
        let responder: Arc<dyn AcpPermissionResponder> = Arc::new(AcpWirePermissionResponder::new(
            channel,
            session_id,
            policy.timeout,
        ));
        Ok(AcpPermissionGate::with_approval_memory(
            responder,
            policy,
            Arc::clone(&self.approval_memory),
        ))
    }

    /// Construct an attenuated [`AcpClientBridge`] (`G_bridge ⊆ G_session`) wired live to IDE
    /// `fs/*` and `terminal/*` requests, intersecting with negotiated client capabilities.
    pub fn client_bridge_for_session(
        &self,
        session_id: impl Into<String>,
        session_authority: &CapabilitySet,
        requested_bridge: &CapabilitySet,
    ) -> Result<AcpClientBridge, AcpBridgeError> {
        let channel = self.channel().ok_or_else(|| {
            AcpBridgeError::Transport("ACP client channel not attached".to_owned())
        })?;
        let profile = channel.client_profile();
        let transport: Arc<dyn AcpClientTransport> =
            Arc::new(AcpWireClientTransport::new(channel, self.request_timeout));
        AcpClientBridge::attenuate(
            session_id,
            session_authority,
            requested_bridge,
            &profile.capabilities,
            transport,
        )
    }

    /// Construct a fail-closed structured form elicitor wired live to `elicitation/create`.
    pub fn form_elicitor(&self) -> Result<AcpWireFormElicitor, AcpBridgeError> {
        let channel = self.channel().ok_or_else(|| {
            AcpBridgeError::Transport("ACP client channel not attached".to_owned())
        })?;
        Ok(AcpWireFormElicitor::new(channel, self.request_timeout))
    }

    /// Deliver a non-security-sensitive [`HostUiRequest`] as a structured ACP form elicitation.
    pub async fn present_host_ui(
        &self,
        session_id: &str,
        request: &HostUiRequest,
    ) -> Result<HostUiResponse, AcpBridgeError> {
        let elicitor = self.form_elicitor()?;
        let form = host_ui_request_to_elicitation(session_id, request)?;
        let outcome = elicitor.elicit_form(form).await?;
        Ok(elicitation_to_host_ui_response(request, &outcome))
    }

    /// Request interactive IDE permission for `req` using the live [`AcpPermissionGate`].
    pub async fn request_session_permission(
        &self,
        session_id: &str,
        policy: AcpPermissionPolicy,
        req: ApprovalRequest,
    ) -> Result<ApprovalDecision, SdkError> {
        match self.permission_gate_for_session(session_id, policy) {
            Ok(gate) => gate.request_approval(req).await,
            Err(error) => Ok(ApprovalDecision::Denied {
                reason: format!("ACP permission gate unavailable (fail-closed): {error}"),
                hard_denial: false,
                decided_at_unix_ms: SystemClock.now_unix_ms(),
            }),
        }
    }
}

/// Live ACP backend wrapper directly wiring [`AcpLiveWiring`] ([`AcpClientBridge`],
/// [`AcpPermissionGate`], and structured forms) onto any inner [`AcpSessionBackend`].
///
/// Automatically captures the bidirectional [`AcpClientChannel`] when [`crate::server::AcpServer`]
/// starts serving and forwards all ACP session operations to the inner backend.
pub struct LiveAcpBackend<B: AcpSessionBackend> {
    inner: Arc<B>,
    wiring: Arc<AcpLiveWiring>,
}

impl<B: AcpSessionBackend> LiveAcpBackend<B> {
    /// Wrap `inner` with live [`AcpClientBridge`] + [`AcpPermissionGate`] + form elicitation wiring.
    pub fn new(inner: Arc<B>) -> Self {
        Self {
            inner,
            wiring: Arc::new(AcpLiveWiring::default()),
        }
    }

    /// Wrap `inner` with an explicit [`AcpLiveWiring`] configuration.
    pub fn with_wiring(inner: Arc<B>, wiring: Arc<AcpLiveWiring>) -> Self {
        Self { inner, wiring }
    }

    /// Access the wrapped inner backend.
    pub fn inner(&self) -> &Arc<B> {
        &self.inner
    }

    /// Access the live wiring hub (`permission_gate_for_session`, `client_bridge_for_session`,
    /// `form_elicitor`, `present_host_ui`, `approval_memory`).
    pub fn wiring(&self) -> &Arc<AcpLiveWiring> {
        &self.wiring
    }
}

#[async_trait]
impl<B: AcpSessionBackend + 'static> AcpSessionBackend for LiveAcpBackend<B> {
    async fn attach_client_channel(&self, channel: Arc<AcpClientChannel>) {
        self.wiring.attach_channel(Arc::clone(&channel));
        self.inner.attach_client_channel(channel).await;
    }

    async fn on_initialize(&self, profile: AcpClientProfile) {
        self.inner.on_initialize(profile).await;
    }

    fn mcp_capabilities(&self) -> AcpMcpCapabilities {
        self.inner.mcp_capabilities()
    }

    fn supports_images(&self) -> bool {
        self.inner.supports_images()
    }

    async fn on_session_warning(&self, session_id: &str, warning: &str) {
        self.inner.on_session_warning(session_id, warning).await;
    }

    async fn auth_methods(&self, profile: &AcpClientProfile) -> Vec<AcpAuthMethod> {
        self.inner.auth_methods(profile).await
    }

    async fn authenticate(
        &self,
        params: AuthenticateParams,
    ) -> Result<AuthenticateResult, AcpError> {
        self.inner.authenticate(params).await
    }

    async fn new_session(&self, params: NewSessionParams) -> Result<NewSessionResult, AcpError> {
        self.inner.new_session(params).await
    }

    async fn load_session(&self, params: LoadSessionParams) -> Result<LoadSessionResult, AcpError> {
        self.inner.load_session(params).await
    }

    async fn list_sessions(
        &self,
        params: ListSessionsParams,
    ) -> Result<ListSessionsResult, AcpError> {
        self.inner.list_sessions(params).await
    }

    async fn resume_session(
        &self,
        params: ResumeSessionParams,
    ) -> Result<ResumeSessionResult, AcpError> {
        self.inner.resume_session(params).await
    }

    async fn fork_session(&self, params: ForkSessionParams) -> Result<ForkSessionResult, AcpError> {
        self.inner.fork_session(params).await
    }

    async fn close_session(
        &self,
        params: CloseSessionParams,
    ) -> Result<CloseSessionResult, AcpError> {
        self.inner.close_session(params).await
    }

    async fn set_session_mode(
        &self,
        params: SetSessionModeParams,
    ) -> Result<SetSessionModeResult, AcpError> {
        self.inner.set_session_mode(params).await
    }

    async fn set_session_config_option(
        &self,
        params: SetSessionConfigOptionParams,
    ) -> Result<SetSessionConfigOptionResult, AcpError> {
        self.inner.set_session_config_option(params).await
    }

    async fn validate_session_mcp_servers(&self, mcp_servers: &[Value]) -> Result<(), AcpError> {
        self.inner.validate_session_mcp_servers(mcp_servers).await
    }

    async fn configure_session_mcp_servers(
        &self,
        session_id: &str,
        mcp_servers: Vec<Value>,
    ) -> Result<(), AcpError> {
        self.inner
            .configure_session_mcp_servers(session_id, mcp_servers)
            .await
    }

    async fn session_state_snapshot(&self, session_id: &str) -> Option<AcpSessionStateSnapshot> {
        self.inner.session_state_snapshot(session_id).await
    }

    async fn available_commands(&self, session_id: &str) -> Vec<AcpAvailableCommand> {
        self.inner.available_commands(session_id).await
    }

    async fn dispatch_slash_command(
        &self,
        session_id: &str,
        command: &str,
        args: &str,
    ) -> Result<AcpSlashCommandOutcome, AcpError> {
        self.inner
            .dispatch_slash_command(session_id, command, args)
            .await
    }

    async fn prompt(
        &self,
        params: PromptParams,
        event_tx: mpsc::Sender<oms_contracts::EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        self.inner.prompt(params, event_tx).await
    }

    async fn prompt_with_images(
        &self,
        params: PromptParams,
        decoded_images: Vec<DecodedPromptImage>,
        event_tx: mpsc::Sender<oms_contracts::EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        self.inner
            .prompt_with_images(params, decoded_images, event_tx)
            .await
    }

    async fn take_prompt_usage(
        &self,
        session_id: &str,
        run_id: u64,
        turn_id: u64,
    ) -> Option<AcpPromptUsage> {
        self.inner
            .take_prompt_usage(session_id, run_id, turn_id)
            .await
    }

    async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
        self.inner.steer(params).await
    }

    async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError> {
        self.inner.cancel(params).await
    }
}
