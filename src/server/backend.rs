//! Backend port trait invoked by [`crate::server::AcpServer`] to execute ACP session operations.

use std::sync::Arc;

use async_trait::async_trait;
use oms_contracts::EngineEvent;
use serde_json::Value;
use tokio::sync::mpsc;

use super::client_channel::AcpClientChannel;
use crate::{
    commands::AcpSlashCommandOutcome,
    images::DecodedPromptImage,
    mcp::validate_mcp_servers,
    protocol::{
        AcpAuthMethod, AcpAvailableCommand, AcpClientProfile, AcpError, AcpMcpCapabilities,
        AcpPromptUsage, AcpSessionStateSnapshot, AuthenticateParams, AuthenticateResult,
        CancelParams, CancelResult, CloseSessionParams, CloseSessionResult, ERR_METHOD_NOT_FOUND,
        ForkSessionParams, ForkSessionResult, ListSessionsParams, ListSessionsResult,
        LoadSessionParams, LoadSessionResult, NewSessionParams, NewSessionResult, PromptParams,
        PromptResult, ResumeSessionParams, ResumeSessionResult, SetSessionConfigOptionParams,
        SetSessionConfigOptionResult, SetSessionModeParams, SetSessionModeResult, SteeringParams,
        SteeringResult,
    },
};

/// Backend port invoked by [`crate::server::AcpServer`] to execute ACP session operations against
/// an OMS runtime.
///
/// Optional lifecycle, authentication, MCP, slash-command, image, and telemetry methods provide
/// backwards-compatible default implementations so minimal backends implementing only the core 6
/// session methods continue to compile and run unmodified.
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

    /// Called by [`crate::server::AcpServer::serve`] with the live bidirectional
    /// [`AcpClientChannel`] before processing inbound frames, enabling interactive
    /// `session/request_permission`, `fs/*`, `terminal/*`, and `elicitation/create` requests.
    async fn attach_client_channel(&self, _channel: Arc<AcpClientChannel>) {}

    /// Notified when `initialize` succeeds with the negotiated [`AcpClientProfile`].
    async fn on_initialize(&self, _profile: AcpClientProfile) {}

    /// The MCP transports that this backend connects for a session. They are advertised in
    /// `initialize`.
    ///
    /// Defaults to none. The server then opens a session without the `mcpServers` of the client
    /// and reports that through [`Self::on_session_warning`].
    fn mcp_capabilities(&self) -> AcpMcpCapabilities {
        AcpMcpCapabilities::default()
    }

    /// Whether images of a prompt reach the model. Advertised in `initialize`, `false` by default.
    fn supports_images(&self) -> bool {
        false
    }

    /// Called when `session_id` was opened without something that the client asked for. The host
    /// decides where to show `warning`. It must not go to stdout, which carries the protocol.
    async fn on_session_warning(&self, _session_id: &str, _warning: &str) {}

    /// Return the non-secret authentication methods advertised in `initialize.authMethods`.
    ///
    /// Defaults to an empty list (fail closed, `CS-34`) so backends that do not implement
    /// credential verification never falsely advertise OAuth, env, or terminal auth.
    async fn auth_methods(&self, _profile: &AcpClientProfile) -> Vec<AcpAuthMethod> {
        Vec::new()
    }

    /// Execute ACP `authenticate` for an advertised `methodId` (never returning raw credentials).
    ///
    /// Fails closed with [`ERR_METHOD_NOT_FOUND`] by default (`R16`, `CS-34`).
    async fn authenticate(
        &self,
        _params: AuthenticateParams,
    ) -> Result<AuthenticateResult, AcpError> {
        Err(AcpError::Rpc {
            code: ERR_METHOD_NOT_FOUND,
            message: "method not supported by backend: `authenticate`".to_owned(),
        })
    }

    /// Execute ACP `session/list`.
    async fn list_sessions(
        &self,
        _params: ListSessionsParams,
    ) -> Result<ListSessionsResult, AcpError> {
        Err(AcpError::Rpc {
            code: ERR_METHOD_NOT_FOUND,
            message: "method not supported by backend: `session/list`".to_owned(),
        })
    }

    /// Execute ACP `session/resume` (defaults to delegating to [`Self::load_session`]).
    async fn resume_session(
        &self,
        params: ResumeSessionParams,
    ) -> Result<ResumeSessionResult, AcpError> {
        if !params.mcp_servers.is_empty() {
            self.validate_session_mcp_servers(&params.mcp_servers)
                .await?;
        }
        let loaded = self
            .load_session(LoadSessionParams {
                session_id: params.session_id.clone(),
                branch_id: params.branch_id,
                cwd: params.cwd,
            })
            .await?;
        if !params.mcp_servers.is_empty() {
            self.configure_session_mcp_servers(&loaded.session_id, params.mcp_servers)
                .await?;
        }
        Ok(ResumeSessionResult {
            session_id: loaded.session_id,
            resolved_session_id: None,
            workspace_handle: None,
            branch_id: loaded.branch_id,
            lease_epoch: loaded.lease_epoch,
            resumed: loaded.loaded,
            modes: None,
            config_options: Vec::new(),
        })
    }

    /// Execute ACP `session/close`.
    async fn close_session(
        &self,
        _params: CloseSessionParams,
    ) -> Result<CloseSessionResult, AcpError> {
        Err(AcpError::Rpc {
            code: ERR_METHOD_NOT_FOUND,
            message: "method not supported by backend: `session/close`".to_owned(),
        })
    }

    /// Execute ACP `session/set_mode`.
    async fn set_session_mode(
        &self,
        _params: SetSessionModeParams,
    ) -> Result<SetSessionModeResult, AcpError> {
        Err(AcpError::Rpc {
            code: ERR_METHOD_NOT_FOUND,
            message: "method not supported by backend: `session/set_mode`".to_owned(),
        })
    }

    /// Execute ACP `session/set_config_option`.
    async fn set_session_config_option(
        &self,
        _params: SetSessionConfigOptionParams,
    ) -> Result<SetSessionConfigOptionResult, AcpError> {
        Err(AcpError::Rpc {
            code: ERR_METHOD_NOT_FOUND,
            message: "method not supported by backend: `session/set_config_option`".to_owned(),
        })
    }

    /// Validate per-session `mcpServers` BEFORE creating or mutating session state during
    /// `session/new`, `session/load`, `session/resume`, or `session/fork`.
    ///
    /// Only called if [`Self::mcp_capabilities`] names a transport. Fails closed on any non-empty
    /// list by default (`CS-34`), so a backend cannot advertise MCP without connecting it.
    async fn validate_session_mcp_servers(&self, mcp_servers: &[Value]) -> Result<(), AcpError> {
        if mcp_servers.is_empty() {
            return Ok(());
        }
        validate_mcp_servers(mcp_servers)?;
        Err(AcpError::InvalidParams(
            "per-session `mcpServers` configuration is not supported by this backend".to_owned(),
        ))
    }

    /// Configure per-session attenuated `mcpServers` for `session/load`, `session/resume`, or
    /// `session/fork`.
    ///
    /// Only called if [`Self::mcp_capabilities`] names a transport. Fails closed on any non-empty
    /// list by default (`CS-34`).
    async fn configure_session_mcp_servers(
        &self,
        _session_id: &str,
        mcp_servers: Vec<Value>,
    ) -> Result<(), AcpError> {
        if mcp_servers.is_empty() {
            return Ok(());
        }
        validate_mcp_servers(&mcp_servers)?;
        Err(AcpError::InvalidParams(
            "per-session `mcpServers` configuration is not supported by this backend".to_owned(),
        ))
    }

    /// Optional session state snapshot (`modes`, `configOptions`, `availableCommands`) used by
    /// [`crate::server::AcpServer`] to enrich `session/new`, `session/load`, `session/resume`,
    /// and `session/fork` responses and emit post-response `available_commands_update`
    /// notifications.
    async fn session_state_snapshot(&self, _session_id: &str) -> Option<AcpSessionStateSnapshot> {
        None
    }

    /// Available slash commands to advertise for `session_id` via `available_commands_update`.
    async fn available_commands(&self, _session_id: &str) -> Vec<AcpAvailableCommand> {
        Vec::new()
    }

    /// Dispatch a parsed `/command args` invocation before running an LLM turn.
    async fn dispatch_slash_command(
        &self,
        _session_id: &str,
        _command: &str,
        _args: &str,
    ) -> Result<AcpSlashCommandOutcome, AcpError> {
        Ok(AcpSlashCommandOutcome::NotHandled)
    }

    /// Run a turn with pre-decoded `PromptCapabilities.image` payloads already validated by
    /// [`crate::server::AcpServer`] off the reader loop.
    ///
    /// Defaults to forwarding to [`Self::prompt`] for minimal backends that do not consume
    /// decoded images. Backends that consume decoded images should override this method to
    /// avoid decoding or reading image URIs twice.
    async fn prompt_with_images(
        &self,
        params: PromptParams,
        _decoded_images: Vec<DecodedPromptImage>,
        event_tx: mpsc::Sender<EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        self.prompt(params, event_tx).await
    }

    /// Optional structured per-prompt token/cost usage telemetry consumed on prompt completion.
    async fn take_prompt_usage(
        &self,
        _session_id: &str,
        _run_id: u64,
        _turn_id: u64,
    ) -> Option<AcpPromptUsage> {
        None
    }
}
