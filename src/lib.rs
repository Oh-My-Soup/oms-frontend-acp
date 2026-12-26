#![forbid(unsafe_code)]
//! OMS v2 Slot 6 Agent Client Protocol (ACP) JSON-RPC 2.0 Frontend & Attenuated Client Bridge
//! (RFC-0001 §4.4 Slot 6, R13, R16, R19).
//!
//! Provides:
//! - [`protocol`]: JSON-RPC 2.0 framing types, full ACP method DTOs (`initialize`, `authenticate`,
//!   `session/new`, `session/load`, `session/list`, `session/resume`, `session/fork`,
//!   `session/close`, `session/set_mode`, `session/set_config_option`, `session/prompt`,
//!   `_session/steering`, `session/cancel`), per-prompt usage telemetry, and
//!   `oms_contracts::EngineEvent` → ACP `session/update` notification mapping.
//! - [`server`]: Bidirectional async [`AcpServer`] running over any `AsyncBufRead + AsyncWrite`
//!   (isolating stdout strictly for JSON-RPC frames), [`AcpClientChannel`], and
//!   [`InMemoryAcpBackend`].
//! - [`bridge`]: Fail-closed [`AcpPermissionGate`] (`R16`) with epoch-fenced
//!   [`AcpSessionApprovalMemory`], structured form [`AcpFormElicitor`], attenuated
//!   [`AcpClientBridge`] enforcing `oms_kernel::delegate_capabilities` (`G_bridge ⊆ G_session`,
//!   `R13`), and live wire wiring ([`AcpLiveWiring`], [`LiveAcpBackend`]).
//! - [`images`]: Bounded `PromptCapabilities.image` decoding into `ContentBlock::ImageRef`.
//! - [`mcp`]: Per-session attenuated `mcpServers` launch configuration with secret redaction.
//! - [`commands`]: ACP slash-command parsing, reserved built-in collision guard, and dispatch.
//! - [`handles`]: Durable atomic [`AcpSessionHandleStore`] persisting workspace & session handle
//!   remaps across resumes.

pub mod bridge;
pub mod commands;
pub mod handles;
pub mod images;
pub mod mcp;
pub mod protocol;
pub mod server;

pub use bridge::{
    AcpBridgeError, AcpClientBridge, AcpClientTransport, AcpElicitationOutcome,
    AcpElicitationProperty, AcpElicitationRequest, AcpElicitationSchema, AcpFormElicitor,
    AcpLiveWiring, AcpPermissionGate, AcpPermissionOption, AcpPermissionOptionKind,
    AcpPermissionPolicy, AcpPermissionRequest, AcpPermissionResponder, AcpSessionApprovalMemory,
    AcpTerminalOutput, AcpWireClientTransport, AcpWireFormElicitor, AcpWirePermissionResponder,
    LiveAcpBackend, MAX_CLIENT_BRIDGE_FILE_BYTES, MAX_CLIENT_BRIDGE_TERMINAL_BYTES,
    MAX_ELICITATION_MESSAGE_BYTES, MAX_ELICITATION_PROPERTIES, MAX_REMEMBERED_ACP_APPROVALS,
    MAX_REMEMBERED_ACP_BRANCHES, RememberedAcpApproval, compute_acp_approval_fingerprint,
    elicitation_to_host_ui_response, elicitation_wire_params, host_ui_request_to_elicitation,
    is_request_allow_cacheable, parse_elicitation_response,
};
pub use commands::{
    AcpSlashCommandOutcome, BUILTIN_ACP_SLASH_COMMANDS, BuiltinSlashCommandSpec,
    MAX_SLASH_COMMAND_NAME_LEN, ParsedSlashCommand, default_builtin_commands,
    is_reserved_builtin_command, lookup_builtin_slash_command, merge_available_commands,
    parse_slash_command,
};
pub use handles::{
    ACP_SESSION_HANDLES_FILENAME, AcpSessionHandleEntry, AcpSessionHandleStore,
    MAX_HANDLE_STORE_FILE_BYTES, MAX_PERSISTED_SESSION_HANDLES,
};
pub use images::{
    ALLOWED_IMAGE_MIME_TYPES, AcpImageLimits, AcpImageUriResolver, ConfinedWorkspaceImageResolver,
    DEFAULT_MAX_ACP_IMAGE_BYTES, DEFAULT_MAX_ACP_IMAGES_PER_PROMPT, DecodedPromptImage,
    MAX_ACP_IMAGE_URI_LEN, decode_bounded_base64, decode_prompt_images, normalize_image_mime_type,
    prompt_to_content_blocks,
};
pub use mcp::{
    AcpMcpAttenuationPolicy, AcpMcpAttenuationReport, AcpMcpFsDelegation, AcpMcpServerSpec,
    AcpMcpTransportPolicy, AcpNameValue, AttenuatedMcpServer, MAX_MCP_ARGS_PER_SERVER,
    MAX_MCP_ENTRIES_PER_SERVER, MAX_MCP_SERVER_NAME_LEN, MAX_MCP_SERVERS_PER_SESSION,
    MAX_MCP_VALUE_LEN, RejectedMcpServer, attenuate_mcp_servers, validate_mcp_servers,
};
pub use protocol::{
    ACP_CONFIG_MODE_ID, ACP_CONFIG_MODEL_ID, ACP_CONFIG_THINKING_ID, ACP_DEFAULT_MODE_ID,
    ACP_PLAN_MODE_ID, ACP_PROTOCOL_VERSION, ACP_TERMINAL_AUTH_FLAG, AcpAgentCapabilities,
    AcpAuthCapabilities, AcpAuthMethod, AcpAvailableCommand, AcpAvailableCommandInput,
    AcpCapabilityFlag, AcpClientCapabilities, AcpClientProfile, AcpConfigSelectOption,
    AcpConfigValue, AcpCostTelemetry, AcpElicitationCapabilities, AcpEmbeddedResource, AcpError,
    AcpFsCapabilities, AcpMcpCapabilities, AcpPromptContent, AcpPromptUsage,
    AcpSessionCapabilities, AcpSessionConfigOption, AcpSessionInfo, AcpSessionMode,
    AcpSessionModeState, AcpSessionStateSnapshot, AcpTerminalAuthArgs, AcpTextChunk, AgentInfo,
    AuthenticateParams, AuthenticateResult, CancelParams, CancelResult, ClientInfo,
    CloseSessionParams, CloseSessionResult, DEFAULT_SESSION_LIST_PAGE_SIZE, ForkSessionParams,
    ForkSessionResult, InitializeParams, InitializeResult, JSONRPC_VERSION, JsonRpcError,
    JsonRpcId, JsonRpcNotification, JsonRpcRequest, JsonRpcResponse, ListSessionsParams,
    ListSessionsResult, LoadSessionParams, LoadSessionResult, MAX_ACP_LINE_BYTES, MAX_AUTH_METHODS,
    MAX_AVAILABLE_COMMANDS, MAX_ENV_VAR_NAME_LEN, MAX_SESSION_LIST_PAGE_SIZE, NewSessionParams,
    NewSessionResult, PromptCapabilities, PromptParams, PromptResult, ResumeSessionParams,
    ResumeSessionResult, SessionUpdate, SessionUpdateNotification, SetSessionConfigOptionParams,
    SetSessionConfigOptionResult, SetSessionModeParams, SetSessionModeResult, SteeringParams,
    SteeringResult, build_standard_config_options, finish_reason_to_stop_reason,
    format_thinking_config_value, map_engine_event_to_acp, parse_thinking_config_value,
    prepare_terminal_auth_args, validate_env_var_name, validate_model_selector,
};
pub use server::{
    AcpClientChannel, AcpServer, AcpSessionBackend, DEFAULT_CLIENT_REQUEST_TIMEOUT,
    InMemoryAcpBackend, MAX_PENDING_CLIENT_REQUESTS, canonical_session_key,
};
