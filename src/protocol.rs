//! Agent Client Protocol (ACP) JSON-RPC 2.0 DTOs and `EngineEvent` → `session/update` mapping
//! (RFC-0001 §4.4 Slot 6).

mod session;

use oms_contracts::{
    ContentBlock, EffectLifecycleState, EngineEvent, HostUiRequest, ProviderFinishReason,
    ToolOutcome,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

pub use self::session::{
    ACP_CONFIG_MODE_ID, ACP_CONFIG_MODEL_ID, ACP_CONFIG_THINKING_ID, ACP_DEFAULT_MODE_ID,
    ACP_PLAN_MODE_ID, ACP_TERMINAL_AUTH_FLAG, AcpAuthCapabilities, AcpAuthMethod,
    AcpAvailableCommand, AcpAvailableCommandInput, AcpCapabilityFlag, AcpClientProfile,
    AcpConfigSelectOption, AcpConfigValue, AcpCostTelemetry, AcpElicitationCapabilities,
    AcpMcpCapabilities, AcpPromptUsage, AcpSessionCapabilities, AcpSessionConfigOption,
    AcpSessionInfo, AcpSessionMode, AcpSessionModeState, AcpSessionStateSnapshot,
    AcpTerminalAuthArgs, AuthenticateParams, AuthenticateResult, CloseSessionParams,
    CloseSessionResult, DEFAULT_SESSION_LIST_PAGE_SIZE, ListSessionsParams, ListSessionsResult,
    MAX_AUTH_METHODS, MAX_AVAILABLE_COMMANDS, MAX_ENV_VAR_NAME_LEN, MAX_SESSION_LIST_PAGE_SIZE,
    ResumeSessionParams, ResumeSessionResult, SetSessionConfigOptionParams,
    SetSessionConfigOptionResult, SetSessionModeParams, SetSessionModeResult,
    build_standard_config_options, format_thinking_config_value, parse_thinking_config_value,
    prepare_terminal_auth_args, validate_env_var_name, validate_model_selector,
};

/// JSON-RPC version string mandated by JSON-RPC 2.0.
pub const JSONRPC_VERSION: &str = "2.0";

/// ACP protocol version spoken by this frontend.
pub const ACP_PROTOCOL_VERSION: u32 = 1;

/// Maximum JSON-RPC newline-delimited frame size accepted by [`crate::server::AcpServer`] (2 MiB).
pub const MAX_ACP_LINE_BYTES: usize = 2 * 1024 * 1024;

// Standard JSON-RPC 2.0 & ACP error codes.
pub const ERR_PARSE: i32 = -32700;
pub const ERR_INVALID_REQUEST: i32 = -32600;
pub const ERR_METHOD_NOT_FOUND: i32 = -32601;
pub const ERR_INVALID_PARAMS: i32 = -32602;
pub const ERR_INTERNAL: i32 = -32603;

/// Errors raised during ACP JSON-RPC framing or session method execution.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AcpError {
    #[error("JSON-RPC error ({code}): {message}")]
    Rpc { code: i32, message: String },

    #[error("session not found: {0}")]
    SessionNotFound(String),

    #[error("ACP server not initialized; call `initialize` first")]
    NotInitialized,

    #[error("frame exceeds maximum size ({size} > {max} bytes)")]
    FrameTooLarge { size: usize, max: usize },

    #[error("I/O error: {0}")]
    Io(String),

    #[error("invalid parameters: {0}")]
    InvalidParams(String),
}

impl AcpError {
    pub fn to_json_rpc_error(&self) -> JsonRpcError {
        match self {
            Self::Rpc { code, message } => JsonRpcError {
                code: *code,
                message: message.clone(),
                data: None,
            },
            Self::SessionNotFound(id) => JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: format!("session not found: {id}"),
                data: None,
            },
            Self::NotInitialized | Self::FrameTooLarge { .. } => JsonRpcError {
                code: ERR_INVALID_REQUEST,
                message: self.to_string(),
                data: None,
            },
            Self::InvalidParams(msg) => JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: msg.clone(),
                data: None,
            },
            Self::Io(msg) => JsonRpcError {
                code: ERR_INTERNAL,
                message: msg.clone(),
                data: None,
            },
        }
    }
}

/// JSON-RPC 2.0 request/response identifier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum JsonRpcId {
    Number(i64),
    String(String),
    /// In a response: the ID of the request could not be read.
    Null,
}

/// Keeps `"id": null` apart from a missing `id`, which makes a message a notification.
fn present_id<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<JsonRpcId>, D::Error> {
    JsonRpcId::deserialize(deserializer).map(Some)
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Inbound JSON-RPC 2.0 request or notification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    /// `None` for a notification.
    #[serde(
        default,
        deserialize_with = "present_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub id: Option<JsonRpcId>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

/// Outbound JSON-RPC 2.0 response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: JsonRpcId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    pub fn ok(id: JsonRpcId, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: JsonRpcId, error: JsonRpcError) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

/// Outbound JSON-RPC 2.0 notification (no `id`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcNotification {
    pub jsonrpc: String,
    pub method: String,
    pub params: Value,
}

impl JsonRpcNotification {
    pub fn new(method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            method: method.into(),
            params,
        }
    }
}

/// IDE client filesystem capabilities advertised during `initialize`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpFsCapabilities {
    #[serde(default)]
    pub read_text_file: bool,
    #[serde(default)]
    pub write_text_file: bool,
}

/// IDE client capabilities advertised during `initialize`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpClientCapabilities {
    #[serde(default)]
    pub fs: AcpFsCapabilities,
    #[serde(default)]
    pub terminal: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClientInfo {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentInfo {
    pub name: String,
    pub version: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptCapabilities {
    pub embedded_context: bool,
    pub image: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpAgentCapabilities {
    pub load_session: bool,
    pub fork_session: bool,
    pub steering: bool,
    pub prompt_capabilities: PromptCapabilities,
    #[serde(default)]
    pub session_capabilities: AcpSessionCapabilities,
    #[serde(default)]
    pub mcp_capabilities: AcpMcpCapabilities,
}

impl Default for AcpAgentCapabilities {
    fn default() -> Self {
        Self {
            load_session: true,
            fork_session: true,
            steering: true,
            prompt_capabilities: PromptCapabilities {
                embedded_context: true,
                image: false,
            },
            session_capabilities: AcpSessionCapabilities::default(),
            mcp_capabilities: AcpMcpCapabilities::default(),
        }
    }
}

/// Parameters for `initialize`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeParams {
    #[serde(default)]
    pub protocol_version: Option<u32>,
    #[serde(default)]
    pub client_capabilities: AcpClientCapabilities,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_info: Option<ClientInfo>,
}

/// Result for `initialize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResult {
    pub protocol_version: u32,
    pub agent_info: AgentInfo,
    pub agent_capabilities: AcpAgentCapabilities,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auth_methods: Vec<AcpAuthMethod>,
    #[serde(default, rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

/// Parameters for `session/new`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NewSessionParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub mcp_servers: Vec<Value>,
}

/// Result for `session/new`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NewSessionResult {
    pub session_id: String,
    pub branch_id: u64,
    pub lease_epoch: u64,
}

/// Parameters for `session/load`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadSessionParams {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
}

/// Result for `session/load`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadSessionResult {
    pub session_id: String,
    pub branch_id: u64,
    pub lease_epoch: u64,
    pub loaded: bool,
}

/// Parameters for `session/fork`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ForkSessionParams {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_branch_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Result for `session/fork`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ForkSessionResult {
    pub session_id: String,
    pub parent_session_id: String,
    pub branch_id: u64,
    pub lease_epoch: u64,
}

/// Embedded resource body inside the nested ACP `resource` content block form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpEmbeddedResource {
    pub uri: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

impl AcpEmbeddedResource {
    /// Returns `true` when this embedded resource carries an image `blob` (and no non-empty `text`
    /// body) with an `image/*` MIME type.
    pub fn is_image_blob(&self) -> bool {
        self.text.as_deref().is_none_or(str::is_empty)
            && self.blob.is_some()
            && self
                .mime_type
                .as_deref()
                .is_some_and(|mime| mime.trim().to_ascii_lowercase().starts_with("image/"))
    }
}

/// Content item inside `session/prompt`.
///
/// Accepts plain `text` blocks, `image` blocks (`data`/`uri` + `mimeType`), both the flat
/// (`{type: "resource", uri, text}`) and standard nested
/// (`{type: "resource", resource: {uri, text?, blob?, mimeType?}}`) embedded-resource forms, and
/// `resource_link` blocks (`{type: "resource_link", uri, name?, title?, description?}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AcpPromptContent {
    Text {
        text: String,
    },
    Image {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<String>,
        #[serde(
            default,
            rename = "mimeType",
            alias = "mime_type",
            skip_serializing_if = "Option::is_none"
        )]
        mime_type: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uri: Option<String>,
    },
    Resource {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uri: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resource: Option<AcpEmbeddedResource>,
    },
    ResourceLink {
        uri: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(
            default,
            rename = "mimeType",
            alias = "mime_type",
            skip_serializing_if = "Option::is_none"
        )]
        mime_type: Option<String>,
    },
}

/// Parameters for `session/prompt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptParams {
    pub session_id: String,
    #[serde(default)]
    pub prompt: Vec<AcpPromptContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

impl PromptParams {
    /// Returns `true` when any block in `self.prompt` is an image block or an image-typed embedded
    /// resource blob (matching [`AcpEmbeddedResource::is_image_blob`]).
    pub fn has_image_blocks(&self) -> bool {
        self.prompt.iter().any(|block| match block {
            AcpPromptContent::Image { .. } => true,
            AcpPromptContent::Resource {
                resource: Some(embedded),
                ..
            } => embedded.is_image_blob(),
            AcpPromptContent::Text { .. }
            | AcpPromptContent::Resource { resource: None, .. }
            | AcpPromptContent::ResourceLink { .. } => false,
        })
    }

    /// Returns `true` when every structured content block in `self.prompt` is plain user text
    /// (excluding `Image`, `Resource`, and `ResourceLink` attachments).
    pub fn is_pure_text(&self) -> bool {
        self.prompt
            .iter()
            .all(|block| matches!(block, AcpPromptContent::Text { .. }))
    }

    /// Extract prompt text only when the prompt consists exclusively of user `Text` blocks (and
    /// optional fallback `text`), returning `None` if any `Image`, `Resource`, or `ResourceLink`
    /// block is present (`R16`).
    pub fn pure_user_text(&self) -> Option<String> {
        if !self.is_pure_text() {
            return None;
        }
        Some(self.combined_text())
    }

    /// Extract combined user prompt text across structured content blocks and fallback `text`.
    pub fn combined_text(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        for item in &self.prompt {
            match item {
                AcpPromptContent::Text { text } => parts.push(text.clone()),
                AcpPromptContent::Image { .. } => {}
                AcpPromptContent::Resource {
                    uri,
                    text,
                    resource,
                } => {
                    if let Some(embedded) = resource {
                        if let Some(body) = embedded.text.as_deref().filter(|val| !val.is_empty()) {
                            parts.push(body.to_owned());
                        } else if embedded.is_image_blob() {
                            // Image blobs are decoded via `decode_prompt_images` into `ContentBlock::ImageRef`.
                        } else if !embedded.uri.is_empty() {
                            parts.push(embedded.uri.clone());
                        }
                    } else if let Some(body) = text.as_deref().filter(|val| !val.is_empty()) {
                        parts.push(body.to_owned());
                    } else if let Some(fallback_uri) = uri.as_deref().filter(|val| !val.is_empty())
                    {
                        parts.push(fallback_uri.to_owned());
                    }
                }
                AcpPromptContent::ResourceLink {
                    uri,
                    name,
                    title,
                    description,
                    ..
                } => {
                    let label = title
                        .as_deref()
                        .filter(|val| !val.is_empty())
                        .or_else(|| name.as_deref().filter(|val| !val.is_empty()));
                    let desc = description.as_deref().filter(|val| !val.is_empty());
                    match (label, desc) {
                        (Some(lbl), Some(note)) => parts.push(format!("{lbl} ({uri}): {note}")),
                        (Some(lbl), None) => parts.push(format!("{lbl} ({uri})")),
                        (None, Some(note)) => parts.push(format!("{uri}: {note}")),
                        (None, None) => parts.push(uri.clone()),
                    }
                }
            }
        }
        if let Some(fallback) = &self.text {
            if !fallback.is_empty() {
                parts.push(fallback.clone());
            }
        }
        parts.join("\n")
    }
}

/// Result for `session/prompt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptResult {
    pub stop_reason: String,
    pub run_id: u64,
    pub turn_id: u64,
}

/// Parameters for `_session/steering`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SteeringParams {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u64>,
    pub text: String,
}

/// Result for `_session/steering`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SteeringResult {
    pub accepted: bool,
    pub session_id: String,
    pub run_id: u64,
}

/// Parameters for `session/cancel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CancelParams {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Result for `session/cancel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CancelResult {
    pub cancelled: bool,
    pub session_id: String,
}

/// ACP text chunk inside `agent_message_chunk` `session/update` notifications.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcpTextChunk {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
}

/// Typed ACP `session/update` payload variants mapped from `oms_contracts::EngineEvent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "sessionUpdate", rename_all = "snake_case")]
pub enum SessionUpdate {
    SessionReady {
        branch_id: u64,
        lease_epoch: u64,
    },
    TurnStarted {
        run_id: u64,
        turn_id: u64,
    },
    AgentMessageChunk {
        content: AcpTextChunk,
    },
    AgentThoughtChunk {
        content: AcpTextChunk,
    },
    ToolCall {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        title: String,
        status: String,
    },
    ToolCallUpdate {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bytes_processed: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total_bytes: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<Value>,
        #[serde(default)]
        is_error: bool,
    },
    TurnCompleted {
        run_id: u64,
        turn_id: u64,
        stop_reason: String,
    },
    TurnFailed {
        run_id: u64,
        turn_id: u64,
        code: String,
        message: String,
    },
    HostUiRequest {
        request: HostUiRequest,
    },
    CurrentModeUpdate {
        #[serde(rename = "currentModeId")]
        current_mode_id: String,
    },
    ConfigOptionUpdate {
        #[serde(rename = "configOptions")]
        config_options: Vec<AcpSessionConfigOption>,
    },
    AvailableCommandsUpdate {
        #[serde(rename = "availableCommands")]
        available_commands: Vec<AcpAvailableCommand>,
    },
    SessionInfoUpdate {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(default, rename = "updatedAt", skip_serializing_if = "Option::is_none")]
        updated_at: Option<String>,
    },
    UsageUpdate {
        size: u64,
        used: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cost: Option<AcpCostTelemetry>,
    },
    Warning {
        code: String,
        message: String,
    },
    Error {
        code: String,
        message: String,
    },
}

/// Envelope for ACP `session/update` notifications.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionUpdateNotification {
    pub session_id: String,
    pub update: SessionUpdate,
}

fn lifecycle_to_acp_status(state: EffectLifecycleState) -> &'static str {
    match state {
        EffectLifecycleState::Proposed
        | EffectLifecycleState::Prepared
        | EffectLifecycleState::Authorized
        | EffectLifecycleState::DispatchCommitted => "pending",
        EffectLifecycleState::Dispatched => "in_progress",
        EffectLifecycleState::Completed | EffectLifecycleState::Recorded => "completed",
        EffectLifecycleState::Failed
        | EffectLifecycleState::Denied
        | EffectLifecycleState::Cancelled
        | EffectLifecycleState::OutcomeUnknown => "failed",
    }
}

/// ACP stop reason for the way a provider ended a turn.
pub fn finish_reason_to_stop_reason(reason: ProviderFinishReason) -> &'static str {
    match reason {
        ProviderFinishReason::Stop => "end_turn",
        ProviderFinishReason::ToolCalls => "tool_use",
        ProviderFinishReason::Length => "max_tokens",
        ProviderFinishReason::ContentFilter => "content_filter",
        ProviderFinishReason::Refusal => "refusal",
        ProviderFinishReason::Cancelled => "cancelled",
        ProviderFinishReason::Error => "error",
    }
}

/// Deterministically map an [`oms_contracts::EngineEvent`] into an ACP `session/update` notification.
pub fn map_engine_event_to_acp(session_id: &str, event: &EngineEvent) -> SessionUpdateNotification {
    let update = match event {
        EngineEvent::SessionReady {
            branch_id,
            lease_epoch,
            ..
        } => SessionUpdate::SessionReady {
            branch_id: branch_id.as_u64(),
            lease_epoch: lease_epoch.as_u64(),
        },
        EngineEvent::TurnStarted {
            run_id, turn_id, ..
        } => SessionUpdate::TurnStarted {
            run_id: run_id.as_u64(),
            turn_id: turn_id.as_u64(),
        },
        EngineEvent::AssistantTextDelta { delta, .. } => SessionUpdate::AgentMessageChunk {
            content: AcpTextChunk {
                kind: "text".to_owned(),
                text: delta.clone(),
            },
        },
        EngineEvent::AssistantReasoningDelta { delta, .. } => SessionUpdate::AgentThoughtChunk {
            content: AcpTextChunk {
                kind: "text".to_owned(),
                text: delta.clone(),
            },
        },
        EngineEvent::ToolCallStatus {
            logical_call_id,
            tool_name,
            state,
            ..
        } => SessionUpdate::ToolCall {
            tool_call_id: logical_call_id.to_string(),
            title: tool_name.clone(),
            status: lifecycle_to_acp_status(*state).to_owned(),
        },
        EngineEvent::ToolProgress(progress) => SessionUpdate::ToolCallUpdate {
            tool_call_id: progress.logical_call_id.to_string(),
            status: "in_progress".to_owned(),
            message: Some(progress.message.clone()),
            bytes_processed: progress.bytes_processed,
            total_bytes: progress.total_bytes,
            details: None,
            is_error: false,
        },
        EngineEvent::ToolCallFinished { result, .. } => match &result.outcome {
            ToolOutcome::Completed { output } => {
                let text = output
                    .content_blocks
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                SessionUpdate::ToolCallUpdate {
                    tool_call_id: result.logical_call_id.to_string(),
                    status: if output.is_error {
                        "failed".to_owned()
                    } else {
                        "completed".to_owned()
                    },
                    message: if text.is_empty() { None } else { Some(text) },
                    bytes_processed: None,
                    total_bytes: None,
                    details: if output.details_json.is_null() {
                        None
                    } else {
                        Some(output.details_json.clone())
                    },
                    is_error: output.is_error,
                }
            }
            ToolOutcome::Failed {
                error_code,
                message,
                retryable,
            } => SessionUpdate::ToolCallUpdate {
                tool_call_id: result.logical_call_id.to_string(),
                status: "failed".to_owned(),
                message: Some(format!("{error_code}: {message}")),
                bytes_processed: None,
                total_bytes: None,
                details: Some(json!({ "retryable": retryable })),
                is_error: true,
            },
            ToolOutcome::Denied {
                reason,
                hard_denial,
            } => SessionUpdate::ToolCallUpdate {
                tool_call_id: result.logical_call_id.to_string(),
                status: "failed".to_owned(),
                message: Some(format!("denied: {reason}")),
                bytes_processed: None,
                total_bytes: None,
                details: Some(json!({ "hard_denial": hard_denial })),
                is_error: true,
            },
            ToolOutcome::Cancelled {
                reason,
                non_execution_proven,
            } => SessionUpdate::ToolCallUpdate {
                tool_call_id: result.logical_call_id.to_string(),
                status: "failed".to_owned(),
                message: Some(format!("cancelled: {reason}")),
                bytes_processed: None,
                total_bytes: None,
                details: Some(json!({ "non_execution_proven": non_execution_proven })),
                is_error: false,
            },
            ToolOutcome::OutcomeUnknown {
                reason,
                last_observed_state,
            } => SessionUpdate::ToolCallUpdate {
                tool_call_id: result.logical_call_id.to_string(),
                status: "failed".to_owned(),
                message: Some(format!("outcome_unknown: {reason}")),
                bytes_processed: None,
                total_bytes: None,
                details: Some(json!({ "last_observed_state": format!("{last_observed_state:?}") })),
                is_error: true,
            },
        },
        EngineEvent::TurnCompleted {
            run_id,
            turn_id,
            finish_reason,
            ..
        } => SessionUpdate::TurnCompleted {
            run_id: run_id.as_u64(),
            turn_id: turn_id.as_u64(),
            stop_reason: finish_reason_to_stop_reason(*finish_reason).to_owned(),
        },
        EngineEvent::TurnFailed {
            run_id,
            turn_id,
            code,
            message,
            ..
        } => SessionUpdate::TurnFailed {
            run_id: run_id.as_u64(),
            turn_id: turn_id.as_u64(),
            code: code.clone(),
            message: message.clone(),
        },
        EngineEvent::HostUiRequested(req) => SessionUpdate::HostUiRequest {
            request: req.clone(),
        },
        EngineEvent::Warning { code, message } => SessionUpdate::Warning {
            code: code.clone(),
            message: message.clone(),
        },
        EngineEvent::Error { code, message } => SessionUpdate::Error {
            code: code.clone(),
            message: message.clone(),
        },
    };

    SessionUpdateNotification {
        session_id: session_id.to_owned(),
        update,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_params_accepts_text_flat_and_nested_resources_and_resource_links() {
        let raw = json!({
            "sessionId": "s1",
            "prompt": [
                { "type": "text", "text": "Review these files:" },
                { "type": "resource", "uri": "file:///flat.rs", "text": "fn flat() {}" },
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///nested.rs",
                        "mimeType": "text/x-rust",
                        "text": "fn nested() {}"
                    }
                },
                {
                    "type": "resource_link",
                    "uri": "file:///linked.rs",
                    "name": "linked.rs",
                    "description": "helper module"
                }
            ]
        });
        let params: PromptParams = serde_json::from_value(raw).unwrap();
        assert_eq!(
            params.combined_text(),
            "Review these files:\nfn flat() {}\nfn nested() {}\nlinked.rs (file:///linked.rs): helper module"
        );
    }

    #[test]
    fn resource_link_empty_title_falls_back_to_non_empty_name() {
        let raw = json!({
            "sessionId": "s1",
            "prompt": [
                {
                    "type": "resource_link",
                    "uri": "file:///src/lib.rs",
                    "name": "lib.rs",
                    "title": ""
                },
                {
                    "type": "resource_link",
                    "uri": "file:///src/main.rs",
                    "name": "main.rs",
                    "title": "",
                    "description": "entrypoint"
                },
                {
                    "type": "resource_link",
                    "uri": "file:///src/mod.rs",
                    "name": "mod.rs",
                    "title": "Module"
                },
                {
                    "type": "resource_link",
                    "uri": "file:///src/empty.rs",
                    "name": "",
                    "title": ""
                }
            ]
        });
        let params: PromptParams = serde_json::from_value(raw).unwrap();
        assert_eq!(
            params.combined_text(),
            "lib.rs (file:///src/lib.rs)\nmain.rs (file:///src/main.rs): entrypoint\nModule (file:///src/mod.rs)\nfile:///src/empty.rs"
        );
    }

    #[test]
    fn resource_link_serializes_mime_type_in_camel_case_and_accepts_both_forms() {
        let block = AcpPromptContent::ResourceLink {
            uri: "file:///src/lib.rs".to_owned(),
            name: Some("lib.rs".to_owned()),
            title: None,
            description: None,
            mime_type: Some("text/plain".to_owned()),
        };

        let wire = serde_json::to_value(&block).unwrap();
        assert_eq!(wire["type"], json!("resource_link"));
        assert_eq!(wire["mimeType"], json!("text/plain"));
        assert!(wire.get("mime_type").is_none(), "{wire}");

        let from_camel: AcpPromptContent = serde_json::from_value(wire).unwrap();
        assert_eq!(from_camel, block);

        let from_snake: AcpPromptContent = serde_json::from_value(json!({
            "type": "resource_link",
            "uri": "file:///src/lib.rs",
            "name": "lib.rs",
            "mime_type": "text/plain"
        }))
        .unwrap();
        assert_eq!(from_snake, block);
    }
}
