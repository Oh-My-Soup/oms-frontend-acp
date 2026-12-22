#![forbid(unsafe_code)]
//! OMS v2 Slot 6 Agent Client Protocol (ACP) JSON-RPC 2.0 Frontend & Attenuated Client Bridge
//! (RFC-0001 §4.4 Slot 6, §7.7, R16).
//!
//! Provides:
//! - [`protocol`]: JSON-RPC 2.0 framing types, ACP method DTOs (`initialize`, `session/new`,
//!   `session/load`, `session/fork`, `session/prompt`, `_session/steering`, `session/cancel`),
//!   and `oms_contracts::EngineEvent` → ACP `session/update` notification mapping.
//! - [`server`]: Async [`AcpServer`] running over any `AsyncBufRead + AsyncWrite` (isolating
//!   stdout strictly for JSON-RPC frames) plus [`InMemoryAcpBackend`].
//! - [`bridge`]: Fail-closed [`AcpPermissionGate`] (`R16`) and attenuated [`AcpClientBridge`]
//!   enforcing `oms_kernel::delegate_capabilities` (`G_bridge ⊆ G_session`, §7.7).

pub mod bridge;
pub mod protocol;
pub mod server;

pub use bridge::{
    AcpBridgeError, AcpClientBridge, AcpClientTransport, AcpPermissionGate, AcpPermissionOption,
    AcpPermissionOptionKind, AcpPermissionPolicy, AcpPermissionRequest, AcpPermissionResponder,
    AcpTerminalOutput,
};
pub use protocol::{
    ACP_PROTOCOL_VERSION, AcpAgentCapabilities, AcpClientCapabilities, AcpEmbeddedResource,
    AcpError, AcpFsCapabilities, AcpPromptContent, AcpTextChunk, AgentInfo, CancelParams,
    CancelResult, ClientInfo, ForkSessionParams, ForkSessionResult, InitializeParams,
    InitializeResult, JSONRPC_VERSION, JsonRpcError, JsonRpcId, JsonRpcNotification,
    JsonRpcRequest, JsonRpcResponse, LoadSessionParams, LoadSessionResult, MAX_ACP_LINE_BYTES,
    NewSessionParams, NewSessionResult, PromptCapabilities, PromptParams, PromptResult,
    SessionUpdate, SessionUpdateNotification, SteeringParams, SteeringResult,
    finish_reason_to_stop_reason, map_engine_event_to_acp,
};
pub use server::{AcpServer, AcpSessionBackend, InMemoryAcpBackend, canonical_session_key};
