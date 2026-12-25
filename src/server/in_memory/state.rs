//! Internal state structures and pure helpers for [`super::InMemoryAcpBackend`].

use std::{
    collections::BTreeMap,
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    BranchId, EffortPolicy, LeaseEpoch, LogicalCallId, ResourceHandleId, RunId, SessionId, TurnId,
};
use oms_kernel::{CapFlags, CapabilitySet, ResourceScope};

use crate::{
    images::DecodedPromptImage,
    mcp::AcpMcpAttenuationReport,
    protocol::{
        ACP_DEFAULT_MODE_ID, AcpClientProfile, AcpError, AcpPromptUsage, AcpSessionConfigOption,
        AcpSessionModeState, build_standard_config_options,
    },
};

pub(super) const DEFAULT_IN_MEMORY_MODEL: &str = "oms/default-model";
pub(super) const DEFAULT_COST_PER_TOKEN_USD: f64 = 0.000_002;

#[derive(Debug, Clone)]
pub(super) struct SessionRecord {
    pub(super) session_id: SessionId,
    pub(super) branch_id: BranchId,
    pub(super) lease_epoch: LeaseEpoch,
    pub(super) next_run_id: RunId,
    pub(super) next_turn_id: TurnId,
    pub(super) next_call_id: LogicalCallId,
    pub(super) cwd: Option<String>,
    pub(super) workspace_handle: Option<ResourceHandleId>,
    pub(super) title: Option<String>,
    pub(super) mode_id: String,
    pub(super) model: String,
    pub(super) effort: EffortPolicy,
    pub(super) steering_messages: Vec<String>,
    pub(super) cancelled_runs: Vec<u64>,
    pub(super) prompt_history: Vec<String>,
    pub(super) prompt_images: Vec<DecodedPromptImage>,
    pub(super) mcp_report: AcpMcpAttenuationReport,
    pub(super) cumulative_usage: AcpPromptUsage,
    pub(super) pending_usage: BTreeMap<(u64, u64), AcpPromptUsage>,
    pub(super) updated_at_unix_ms: u64,
}

impl SessionRecord {
    pub(super) fn mode_state(&self) -> AcpSessionModeState {
        AcpSessionModeState::default_modes(&self.mode_id)
    }

    pub(super) fn config_options(
        &self,
        available_models: &[String],
    ) -> Vec<AcpSessionConfigOption> {
        build_standard_config_options(&self.mode_id, &self.model, available_models, self.effort)
    }
}

pub(super) struct BackendState {
    pub(super) next_session_id: SessionId,
    pub(super) next_branch_id: BranchId,
    pub(super) sessions: BTreeMap<String, SessionRecord>,
    pub(super) authenticated_method: Option<String>,
    pub(super) client_profile: AcpClientProfile,
}

impl BackendState {
    pub(super) const fn new() -> Self {
        Self {
            next_session_id: SessionId::initial(),
            next_branch_id: BranchId::initial(),
            sessions: BTreeMap::new(),
            authenticated_method: None,
            client_profile: AcpClientProfile {
                capabilities: crate::protocol::AcpClientCapabilities {
                    fs: crate::protocol::AcpFsCapabilities {
                        read_text_file: false,
                        write_text_file: false,
                    },
                    terminal: false,
                },
                auth: crate::protocol::AcpAuthCapabilities { terminal: false },
                elicitation: crate::protocol::AcpElicitationCapabilities {
                    form: false,
                    url: false,
                },
            },
        }
    }

    /// Re-hydrate a session record from a persisted handle remap when a fresh backend instance
    /// resumes a handle whose durable target exists across restart.
    pub(super) fn materialize_resumed_session<'state>(
        &'state mut self,
        target_key: &str,
        workspace_handle: Option<ResourceHandleId>,
        cwd: Option<String>,
    ) -> Result<&'state mut SessionRecord, AcpError> {
        if !self.sessions.contains_key(target_key) {
            let sid = parse_session_number(target_key).map_or(self.next_session_id, SessionId::new);
            if sid.as_u64() >= self.next_session_id.as_u64() {
                self.next_session_id = sid
                    .checked_next()
                    .map_err(|error| AcpError::Io(error.to_string()))?;
            }
            let rec = SessionRecord {
                session_id: sid,
                branch_id: BranchId::initial(),
                lease_epoch: LeaseEpoch::initial(),
                next_run_id: RunId::initial(),
                next_turn_id: TurnId::initial(),
                next_call_id: LogicalCallId::initial(),
                cwd,
                workspace_handle,
                title: None,
                mode_id: ACP_DEFAULT_MODE_ID.to_owned(),
                model: DEFAULT_IN_MEMORY_MODEL.to_owned(),
                effort: EffortPolicy::Auto,
                steering_messages: Vec::new(),
                cancelled_runs: Vec::new(),
                prompt_history: Vec::new(),
                prompt_images: Vec::new(),
                mcp_report: AcpMcpAttenuationReport::default(),
                cumulative_usage: AcpPromptUsage::default(),
                pending_usage: BTreeMap::new(),
                updated_at_unix_ms: now_unix_ms(),
            };
            self.sessions.insert(target_key.to_owned(), rec);
        }
        self.sessions
            .get_mut(target_key)
            .ok_or_else(|| AcpError::SessionNotFound(target_key.to_owned()))
    }
}

pub(super) fn default_in_memory_session_authority() -> CapabilitySet {
    CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            fs_write: false,
            process_spawn: true,
            network_connect: true,
            secret_use: false,
            session_read: true,
            session_append: true,
            artifact_read: true,
            delegate: true,
        },
        resource_scope: ResourceScope::Single(1),
        secret_scope: ResourceScope::Empty,
    }
}

pub(super) fn estimate_tokens(text: &str) -> u64 {
    let bytes = text.len() as u64;
    bytes.saturating_add(3) / 4
}

fn parse_session_number(raw: &str) -> Option<u64> {
    let stripped = raw
        .trim()
        .strip_prefix("session:")
        .or_else(|| raw.trim().strip_prefix("sess-"))
        .or_else(|| raw.trim().strip_prefix("session-"))
        .unwrap_or(raw.trim());
    if stripped.is_empty() || !stripped.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    stripped.parse::<u64>().ok().filter(|&val| val > 0)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "milliseconds since the Unix epoch fit in u64 for about 584 million years"
)]
pub(super) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}
