//! Built-in deterministic in-memory backend for integration testing and local use.
//!
//! Supports the full ACP method surface: `authenticate`, `session/new`, `session/load`,
//! `session/list`, `session/resume` (with persisted workspace handle remaps), `session/fork`,
//! `session/close`, `session/set_mode`, `session/set_config_option`, `available_commands_update`,
//! slash-command dispatch, decoded `PromptCapabilities.image` tracking, per-session attenuated
//! `mcpServers`, structured per-prompt token/cost telemetry, and live [`AcpLiveWiring`] hooks.

mod commands;
mod state;

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    BranchId, ContentBlock, EffectLifecycleState, EffortPolicy, EngineEvent, LeaseEpoch,
    LogicalCallId, ProviderFinishReason, ResourceHandleId, RunId, ToolOutcome, ToolOutput,
    ToolProgressUpdate, ToolResultBlock, TurnId,
};
use oms_kernel::CapabilitySet;
use oms_sdk::{Clock, SystemClock};
use serde_json::{Value, json};
use tokio::sync::{Mutex, mpsc};

use self::{
    commands::record_turn_usage,
    state::{
        BackendState, DEFAULT_IN_MEMORY_MODEL, SessionRecord, default_in_memory_session_authority,
    },
};
use super::{AcpClientChannel, AcpSessionBackend};
use crate::{
    bridge::AcpLiveWiring,
    commands::{AcpSlashCommandOutcome, default_builtin_commands, merge_available_commands},
    handles::AcpSessionHandleStore,
    images::{AcpImageLimits, AcpImageUriResolver, DecodedPromptImage, decode_prompt_images},
    mcp::{AcpMcpAttenuationPolicy, AcpMcpAttenuationReport, attenuate_mcp_servers},
    protocol::{
        ACP_CONFIG_MODE_ID, ACP_CONFIG_MODEL_ID, ACP_CONFIG_THINKING_ID, ACP_DEFAULT_MODE_ID,
        ACP_PLAN_MODE_ID, AcpAuthMethod, AcpAvailableCommand, AcpClientProfile, AcpConfigValue,
        AcpError, AcpMcpCapabilities, AcpPromptUsage, AcpSessionInfo, AcpSessionStateSnapshot,
        AuthenticateParams, AuthenticateResult, CancelParams, CancelResult, CloseSessionParams,
        CloseSessionResult, ForkSessionParams, ForkSessionResult, ListSessionsParams,
        ListSessionsResult, LoadSessionParams, LoadSessionResult, NewSessionParams,
        NewSessionResult, PromptParams, PromptResult, ResumeSessionParams, ResumeSessionResult,
        SetSessionConfigOptionParams, SetSessionConfigOptionResult, SetSessionModeParams,
        SetSessionModeResult, SteeringParams, SteeringResult, parse_thinking_config_value,
        validate_model_selector,
    },
};

/// Deterministic in-memory [`AcpSessionBackend`] using checked `oms_contracts` IDs.
pub struct InMemoryAcpBackend {
    state: Mutex<BackendState>,
    handle_store: Arc<AcpSessionHandleStore>,
    wiring: Arc<AcpLiveWiring>,
    mcp_policy: AcpMcpAttenuationPolicy,
    session_authority: CapabilitySet,
    image_limits: AcpImageLimits,
    image_uri_resolver: Option<Arc<dyn AcpImageUriResolver>>,
    available_models: Vec<String>,
    extra_commands: Vec<AcpAvailableCommand>,
    advertise_bootstrap_commands: bool,
    context_window_size: Option<u64>,
    clock: Arc<dyn Clock>,
}

impl Default for InMemoryAcpBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryAcpBackend {
    /// Create a deterministic in-memory ACP backend with default settings (bootstrap
    /// `available_commands_update` notifications disabled until opted in via
    /// [`Self::with_bootstrap_commands`]).
    pub fn new() -> Self {
        Self {
            state: Mutex::new(BackendState::new()),
            handle_store: Arc::new(AcpSessionHandleStore::in_memory()),
            wiring: Arc::new(AcpLiveWiring::default()),
            mcp_policy: AcpMcpAttenuationPolicy::default(),
            session_authority: default_in_memory_session_authority(),
            image_limits: AcpImageLimits::default(),
            image_uri_resolver: None,
            available_models: vec![
                DEFAULT_IN_MEMORY_MODEL.to_owned(),
                "anthropic/claude-sonnet-4-5".to_owned(),
                "openai/gpt-5.4".to_owned(),
            ],
            extra_commands: Vec::new(),
            advertise_bootstrap_commands: false,
            context_window_size: None,
            clock: Arc::new(SystemClock),
        }
    }

    /// Override the [`Clock`] used for session timestamps (`CS-20`).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Enable automatic `available_commands_update` bootstrap notifications after `session/new`,
    /// `session/load`, `session/resume`, and `session/fork`.
    pub const fn with_bootstrap_commands(mut self, enabled: bool) -> Self {
        self.advertise_bootstrap_commands = enabled;
        self
    }

    /// Register extra custom/extension slash commands (filtered against reserved built-in names).
    pub fn with_extra_commands(mut self, commands: Vec<AcpAvailableCommand>) -> Self {
        self.extra_commands = commands;
        self.advertise_bootstrap_commands = true;
        self
    }

    /// Attach a persistent [`AcpSessionHandleStore`] for workspace & session handle remaps.
    pub fn with_handle_store(mut self, store: Arc<AcpSessionHandleStore>) -> Self {
        self.handle_store = store;
        self
    }

    /// Configure the session authority and MCP attenuation policy enforced for `mcpServers`.
    pub fn with_mcp_attenuation(
        mut self,
        session_authority: CapabilitySet,
        policy: AcpMcpAttenuationPolicy,
    ) -> Self {
        self.session_authority = session_authority;
        self.mcp_policy = policy;
        self
    }

    /// Configure decoded image bounds enforced during `session/prompt`.
    pub const fn with_image_limits(mut self, limits: AcpImageLimits) -> Self {
        self.image_limits = limits;
        self
    }

    /// Attach a confined [`AcpImageUriResolver`] for workspace-scoped image URIs.
    pub fn with_image_uri_resolver(mut self, resolver: Arc<dyn AcpImageUriResolver>) -> Self {
        self.image_uri_resolver = Some(resolver);
        self
    }

    /// Enable context-window `usage_update` notifications alongside `PromptResponse.usage`.
    pub const fn with_context_window(mut self, size: u64) -> Self {
        self.context_window_size = Some(size);
        self
    }

    /// Access the live wiring hub (`AcpClientBridge`, `AcpPermissionGate`, `AcpFormElicitor`).
    pub fn wiring(&self) -> &Arc<AcpLiveWiring> {
        &self.wiring
    }

    /// Access the persisted session/workspace handle remap store.
    pub fn handle_store(&self) -> &Arc<AcpSessionHandleStore> {
        &self.handle_store
    }

    /// Persist a handle remap (`protocol_handle -> target_session_id` + workspace handle/cwd) so
    /// subsequent `session/resume` or `session/load` calls resolve to the remapped target.
    pub fn record_handle_remap(
        &self,
        protocol_handle: impl Into<String>,
        target_session_id: impl Into<String>,
        workspace_handle: Option<ResourceHandleId>,
        cwd: Option<String>,
    ) -> Result<(), AcpError> {
        self.handle_store.record_remap(
            protocol_handle,
            target_session_id,
            workspace_handle,
            cwd,
        )?;
        Ok(())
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

    /// Inspect decoded `PromptCapabilities.image` blocks captured for a session.
    pub async fn decoded_images(&self, session_id: &str) -> Vec<DecodedPromptImage> {
        let guard = self.state.lock().await;
        guard
            .sessions
            .get(session_id)
            .map_or_default(|record| record.prompt_images.clone())
    }

    /// Inspect per-session attenuated `mcpServers` report for a session.
    pub async fn mcp_attenuation_report(
        &self,
        session_id: &str,
    ) -> Option<AcpMcpAttenuationReport> {
        let guard = self.state.lock().await;
        guard
            .sessions
            .get(session_id)
            .map(|record| record.mcp_report.clone())
    }

    /// Inspect the last authenticated ACP `methodId`.
    pub async fn authenticated_method(&self) -> Option<String> {
        self.state.lock().await.authenticated_method.clone()
    }

    /// Inspect the negotiated client capability profile.
    pub async fn client_profile(&self) -> AcpClientProfile {
        self.state.lock().await.client_profile.clone()
    }

    fn effective_commands(&self) -> Vec<AcpAvailableCommand> {
        merge_available_commands(&default_builtin_commands(), &self.extra_commands)
    }

    fn resolve_target_key(
        &self,
        raw_session_id: &str,
    ) -> Result<(String, Option<ResourceHandleId>, Option<String>), AcpError> {
        if let Some(remapped) = self.handle_store.resolve(raw_session_id)? {
            Ok((
                remapped.target_session_id,
                remapped.workspace_handle,
                remapped.cwd,
            ))
        } else {
            Ok((raw_session_id.to_owned(), None, None))
        }
    }

    #[expect(
        clippy::let_underscore_must_use,
        reason = "event sends fail only when the receiver is gone, and the turn result is still returned"
    )]
    async fn execute_prompt_with_images(
        &self,
        params: PromptParams,
        decoded_images: Vec<DecodedPromptImage>,
        event_tx: mpsc::Sender<EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        let prompt_text = params.combined_text();
        let (target_key, _, _) = self.resolve_target_key(&params.session_id)?;

        let (sid, bid, lease_epoch, run_id, turn_id, call_id) = {
            let mut guard = self.state.lock().await;
            let rec = guard
                .sessions
                .get_mut(&target_key)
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
            if rec.title.is_none() && !prompt_text.is_empty() {
                rec.title = Some(prompt_text.chars().take(80).collect());
            }
            let image_bytes: u64 = decoded_images
                .iter()
                .fold(0u64, |acc, img| acc.saturating_add(img.bytes.len() as u64));
            rec.prompt_images.extend(decoded_images);
            record_turn_usage(
                rec,
                &prompt_text,
                image_bytes,
                rid.as_u64(),
                tid.as_u64(),
                self.context_window_size,
            );
            rec.updated_at_unix_ms = self.clock.now_unix_ms();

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
                            content_blocks: vec![ContentBlock::Text {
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
}

#[async_trait]
impl AcpSessionBackend for InMemoryAcpBackend {
    async fn attach_client_channel(&self, channel: Arc<AcpClientChannel>) {
        self.wiring.attach_channel(channel);
    }

    async fn on_initialize(&self, profile: AcpClientProfile) {
        self.state.lock().await.client_profile = profile;
    }

    async fn auth_methods(&self, profile: &AcpClientProfile) -> Vec<AcpAuthMethod> {
        AcpAuthMethod::defaults(profile.auth.terminal)
    }

    async fn authenticate(
        &self,
        params: AuthenticateParams,
    ) -> Result<AuthenticateResult, AcpError> {
        let mut guard = self.state.lock().await;
        guard.authenticated_method = Some(params.method_id.clone());
        Ok(AuthenticateResult {
            authenticated: true,
            method_id: params.method_id,
            method_type: None,
        })
    }

    async fn new_session(&self, params: NewSessionParams) -> Result<NewSessionResult, AcpError> {
        let mcp_report = if params.mcp_servers.is_empty() {
            AcpMcpAttenuationReport::default()
        } else {
            attenuate_mcp_servers(
                &params.mcp_servers,
                &self.session_authority,
                &self.mcp_policy,
            )?
        };
        let model = match params
            .model
            .as_deref()
            .map(str::trim)
            .filter(|val| !val.is_empty())
        {
            Some(requested) => {
                validate_model_selector(requested)?;
                requested.to_owned()
            }
            None => DEFAULT_IN_MEMORY_MODEL.to_owned(),
        };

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
        let workspace_handle = params
            .cwd
            .as_deref()
            .and_then(|_| ResourceHandleId::new(format!("ws-{}", sid.as_u64())).ok());
        let rec = SessionRecord {
            session_id: sid,
            branch_id: bid,
            lease_epoch: LeaseEpoch::initial(),
            next_run_id: RunId::initial(),
            next_turn_id: TurnId::initial(),
            next_call_id: LogicalCallId::initial(),
            cwd: params.cwd,
            workspace_handle,
            title: None,
            mode_id: ACP_DEFAULT_MODE_ID.to_owned(),
            model,
            effort: EffortPolicy::Auto,
            steering_messages: Vec::new(),
            cancelled_runs: Vec::new(),
            prompt_history: Vec::new(),
            prompt_images: Vec::new(),
            mcp_report,
            cumulative_usage: AcpPromptUsage::default(),
            pending_usage: BTreeMap::new(),
            updated_at_unix_ms: self.clock.now_unix_ms(),
        };
        guard.sessions.insert(key.clone(), rec);
        Ok(NewSessionResult {
            session_id: key,
            branch_id: bid.as_u64(),
            lease_epoch: LeaseEpoch::initial().as_u64(),
        })
    }

    async fn load_session(&self, params: LoadSessionParams) -> Result<LoadSessionResult, AcpError> {
        let (target_key, remapped_ws, remapped_cwd) =
            self.resolve_target_key(&params.session_id)?;
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&target_key)
            .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?;
        if let Some(branch) = params.branch_id {
            rec.branch_id = BranchId::new(branch);
        }
        if let Some(cwd) = params.cwd.or(remapped_cwd) {
            rec.cwd = Some(cwd);
        }
        if let Some(ws) = remapped_ws {
            rec.workspace_handle = Some(ws);
        }
        rec.lease_epoch = rec
            .lease_epoch
            .checked_next()
            .map_err(|error| AcpError::Io(error.to_string()))?;
        rec.updated_at_unix_ms = self.clock.now_unix_ms();
        Ok(LoadSessionResult {
            session_id: params.session_id,
            branch_id: rec.branch_id.as_u64(),
            lease_epoch: rec.lease_epoch.as_u64(),
            loaded: true,
        })
    }

    async fn list_sessions(
        &self,
        params: ListSessionsParams,
    ) -> Result<ListSessionsResult, AcpError> {
        let offset = params.parsed_offset()?;
        let limit = params.effective_limit();
        let guard = self.state.lock().await;

        let mut matching: Vec<&SessionRecord> = guard
            .sessions
            .values()
            .filter(|rec| {
                params
                    .cwd
                    .as_deref()
                    .is_none_or(|filter| rec.cwd.as_deref() == Some(filter))
            })
            .collect();
        // Deterministic ordering: newest updated first, tie-broken by descending session ID.
        matching.sort_by(|left, right| {
            right
                .updated_at_unix_ms
                .cmp(&left.updated_at_unix_ms)
                .then_with(|| right.session_id.as_u64().cmp(&left.session_id.as_u64()))
        });

        let total = matching.len();
        let page: Vec<AcpSessionInfo> = matching
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|rec| AcpSessionInfo {
                session_id: rec.session_id.to_string(),
                cwd: rec.cwd.clone(),
                title: rec.title.clone(),
                updated_at: Some(rec.updated_at_unix_ms.to_string()),
                branch_id: rec.branch_id.as_u64(),
                lease_epoch: rec.lease_epoch.as_u64(),
                meta: Some(json!({
                    "promptCount": rec.prompt_history.len(),
                    "modeId": rec.mode_id,
                    "model": rec.model,
                })),
            })
            .collect();
        let next_offset = offset.saturating_add(page.len());
        let next_cursor = (next_offset < total).then(|| next_offset.to_string());
        Ok(ListSessionsResult {
            sessions: page,
            next_cursor,
        })
    }

    async fn resume_session(
        &self,
        params: ResumeSessionParams,
    ) -> Result<ResumeSessionResult, AcpError> {
        let remapped_entry = self.handle_store.resolve(&params.session_id)?;
        let mcp_report = if params.mcp_servers.is_empty() {
            None
        } else {
            Some(attenuate_mcp_servers(
                &params.mcp_servers,
                &self.session_authority,
                &self.mcp_policy,
            )?)
        };

        let mut guard = self.state.lock().await;
        let (target_key, remapped_ws, remapped_cwd, was_remapped) = match remapped_entry {
            Some(entry) => (
                entry.target_session_id,
                entry.workspace_handle,
                entry.cwd,
                true,
            ),
            None => (params.session_id.clone(), None, None, false),
        };

        let rec = if guard.sessions.contains_key(&target_key) {
            guard
                .sessions
                .get_mut(&target_key)
                .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?
        } else if was_remapped {
            guard.materialize_resumed_session(
                &target_key,
                remapped_ws.clone(),
                params.cwd.clone().or_else(|| remapped_cwd.clone()),
                self.clock.now_unix_ms(),
            )?
        } else {
            return Err(AcpError::SessionNotFound(params.session_id));
        };

        if let Some(branch) = params.branch_id {
            if branch == 0 {
                return Err(AcpError::InvalidParams(
                    "branchId must be a positive integer".to_owned(),
                ));
            }
            rec.branch_id = BranchId::new(branch);
        }
        if let Some(cwd) = params.cwd.or(remapped_cwd) {
            rec.cwd = Some(cwd);
        }
        if let Some(ws) = remapped_ws {
            rec.workspace_handle = Some(ws);
        }
        if let Some(report) = mcp_report {
            rec.mcp_report = report;
        }
        rec.lease_epoch = rec
            .lease_epoch
            .checked_next()
            .map_err(|error| AcpError::Io(error.to_string()))?;
        rec.updated_at_unix_ms = self.clock.now_unix_ms();

        // Persist workspace handle remap if the handle has a workspace handle or remap.
        if was_remapped || rec.workspace_handle.is_some() {
            self.handle_store.record_remap(
                &params.session_id,
                &target_key,
                rec.workspace_handle.clone(),
                rec.cwd.clone(),
            )?;
        }

        let modes = rec.mode_state();
        let config_options = rec.config_options(&self.available_models);
        Ok(ResumeSessionResult {
            session_id: params.session_id.clone(),
            resolved_session_id: (target_key != params.session_id).then_some(target_key),
            workspace_handle: rec
                .workspace_handle
                .as_ref()
                .map(|handle| handle.as_str().to_owned()),
            branch_id: rec.branch_id.as_u64(),
            lease_epoch: rec.lease_epoch.as_u64(),
            resumed: true,
            modes: Some(modes),
            config_options,
        })
    }

    async fn fork_session(&self, params: ForkSessionParams) -> Result<ForkSessionResult, AcpError> {
        let (target_key, _, _) = self.resolve_target_key(&params.session_id)?;
        let mut guard = self.state.lock().await;
        let parent = guard
            .sessions
            .get(&target_key)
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
            cwd: parent.cwd,
            workspace_handle: parent.workspace_handle,
            title: params.label.or(parent.title),
            mode_id: parent.mode_id,
            model: parent.model,
            effort: parent.effort,
            steering_messages: Vec::new(),
            cancelled_runs: Vec::new(),
            prompt_history: parent.prompt_history,
            prompt_images: Vec::new(),
            mcp_report: parent.mcp_report,
            cumulative_usage: AcpPromptUsage::default(),
            pending_usage: BTreeMap::new(),
            updated_at_unix_ms: self.clock.now_unix_ms(),
        };
        guard.sessions.insert(forked_key.clone(), forked);
        Ok(ForkSessionResult {
            session_id: forked_key,
            parent_session_id: params.session_id,
            branch_id: forked_branch_id.as_u64(),
            lease_epoch: LeaseEpoch::initial().as_u64(),
        })
    }

    async fn close_session(
        &self,
        params: CloseSessionParams,
    ) -> Result<CloseSessionResult, AcpError> {
        let (target_key, _, _) = self.resolve_target_key(&params.session_id)?;
        let removed = {
            let mut guard = self.state.lock().await;
            guard.sessions.remove(&target_key)
        };
        if let Some(rec) = removed {
            self.wiring.approval_memory().forget_session(rec.session_id);
            Ok(CloseSessionResult {
                closed: true,
                session_id: params.session_id,
            })
        } else {
            Ok(CloseSessionResult {
                closed: false,
                session_id: params.session_id,
            })
        }
    }

    async fn set_session_mode(
        &self,
        params: SetSessionModeParams,
    ) -> Result<SetSessionModeResult, AcpError> {
        if !matches!(
            params.mode_id.as_str(),
            ACP_DEFAULT_MODE_ID | ACP_PLAN_MODE_ID
        ) {
            return Err(AcpError::InvalidParams(format!(
                "unsupported ACP mode `{}`",
                params.mode_id
            )));
        }
        let (target_key, _, _) = self.resolve_target_key(&params.session_id)?;
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&target_key)
            .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?;
        rec.mode_id = params.mode_id;
        rec.updated_at_unix_ms = self.clock.now_unix_ms();
        let modes = rec.mode_state();
        let config_options = rec.config_options(&self.available_models);
        Ok(SetSessionModeResult {
            session_id: params.session_id,
            current_mode_id: rec.mode_id.clone(),
            modes: Some(modes),
            config_options,
        })
    }

    async fn set_session_config_option(
        &self,
        params: SetSessionConfigOptionParams,
    ) -> Result<SetSessionConfigOptionResult, AcpError> {
        let AcpConfigValue::String(value) = params.value else {
            return Err(AcpError::InvalidParams(format!(
                "unsupported boolean value for ACP config option `{}`",
                params.config_id
            )));
        };
        let (target_key, _, _) = self.resolve_target_key(&params.session_id)?;
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&target_key)
            .ok_or_else(|| AcpError::SessionNotFound(params.session_id.clone()))?;

        let mut mode_changed = None;
        match params.config_id.as_str() {
            ACP_CONFIG_MODE_ID => {
                if !matches!(value.as_str(), ACP_DEFAULT_MODE_ID | ACP_PLAN_MODE_ID) {
                    return Err(AcpError::InvalidParams(format!(
                        "unsupported ACP mode `{value}`"
                    )));
                }
                rec.mode_id.clone_from(&value);
                mode_changed = Some(value);
            }
            ACP_CONFIG_MODEL_ID => {
                validate_model_selector(&value)?;
                rec.model = value;
            }
            ACP_CONFIG_THINKING_ID => {
                rec.effort = parse_thinking_config_value(&value)?;
            }
            other => {
                return Err(AcpError::InvalidParams(format!(
                    "unknown ACP config option `{other}`"
                )));
            }
        }
        rec.updated_at_unix_ms = self.clock.now_unix_ms();
        let config_options = rec.config_options(&self.available_models);
        Ok(SetSessionConfigOptionResult {
            config_options,
            current_mode_id: mode_changed,
        })
    }

    fn mcp_capabilities(&self) -> AcpMcpCapabilities {
        AcpMcpCapabilities {
            stdio: true,
            http: true,
            sse: true,
        }
    }

    fn supports_images(&self) -> bool {
        true
    }

    async fn validate_session_mcp_servers(&self, mcp_servers: &[Value]) -> Result<(), AcpError> {
        if mcp_servers.is_empty() {
            return Ok(());
        }
        attenuate_mcp_servers(mcp_servers, &self.session_authority, &self.mcp_policy)?;
        Ok(())
    }

    async fn configure_session_mcp_servers(
        &self,
        session_id: &str,
        mcp_servers: Vec<Value>,
    ) -> Result<(), AcpError> {
        let report =
            attenuate_mcp_servers(&mcp_servers, &self.session_authority, &self.mcp_policy)?;
        let (target_key, _, _) = self.resolve_target_key(session_id)?;
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&target_key)
            .ok_or_else(|| AcpError::SessionNotFound(session_id.to_owned()))?;
        rec.mcp_report = report;
        Ok(())
    }

    async fn session_state_snapshot(&self, session_id: &str) -> Option<AcpSessionStateSnapshot> {
        let (target_key, _, _) = self.resolve_target_key(session_id).ok()?;
        let guard = self.state.lock().await;
        let rec = guard.sessions.get(&target_key)?;
        let available_commands = if self.advertise_bootstrap_commands {
            self.effective_commands()
        } else {
            Vec::new()
        };
        Some(AcpSessionStateSnapshot {
            modes: Some(rec.mode_state()),
            config_options: rec.config_options(&self.available_models),
            available_commands,
        })
    }

    async fn available_commands(&self, _session_id: &str) -> Vec<AcpAvailableCommand> {
        if self.advertise_bootstrap_commands {
            self.effective_commands()
        } else {
            Vec::new()
        }
    }

    async fn dispatch_slash_command(
        &self,
        session_id: &str,
        command: &str,
        args: &str,
    ) -> Result<AcpSlashCommandOutcome, AcpError> {
        self.execute_builtin_slash_command(session_id, command, args)
            .await
    }

    async fn prompt(
        &self,
        params: PromptParams,
        event_tx: mpsc::Sender<EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        let decoded_images = decode_prompt_images(
            &params,
            &self.image_limits,
            self.image_uri_resolver.as_deref(),
        )?;
        self.execute_prompt_with_images(params, decoded_images, event_tx)
            .await
    }

    async fn prompt_with_images(
        &self,
        params: PromptParams,
        decoded_images: Vec<DecodedPromptImage>,
        event_tx: mpsc::Sender<EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        if decoded_images.len() > self.image_limits.max_images_per_prompt {
            return Err(AcpError::InvalidParams(format!(
                "prompt exceeds maximum image count ({})",
                self.image_limits.max_images_per_prompt
            )));
        }
        for img in &decoded_images {
            if img.bytes.len() > self.image_limits.max_decoded_bytes {
                return Err(AcpError::InvalidParams(format!(
                    "image exceeds maximum decoded size ({} > {} bytes)",
                    img.bytes.len(),
                    self.image_limits.max_decoded_bytes
                )));
            }
        }
        self.execute_prompt_with_images(params, decoded_images, event_tx)
            .await
    }

    async fn take_prompt_usage(
        &self,
        session_id: &str,
        run_id: u64,
        turn_id: u64,
    ) -> Option<AcpPromptUsage> {
        let (target_key, _, _) = self.resolve_target_key(session_id).ok()?;
        let mut guard = self.state.lock().await;
        let rec = guard.sessions.get_mut(&target_key)?;
        rec.pending_usage.remove(&(run_id, turn_id))
    }

    async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
        let (target_key, _, _) = self.resolve_target_key(&params.session_id)?;
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&target_key)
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
        let (target_key, _, _) = self.resolve_target_key(&params.session_id)?;
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&target_key)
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
