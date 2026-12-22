//! Built-in deterministic in-memory backend for integration testing and local use.

use std::collections::BTreeMap;

use async_trait::async_trait;
use oms_contracts::{
    BranchId, ContentBlock, EffectLifecycleState, EngineEvent, LeaseEpoch, LogicalCallId,
    ProviderFinishReason, RunId, SessionId, ToolOutcome, ToolOutput, ToolProgressUpdate,
    ToolResultBlock, TurnId,
};
use serde_json::json;
use tokio::sync::{Mutex, mpsc};

use super::AcpSessionBackend;
use crate::protocol::{
    AcpError, CancelParams, CancelResult, ForkSessionParams, ForkSessionResult, LoadSessionParams,
    LoadSessionResult, NewSessionParams, NewSessionResult, PromptParams, PromptResult,
    SteeringParams, SteeringResult,
};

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
