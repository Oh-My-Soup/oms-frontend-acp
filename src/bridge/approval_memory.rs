//! Bounded, epoch-fenced `(session_id, branch_id)` approval memory for [`crate::bridge::AcpPermissionGate`]
//! (`R13`, `R16`, `CS-34`, `CS-37`).
//!
//! Guarantees:
//! - Strictly scoped to `(session_id, branch_id, capability_fingerprint)` plus exact live
//!   `(lease_epoch, policy_epoch, capability_epoch)` — any branch switch, lease takeover, policy
//!   update, or capability epoch bump invalidates cached entries immediately.
//! - High-risk capabilities (`ProcessSpawn`, `SecretUse`, `Delegate`), `High`/`Critical` severity,
//!   and `SpeculationClass::Effectful` requests are NEVER cached as allowed.
//! - Remembered hard denials (`reject_always`) ALWAYS take precedence over remembered allows.
//! - Hard per-branch entry bound ([`MAX_REMEMBERED_ACP_APPROVALS`]).

use std::{
    collections::BTreeMap,
    sync::{Mutex, MutexGuard, PoisonError},
};

use oms_contracts::{
    ApprovalRequest, ApprovalSeverity, BranchId, CapabilityEpoch, CapabilitySpec, ContentDigest,
    ExecutionContextScope, LeaseEpoch, PolicyEpoch, ResourceHandleId, SessionId, SpeculationClass,
};
use serde_json::json;

/// Hard maximum remembered approval entries stored per `(session_id, branch_id)` (`CS-37`).
pub const MAX_REMEMBERED_ACP_APPROVALS: usize = 512;

type SessionBranchKey = (SessionId, BranchId);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EpochStamp {
    lease: LeaseEpoch,
    policy: PolicyEpoch,
    capability: CapabilityEpoch,
}

/// Decision remembered in [`AcpSessionApprovalMemory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RememberedAcpApproval {
    /// Previously approved for the exact bound `ExecutionContextScope`.
    Allowed { scope: ExecutionContextScope },
    /// Previously hard-denied (`reject_always`); takes precedence over any allow.
    Denied,
}

#[derive(Debug, Clone)]
struct RememberedEntry {
    stamp: EpochStamp,
    decision: RememberedAcpApproval,
}

/// Returns `true` iff `req` is eligible for `allow_always` session-scoped approval caching
/// (`R13`, `R16`).
///
/// `High`/`Critical` severity, `SpeculationClass::Effectful`, and `ProcessSpawn` / `SecretUse` /
/// `Delegate` capabilities are NEVER cacheable as allowed.
pub fn is_request_allow_cacheable(req: &ApprovalRequest) -> bool {
    if req.severity >= ApprovalSeverity::High {
        return false;
    }
    if req.speculation_class == SpeculationClass::Effectful {
        return false;
    }
    !req.requested_capabilities.iter().any(|cap| {
        matches!(
            cap,
            CapabilitySpec::ProcessSpawn { .. }
                | CapabilitySpec::SecretUse { .. }
                | CapabilitySpec::Delegate { .. }
        )
    })
}

/// Compute a deterministic SHA-256 capability fingerprint binding `module_digest`, `tool_id`,
/// canonical sorted `requested_capabilities`, and sorted `resolved_resource_ids`.
pub fn compute_acp_approval_fingerprint(req: &ApprovalRequest) -> String {
    let mut cap_json: Vec<String> = req
        .requested_capabilities
        .iter()
        .map(|cap| serde_json::to_string(cap).unwrap_or_default())
        .collect();
    cap_json.sort();
    cap_json.dedup();

    let mut handles: Vec<&str> = req
        .binding
        .resolved_resource_ids
        .iter()
        .map(ResourceHandleId::as_str)
        .collect();
    handles.sort_unstable();
    handles.dedup();

    let payload = json!({
        "module_digest": req.binding.module_digest.as_hex(),
        "tool_id": req.binding.tool_id,
        "capabilities": cap_json,
        "handles": handles,
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    ContentDigest::sha256_of(&bytes).as_hex().to_owned()
}

/// Thread-safe, strictly `(session_id, branch_id)`-scoped, epoch-fenced approval memory for
/// [`crate::bridge::AcpPermissionGate`].
#[derive(Debug, Default)]
pub struct AcpSessionApprovalMemory {
    entries: Mutex<BTreeMap<SessionBranchKey, BTreeMap<String, RememberedEntry>>>,
}

impl AcpSessionApprovalMemory {
    /// Construct an empty approval memory store.
    pub const fn new() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
        }
    }

    fn lock(
        &self,
    ) -> MutexGuard<'_, BTreeMap<SessionBranchKey, BTreeMap<String, RememberedEntry>>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Look up a remembered approval or hard denial for `req` under its exact live
    /// `(session_id, branch_id, lease_epoch, policy_epoch, capability_epoch)` tuple.
    pub fn lookup(&self, req: &ApprovalRequest) -> Option<RememberedAcpApproval> {
        let key = (req.binding.session_id, req.binding.branch_id);
        let fingerprint = compute_acp_approval_fingerprint(req);
        let live = EpochStamp {
            lease: req.binding.lease_epoch,
            policy: req.binding.policy_epoch,
            capability: req.binding.capability_epoch,
        };
        let guard = self.lock();
        let entry = guard.get(&key)?.get(&fingerprint)?;
        if entry.stamp != live {
            return None;
        }
        match &entry.decision {
            RememberedAcpApproval::Denied => Some(RememberedAcpApproval::Denied),
            RememberedAcpApproval::Allowed { scope } => {
                if is_request_allow_cacheable(req) {
                    Some(RememberedAcpApproval::Allowed {
                        scope: scope.clone(),
                    })
                } else {
                    None
                }
            }
        }
    }

    /// Remember an `allow_always` decision for `req` and `scope` if eligible and within bounds.
    ///
    /// Never overwrites an existing live hard denial for the same fingerprint and epochs.
    pub fn remember_allow(&self, req: &ApprovalRequest, scope: ExecutionContextScope) -> bool {
        if !is_request_allow_cacheable(req) {
            return false;
        }
        let key = (req.binding.session_id, req.binding.branch_id);
        let fingerprint = compute_acp_approval_fingerprint(req);
        let stamp = EpochStamp {
            lease: req.binding.lease_epoch,
            policy: req.binding.policy_epoch,
            capability: req.binding.capability_epoch,
        };

        let mut guard = self.lock();
        let per_branch = guard.entry(key).or_default();
        if let Some(existing) = per_branch.get(&fingerprint) {
            if existing.stamp == stamp && matches!(existing.decision, RememberedAcpApproval::Denied)
            {
                return false;
            }
        } else if per_branch.len() >= MAX_REMEMBERED_ACP_APPROVALS {
            return false;
        }
        per_branch.insert(
            fingerprint,
            RememberedEntry {
                stamp,
                decision: RememberedAcpApproval::Allowed { scope },
            },
        );
        true
    }

    /// Remember a `reject_always` hard denial for `req`. Always overwrites any prior allow entry
    /// for the same fingerprint so denials strictly dominate (`R16`).
    pub fn remember_deny(&self, req: &ApprovalRequest) -> bool {
        let key = (req.binding.session_id, req.binding.branch_id);
        let fingerprint = compute_acp_approval_fingerprint(req);
        let stamp = EpochStamp {
            lease: req.binding.lease_epoch,
            policy: req.binding.policy_epoch,
            capability: req.binding.capability_epoch,
        };

        let mut guard = self.lock();
        let per_branch = guard.entry(key).or_default();
        if !per_branch.contains_key(&fingerprint)
            && per_branch.len() >= MAX_REMEMBERED_ACP_APPROVALS
        {
            return false;
        }
        per_branch.insert(
            fingerprint,
            RememberedEntry {
                stamp,
                decision: RememberedAcpApproval::Denied,
            },
        );
        true
    }

    /// Count remembered entries for `(session_id, branch_id)`.
    pub fn count_for_branch(&self, session_id: SessionId, branch_id: BranchId) -> usize {
        self.lock()
            .get(&(session_id, branch_id))
            .map_or(0, BTreeMap::len)
    }

    /// Forget every remembered entry for `(session_id, branch_id)`, returning the cleared count.
    pub fn forget_branch(&self, session_id: SessionId, branch_id: BranchId) -> usize {
        self.lock()
            .remove(&(session_id, branch_id))
            .map_or(0, |entries| entries.len())
    }

    /// Forget every remembered entry across all branches of `session_id`, returning cleared count.
    pub fn forget_session(&self, session_id: SessionId) -> usize {
        let mut guard = self.lock();
        let keys: Vec<SessionBranchKey> = guard
            .keys()
            .copied()
            .filter(|(sid, _)| *sid == session_id)
            .collect();
        let mut cleared = 0usize;
        for key in keys {
            if let Some(removed) = guard.remove(&key) {
                cleared = cleared.saturating_add(removed.len());
            }
        }
        cleared
    }

    /// Forget every remembered entry across all sessions, returning cleared count.
    pub fn clear_all(&self) -> usize {
        let mut guard = self.lock();
        let total = guard
            .values()
            .fold(0usize, |acc, map| acc.saturating_add(map.len()));
        guard.clear();
        total
    }
}
