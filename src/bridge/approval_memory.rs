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

/// Hard maximum distinct `(session_id, branch_id)` scopes tracked concurrently (`CS-37`).
pub const MAX_REMEMBERED_ACP_BRANCHES: usize = 256;

type SessionBranchKey = (SessionId, BranchId);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EpochStamp {
    lease: LeaseEpoch,
    policy: PolicyEpoch,
    capability: CapabilityEpoch,
}

impl EpochStamp {
    fn is_older_than(self, live: Self) -> bool {
        self.lease < live.lease || self.policy < live.policy || self.capability < live.capability
    }

    fn is_newer_than(self, live: Self) -> bool {
        self.lease > live.lease || self.policy > live.policy || self.capability > live.capability
    }
}

#[derive(Debug, Default)]
struct BranchApprovals {
    last_seq: u64,
    entries: BTreeMap<String, RememberedEntry>,
}

impl BranchApprovals {
    fn has_live_denial(&self) -> bool {
        self.entries
            .values()
            .any(|entry| matches!(entry.decision, RememberedAcpApproval::Denied))
    }
}

#[derive(Debug, Default)]
struct ApprovalMemoryState {
    seq: u64,
    branches: BTreeMap<SessionBranchKey, BranchApprovals>,
}

impl ApprovalMemoryState {
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.saturating_add(1);
        self.seq
    }

    fn evict_branch_for_capacity(&mut self, allow_evicting_denials: bool) -> bool {
        self.branches.retain(|_, bucket| !bucket.entries.is_empty());
        if self.branches.len() < MAX_REMEMBERED_ACP_BRANCHES {
            return true;
        }
        let allow_only_lru = self
            .branches
            .iter()
            .filter(|(_, bucket)| !bucket.has_live_denial())
            .min_by_key(|(_, bucket)| bucket.last_seq)
            .map(|(key, _)| *key);
        if let Some(victim) = allow_only_lru {
            self.branches.remove(&victim);
            return true;
        }
        if !allow_evicting_denials {
            return false;
        }
        let oldest = self
            .branches
            .iter()
            .min_by_key(|(_, bucket)| bucket.last_seq)
            .map(|(key, _)| *key);
        if let Some(victim) = oldest {
            self.branches.remove(&victim);
            return true;
        }
        false
    }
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
    state: Mutex<ApprovalMemoryState>,
}

impl AcpSessionApprovalMemory {
    /// Construct an empty approval memory store.
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(ApprovalMemoryState {
                seq: 0,
                branches: BTreeMap::new(),
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ApprovalMemoryState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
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
        let entry = guard.branches.get(&key)?.entries.get(&fingerprint)?;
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
    /// Prunes stale-epoch entries before checking per-branch capacity, enforces
    /// [`MAX_REMEMBERED_ACP_BRANCHES`], and never overwrites an existing live hard denial.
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
        if !guard.branches.contains_key(&key) && !guard.evict_branch_for_capacity(false) {
            return false;
        }
        let seq = guard.next_seq();
        let bucket = guard.branches.entry(key).or_default();
        if bucket
            .entries
            .values()
            .any(|existing| existing.stamp.is_newer_than(stamp))
        {
            if bucket.entries.is_empty() {
                guard.branches.remove(&key);
            }
            return false;
        }
        bucket
            .entries
            .retain(|_, existing| !existing.stamp.is_older_than(stamp));

        if let Some(existing) = bucket.entries.get(&fingerprint) {
            if existing.stamp == stamp && matches!(existing.decision, RememberedAcpApproval::Denied)
            {
                return false;
            }
        } else if bucket.entries.len() >= MAX_REMEMBERED_ACP_APPROVALS {
            return false;
        }

        bucket.last_seq = seq;
        bucket.entries.insert(
            fingerprint,
            RememberedEntry {
                stamp,
                decision: RememberedAcpApproval::Allowed { scope },
            },
        );
        true
    }

    /// Remember a `reject_always` hard denial for `req`.
    ///
    /// Prunes stale-epoch entries first, evicts a live `Allowed` entry if the branch is full so
    /// hard denials strictly dominate allows (`R16`), and enforces [`MAX_REMEMBERED_ACP_BRANCHES`].
    pub fn remember_deny(&self, req: &ApprovalRequest) -> bool {
        let key = (req.binding.session_id, req.binding.branch_id);
        let fingerprint = compute_acp_approval_fingerprint(req);
        let stamp = EpochStamp {
            lease: req.binding.lease_epoch,
            policy: req.binding.policy_epoch,
            capability: req.binding.capability_epoch,
        };

        let mut guard = self.lock();
        if !guard.branches.contains_key(&key) && !guard.evict_branch_for_capacity(true) {
            return false;
        }
        let seq = guard.next_seq();
        let bucket = guard.branches.entry(key).or_default();
        if bucket
            .entries
            .values()
            .any(|existing| existing.stamp.is_newer_than(stamp))
        {
            if bucket.entries.is_empty() {
                guard.branches.remove(&key);
            }
            return false;
        }
        bucket
            .entries
            .retain(|_, existing| !existing.stamp.is_older_than(stamp));

        if !bucket.entries.contains_key(&fingerprint)
            && bucket.entries.len() >= MAX_REMEMBERED_ACP_APPROVALS
        {
            let allow_victim = bucket
                .entries
                .iter()
                .find(|(_, existing)| {
                    matches!(existing.decision, RememberedAcpApproval::Allowed { .. })
                })
                .map(|(fp, _)| fp.clone());
            if let Some(victim) = allow_victim {
                bucket.entries.remove(&victim);
            } else {
                return false;
            }
        }

        bucket.last_seq = seq;
        bucket.entries.insert(
            fingerprint,
            RememberedEntry {
                stamp,
                decision: RememberedAcpApproval::Denied,
            },
        );
        true
    }

    /// Count distinct `(session_id, branch_id)` scopes currently tracked in memory.
    pub fn branch_count(&self) -> usize {
        self.lock().branches.len()
    }

    /// Count remembered entries for `(session_id, branch_id)`.
    pub fn count_for_branch(&self, session_id: SessionId, branch_id: BranchId) -> usize {
        self.lock()
            .branches
            .get(&(session_id, branch_id))
            .map_or(0, |bucket| bucket.entries.len())
    }

    /// Forget every remembered entry for `(session_id, branch_id)`, returning the cleared count.
    pub fn forget_branch(&self, session_id: SessionId, branch_id: BranchId) -> usize {
        self.lock()
            .branches
            .remove(&(session_id, branch_id))
            .map_or(0, |bucket| bucket.entries.len())
    }

    /// Forget every remembered entry across all branches of `session_id`, returning cleared count.
    pub fn forget_session(&self, session_id: SessionId) -> usize {
        let mut guard = self.lock();
        let keys: Vec<SessionBranchKey> = guard
            .branches
            .keys()
            .copied()
            .filter(|(sid, _)| *sid == session_id)
            .collect();
        let mut cleared = 0usize;
        for key in keys {
            if let Some(removed) = guard.branches.remove(&key) {
                cleared = cleared.saturating_add(removed.entries.len());
            }
        }
        cleared
    }

    /// Forget every remembered entry across all sessions, returning cleared count.
    pub fn clear_all(&self) -> usize {
        let mut guard = self.lock();
        let total = guard.branches.values().fold(0usize, |acc, bucket| {
            acc.saturating_add(bucket.entries.len())
        });
        guard.branches.clear();
        total
    }
}
