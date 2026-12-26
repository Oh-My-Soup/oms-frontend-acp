//! Fail-closed [`AcpPermissionGate`] (`R16`), epoch-fenced [`AcpSessionApprovalMemory`],
//! structured form [`AcpFormElicitor`], live wire wiring ([`AcpLiveWiring`], [`LiveAcpBackend`]),
//! and attenuated [`AcpClientBridge`] (`R13`) enforcing `oms_kernel::delegate_capabilities` so
//! IDE-delegated FS/terminal operations strictly satisfy `G_bridge ⊆ G_session`.

mod approval_memory;
mod elicitation;
mod wire;

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ApprovalSeverity, BranchId, CapabilitySpec,
    ExecutionContextScope, RelativeResourcePath, SessionId,
};
use oms_kernel::{CapFlags, CapabilitySet, KernelError, ResourceScope, delegate_capabilities};
use oms_sdk::{Clock, SdkError, SystemClock, TrustedApprovalChannel};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub use self::{
    approval_memory::{
        AcpSessionApprovalMemory, MAX_REMEMBERED_ACP_APPROVALS, MAX_REMEMBERED_ACP_BRANCHES,
        RememberedAcpApproval, compute_acp_approval_fingerprint, is_request_allow_cacheable,
    },
    elicitation::{
        AcpElicitationOutcome, AcpElicitationProperty, AcpElicitationRequest, AcpElicitationSchema,
        AcpFormElicitor, MAX_ELICITATION_MESSAGE_BYTES, MAX_ELICITATION_PROPERTIES,
        elicitation_to_host_ui_response, elicitation_wire_params, host_ui_request_to_elicitation,
        parse_elicitation_response,
    },
    wire::{
        AcpLiveWiring, AcpWireClientTransport, AcpWireFormElicitor, AcpWirePermissionResponder,
        LiveAcpBackend, MAX_CLIENT_BRIDGE_FILE_BYTES, MAX_CLIENT_BRIDGE_TERMINAL_BYTES,
    },
};
use crate::{protocol::AcpClientCapabilities, server::within_limit};

/// Errors raised by [`AcpClientBridge`] capability attenuation or delegated execution.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AcpBridgeError {
    #[error("session authority lacks delegation permission (oms-kernel::DelegationDenied)")]
    DelegationDenied,

    #[error(
        "capability amplification rejected: requested bridge authority is not a subset of session authority (oms-kernel::AuthorityAmplification)"
    )]
    AuthorityAmplification,

    #[error("disallowed IDE bridge capability: `{0}` may never be delegated to an IDE client")]
    DisallowedBridgeCapability(&'static str),

    #[error("operation denied: required capability `{0}` not granted to attenuated IDE bridge")]
    CapabilityDenied(&'static str),

    #[error("operation denied: resource scope mismatch for IDE bridge operation")]
    ScopeDenied,

    #[error("invalid relative path: {0}")]
    InvalidPath(String),

    #[error("IDE client transport error: {0}")]
    Transport(String),
}

impl From<KernelError> for AcpBridgeError {
    fn from(err: KernelError) -> Self {
        match err {
            KernelError::DelegationDenied => Self::DelegationDenied,
            KernelError::AuthorityAmplification => Self::AuthorityAmplification,
            _ => Self::CapabilityDenied("kernel_denied"),
        }
    }
}

// ============================================================================
// Fail-Closed ACP Permission Gate (RFC-0001 R16)
// ============================================================================

/// Kind of permission option offered to the IDE user.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcpPermissionOptionKind {
    AllowOnce,
    AllowAlways,
    RejectOnce,
    RejectAlways,
}

/// Single option offered to the IDE permission dialog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpPermissionOption {
    pub option_id: String,
    pub name: String,
    pub kind: AcpPermissionOptionKind,
}

/// Outbound permission prompt request sent to the IDE client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpPermissionRequest {
    pub approval_id: String,
    pub tool_id: String,
    pub summary: String,
    pub severity: ApprovalSeverity,
    pub options: Vec<AcpPermissionOption>,
}

/// Async transport hook delivering a permission prompt to the IDE and returning its raw JSON response.
///
/// Returns `Ok(None)` when the IDE does not respond or closes the connection.
#[async_trait]
pub trait AcpPermissionResponder: Send + Sync {
    async fn request_permission(
        &self,
        req: AcpPermissionRequest,
    ) -> Result<Option<Value>, AcpBridgeError>;
}

/// Security policy governing [`AcpPermissionGate`] fail-closed behavior (`R16`).
#[derive(Debug, Clone)]
pub struct AcpPermissionPolicy {
    /// Longest wait for an IDE permission response before failing closed. `None` (default) waits
    /// until the client answers, cancels the turn, or disconnects.
    pub timeout: Option<Duration>,
    /// When `true` (default), `ApprovalSeverity::Critical` requests fail closed immediately.
    pub block_critical_severity: bool,
    /// When `true` (default), high-risk destructive operations (networked `ProcessSpawn`,
    /// `SecretUse`, or destructive `Delegate`) fail closed immediately at the IDE gate.
    pub block_high_risk_destructive: bool,
    /// Optional execution context scope to attach if `allow_always` is selected on low/medium ops.
    pub scope_for_allow_always: Option<ExecutionContextScope>,
}

impl Default for AcpPermissionPolicy {
    fn default() -> Self {
        Self {
            timeout: None,
            block_critical_severity: true,
            block_high_risk_destructive: true,
            scope_for_allow_always: None,
        }
    }
}

/// Fail-closed ACP permission gate implementing [`oms_sdk::TrustedApprovalChannel`] (`R16`).
///
/// Guarantees:
/// - High-risk destructive operations & critical severity fail closed (`hard_denial = true`).
/// - Missing response, timeout, transport error, or malformed JSON response ALL fail closed (`Denied`).
/// - Unrecognized `optionId` or unknown `outcome` fails closed (`Denied`).
/// - `allow_always` and `reject_always` decisions are remembered strictly per `(session_id,
///   branch_id, capability_fingerprint)` fenced by `(lease_epoch, policy_epoch, capability_epoch)`
///   in [`AcpSessionApprovalMemory`], with denials always dominating allows (`R13`, `R16`).
pub struct AcpPermissionGate {
    responder: Arc<dyn AcpPermissionResponder>,
    policy: AcpPermissionPolicy,
    approval_memory: Arc<AcpSessionApprovalMemory>,
    clock: Arc<dyn Clock>,
}

impl AcpPermissionGate {
    pub fn new(responder: Arc<dyn AcpPermissionResponder>, policy: AcpPermissionPolicy) -> Self {
        Self::with_approval_memory(responder, policy, Arc::new(AcpSessionApprovalMemory::new()))
    }

    /// Construct an [`AcpPermissionGate`] sharing an epoch-fenced [`AcpSessionApprovalMemory`].
    pub fn with_approval_memory(
        responder: Arc<dyn AcpPermissionResponder>,
        policy: AcpPermissionPolicy,
        approval_memory: Arc<AcpSessionApprovalMemory>,
    ) -> Self {
        Self {
            responder,
            policy,
            approval_memory,
            clock: Arc::new(SystemClock),
        }
    }

    /// Override the [`Clock`] used for approval decision timestamps (`CS-20`).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Access the underlying epoch-fenced [`AcpSessionApprovalMemory`].
    pub fn approval_memory(&self) -> &Arc<AcpSessionApprovalMemory> {
        &self.approval_memory
    }

    /// Forget every remembered approval across all branches of `session_id`.
    pub fn forget_session_approvals(&self, session_id: SessionId) -> usize {
        self.approval_memory.forget_session(session_id)
    }

    /// Forget every remembered approval for `(session_id, branch_id)`.
    pub fn forget_branch_approvals(&self, session_id: SessionId, branch_id: BranchId) -> usize {
        self.approval_memory.forget_branch(session_id, branch_id)
    }

    fn is_high_risk_destructive(&self, req: &ApprovalRequest) -> Option<&'static str> {
        if self.policy.block_critical_severity && req.severity == ApprovalSeverity::Critical {
            return Some("critical severity operations are blocked at the IDE permission gate");
        }
        if !self.policy.block_high_risk_destructive {
            return None;
        }
        for cap in &req.requested_capabilities {
            match cap {
                CapabilitySpec::SecretUse { .. } => {
                    return Some("secret_use capability cannot be approved via IDE bridge");
                }
                CapabilitySpec::ProcessSpawn {
                    allow_network: true,
                    ..
                } => {
                    return Some("networked process_spawn is blocked as high-risk destructive");
                }
                CapabilitySpec::Delegate { .. } => {
                    return Some("delegation escalation cannot be approved via IDE bridge");
                }
                CapabilitySpec::ProcessSpawn {
                    allow_network: false,
                    ..
                }
                | CapabilitySpec::FsRead { .. }
                | CapabilitySpec::FsWrite { .. }
                | CapabilitySpec::NetworkConnect { .. }
                | CapabilitySpec::SessionRead { .. }
                | CapabilitySpec::SessionAppend { .. }
                | CapabilitySpec::ArtifactRead { .. } => {}
            }
        }
        None
    }

    fn default_options(&self, req: &ApprovalRequest) -> Vec<AcpPermissionOption> {
        let mut opts = vec![AcpPermissionOption {
            option_id: "allow_once".to_owned(),
            name: "Allow once".to_owned(),
            kind: AcpPermissionOptionKind::AllowOnce,
        }];
        if is_request_allow_cacheable(req) && self.policy.scope_for_allow_always.is_some() {
            opts.push(AcpPermissionOption {
                option_id: "allow_always".to_owned(),
                name: "Allow for scope".to_owned(),
                kind: AcpPermissionOptionKind::AllowAlways,
            });
        }
        opts.push(AcpPermissionOption {
            option_id: "reject_once".to_owned(),
            name: "Reject".to_owned(),
            kind: AcpPermissionOptionKind::RejectOnce,
        });
        opts.push(AcpPermissionOption {
            option_id: "reject_always".to_owned(),
            name: "Always reject".to_owned(),
            kind: AcpPermissionOptionKind::RejectAlways,
        });
        opts
    }

    fn parse_ide_response(
        &self,
        raw: &Value,
        offered: &[AcpPermissionOption],
        req: &ApprovalRequest,
    ) -> ApprovalDecision {
        let now = self.clock.now_unix_ms();

        // Bind the IDE response strictly to the exact pending `approval_id` (`R16`).
        let camel_id = raw.get("approvalId").and_then(Value::as_str);
        let snake_id = raw.get("approval_id").and_then(Value::as_str);
        let response_approval_id = match (camel_id, snake_id) {
            (Some(camel), Some(snake)) if camel != snake => {
                return ApprovalDecision::Denied {
                    reason: "malformed IDE permission response: conflicting `approvalId` and `approval_id` (fail-closed)"
                        .to_owned(),
                    hard_denial: false,
                    decided_at_unix_ms: now,
                };
            }
            (Some(id), _) | (_, Some(id)) => id,
            (None, None) => {
                return ApprovalDecision::Denied {
                    reason: "malformed IDE permission response: missing `approvalId` (fail-closed)"
                        .to_owned(),
                    hard_denial: false,
                    decided_at_unix_ms: now,
                };
            }
        };
        if response_approval_id != req.approval_id {
            return ApprovalDecision::Denied {
                reason: format!(
                    "mismatched IDE permission approval_id `{response_approval_id}` (expected `{}`; fail-closed)",
                    req.approval_id
                ),
                hard_denial: false,
                decided_at_unix_ms: now,
            };
        }

        let Some(outcome_obj) = raw.get("outcome").and_then(Value::as_object) else {
            return ApprovalDecision::Denied {
                reason: "malformed IDE permission response: missing `outcome` object (fail-closed)"
                    .to_owned(),
                hard_denial: false,
                decided_at_unix_ms: now,
            };
        };

        let Some(kind_str) = outcome_obj.get("outcome").and_then(Value::as_str) else {
            return ApprovalDecision::Denied {
                reason: "malformed IDE permission response: missing `outcome.outcome` string (fail-closed)"
                    .to_owned(),
                hard_denial: false,
                decided_at_unix_ms: now,
            };
        };

        match kind_str {
            "cancelled" => ApprovalDecision::Denied {
                reason: "IDE permission prompt cancelled".to_owned(),
                hard_denial: false,
                decided_at_unix_ms: now,
            },
            "selected" => {
                let Some(option_id) = outcome_obj.get("optionId").and_then(Value::as_str) else {
                    return ApprovalDecision::Denied {
                        reason:
                            "malformed IDE permission response: missing `optionId` (fail-closed)"
                                .to_owned(),
                        hard_denial: false,
                        decided_at_unix_ms: now,
                    };
                };
                let Some(matched) = offered.iter().find(|option| option.option_id == option_id)
                else {
                    return ApprovalDecision::Denied {
                        reason: format!(
                            "malformed IDE permission response: unknown optionId `{option_id}` (fail-closed)"
                        ),
                        hard_denial: false,
                        decided_at_unix_ms: now,
                    };
                };

                match matched.kind {
                    AcpPermissionOptionKind::AllowOnce => ApprovalDecision::ApprovedOnce {
                        binding: req.binding.clone(),
                        decided_at_unix_ms: now,
                    },
                    AcpPermissionOptionKind::AllowAlways => {
                        if let Some(scope) = &self.policy.scope_for_allow_always {
                            if is_request_allow_cacheable(req) {
                                self.approval_memory.remember_allow(req, scope.clone());
                            }
                            ApprovalDecision::ApprovedForScope {
                                binding: req.binding.clone(),
                                scope: scope.clone(),
                                decided_at_unix_ms: now,
                            }
                        } else {
                            ApprovalDecision::ApprovedOnce {
                                binding: req.binding.clone(),
                                decided_at_unix_ms: now,
                            }
                        }
                    }
                    AcpPermissionOptionKind::RejectOnce => ApprovalDecision::Denied {
                        reason: "denied by IDE operator".to_owned(),
                        hard_denial: false,
                        decided_at_unix_ms: now,
                    },
                    AcpPermissionOptionKind::RejectAlways => {
                        self.approval_memory.remember_deny(req);
                        ApprovalDecision::Denied {
                            reason: "hard-denied by IDE operator".to_owned(),
                            hard_denial: true,
                            decided_at_unix_ms: now,
                        }
                    }
                }
            }
            other => ApprovalDecision::Denied {
                reason: format!(
                    "malformed IDE permission response: unknown outcome `{other}` (fail-closed)"
                ),
                hard_denial: false,
                decided_at_unix_ms: now,
            },
        }
    }
}

#[async_trait]
impl TrustedApprovalChannel for AcpPermissionGate {
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision, SdkError> {
        let now = self.clock.now_unix_ms();

        // 1. High-risk destructive operations fail closed before even contacting the IDE or cache.
        if let Some(reason) = self.is_high_risk_destructive(&req) {
            return Ok(ApprovalDecision::Denied {
                reason: format!("{reason} (fail-closed)"),
                hard_denial: true,
                decided_at_unix_ms: now,
            });
        }

        // 2. Consult epoch-fenced `(session_id, branch_id)` approval memory (`R13`, `R16`).
        if let Some(remembered) = self.approval_memory.lookup(&req) {
            return Ok(match remembered {
                RememberedAcpApproval::Denied => ApprovalDecision::Denied {
                    reason: "hard-denied by remembered IDE session policy".to_owned(),
                    hard_denial: true,
                    decided_at_unix_ms: now,
                },
                RememberedAcpApproval::Allowed { scope } => ApprovalDecision::ApprovedForScope {
                    binding: req.binding,
                    scope,
                    decided_at_unix_ms: now,
                },
            });
        }

        let options = self.default_options(&req);
        let wire_req = AcpPermissionRequest {
            approval_id: req.approval_id.clone(),
            tool_id: req.binding.tool_id.clone(),
            summary: req.summary.clone(),
            severity: req.severity,
            options: options.clone(),
        };

        // 3. Missing/error/timeout ALL fail closed.
        match within_limit(
            self.policy.timeout,
            self.responder.request_permission(wire_req),
        )
        .await
        {
            Some(Ok(Some(raw_response))) => {
                Ok(self.parse_ide_response(&raw_response, &options, &req))
            }
            Some(Ok(None)) => Ok(ApprovalDecision::Denied {
                reason: "missing IDE permission response (fail-closed)".to_owned(),
                hard_denial: false,
                decided_at_unix_ms: self.clock.now_unix_ms(),
            }),
            Some(Err(err)) => Ok(ApprovalDecision::Denied {
                reason: format!("IDE permission transport failed (fail-closed): {err}"),
                hard_denial: false,
                decided_at_unix_ms: self.clock.now_unix_ms(),
            }),
            None => Ok(ApprovalDecision::Denied {
                reason: "IDE permission request timed out (fail-closed)".to_owned(),
                hard_denial: false,
                decided_at_unix_ms: self.clock.now_unix_ms(),
            }),
        }
    }
}

// ============================================================================
// Attenuated ACP Client Bridge (RFC-0001 R13, oms_kernel::delegate_capabilities)
// ============================================================================

/// Output returned by an IDE-delegated terminal invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcpTerminalOutput {
    pub terminal_id: String,
    pub stdout: String,
    pub exit_code: Option<i32>,
}

/// Low-level IDE transport invoked ONLY after [`AcpClientBridge`] verifies attenuated capabilities.
#[async_trait]
pub trait AcpClientTransport: Send + Sync {
    async fn read_text_file(
        &self,
        session_id: &str,
        relative_path: &RelativeResourcePath,
    ) -> Result<String, AcpBridgeError>;

    async fn write_text_file(
        &self,
        session_id: &str,
        relative_path: &RelativeResourcePath,
        content: &str,
    ) -> Result<(), AcpBridgeError>;

    async fn create_terminal(
        &self,
        session_id: &str,
        command: &str,
        args: &[String],
    ) -> Result<AcpTerminalOutput, AcpBridgeError>;
}

/// Attenuated IDE client bridge strictly enforcing `G_bridge ⊆ G_session` via
/// [`oms_kernel::delegate_capabilities`] (`RFC-0001 R13`).
pub struct AcpClientBridge {
    session_id: String,
    effective_caps: CapabilitySet,
    transport: Arc<dyn AcpClientTransport>,
}

impl AcpClientBridge {
    /// Construct an attenuated [`AcpClientBridge`] from `session_authority` (`G_session`)
    /// and `requested_bridge` (`G_bridge`), enforcing `oms_kernel::delegate_capabilities`
    /// (`G_bridge ⊆ G_session`) and intersecting with IDE-advertised capabilities.
    ///
    /// Rejects:
    /// - Sessions without `delegate` permission (`DelegationDenied`)
    /// - Any capability or scope broader than `G_session` (`AuthorityAmplification`)
    /// - Any attempt to delegate `secret_use` or transitive `delegate` to the IDE bridge
    pub fn attenuate(
        session_id: impl Into<String>,
        session_authority: &CapabilitySet,
        requested_bridge: &CapabilitySet,
        client_advertised: &AcpClientCapabilities,
        transport: Arc<dyn AcpClientTransport>,
    ) -> Result<Self, AcpBridgeError> {
        // Hard boundary: IDE bridges NEVER hold secret_use or transitive delegate rights.
        if requested_bridge.flags.secret_use
            || requested_bridge.secret_scope != ResourceScope::Empty
        {
            return Err(AcpBridgeError::DisallowedBridgeCapability("secret_use"));
        }
        if requested_bridge.flags.delegate {
            return Err(AcpBridgeError::DisallowedBridgeCapability("delegate"));
        }

        // Formal kernel non-amplification check: G_bridge ⊆ G_session.
        let delegated = delegate_capabilities(session_authority, requested_bridge)?;

        // Intersect delegated flags with what the IDE client actually advertised.
        let advertised_flags = CapFlags {
            fs_read: client_advertised.fs.read_text_file,
            fs_write: client_advertised.fs.write_text_file,
            process_spawn: client_advertised.terminal,
            network_connect: false,
            secret_use: false,
            session_read: false,
            session_append: false,
            artifact_read: false,
            delegate: false,
        };
        let advertised_cap_set = CapabilitySet {
            flags: advertised_flags,
            resource_scope: ResourceScope::Any,
            secret_scope: ResourceScope::Empty,
        };
        let effective_caps = delegated.intersect(&advertised_cap_set);
        debug_assert!(effective_caps.subset_of(session_authority));

        Ok(Self {
            session_id: session_id.into(),
            effective_caps,
            transport,
        })
    }

    /// Inspect the verified attenuated capability set (`G_bridge ⊆ G_session`).
    pub fn effective_capabilities(&self) -> CapabilitySet {
        self.effective_caps
    }

    /// Delegated `fs/read_text_file` guarded by `fs_read` capability, `ResourceScope`,
    /// and lexical [`RelativeResourcePath`] validation.
    pub async fn read_text_file(
        &self,
        raw_relative_path: &str,
        target_scope: ResourceScope,
    ) -> Result<String, AcpBridgeError> {
        let required = CapabilitySet {
            flags: CapFlags {
                fs_read: true,
                ..CapFlags::empty()
            },
            resource_scope: target_scope,
            secret_scope: ResourceScope::Empty,
        };
        self.check_operation(&required, "fs_read")?;
        let rel = RelativeResourcePath::parse(raw_relative_path)
            .map_err(|error| AcpBridgeError::InvalidPath(error.to_string()))?;
        self.transport.read_text_file(&self.session_id, &rel).await
    }

    /// Delegated `fs/write_text_file` guarded by `fs_write` capability, `ResourceScope`,
    /// and lexical [`RelativeResourcePath`] validation.
    pub async fn write_text_file(
        &self,
        raw_relative_path: &str,
        content: &str,
        target_scope: ResourceScope,
    ) -> Result<(), AcpBridgeError> {
        let required = CapabilitySet {
            flags: CapFlags {
                fs_write: true,
                ..CapFlags::empty()
            },
            resource_scope: target_scope,
            secret_scope: ResourceScope::Empty,
        };
        self.check_operation(&required, "fs_write")?;
        let rel = RelativeResourcePath::parse(raw_relative_path)
            .map_err(|error| AcpBridgeError::InvalidPath(error.to_string()))?;
        self.transport
            .write_text_file(&self.session_id, &rel, content)
            .await
    }

    /// Delegated `terminal/create` guarded by `process_spawn` capability and `ResourceScope`.
    pub async fn create_terminal(
        &self,
        command: &str,
        args: &[String],
        target_scope: ResourceScope,
    ) -> Result<AcpTerminalOutput, AcpBridgeError> {
        let required = CapabilitySet {
            flags: CapFlags {
                process_spawn: true,
                ..CapFlags::empty()
            },
            resource_scope: target_scope,
            secret_scope: ResourceScope::Empty,
        };
        self.check_operation(&required, "process_spawn")?;
        self.transport
            .create_terminal(&self.session_id, command, args)
            .await
    }

    fn check_operation(
        &self,
        required: &CapabilitySet,
        cap_name: &'static str,
    ) -> Result<(), AcpBridgeError> {
        if matches!(required.resource_scope, ResourceScope::Empty)
            || matches!(self.effective_caps.resource_scope, ResourceScope::Empty)
        {
            return Err(AcpBridgeError::CapabilityDenied(cap_name));
        }
        if !required.flags.subset_of(&self.effective_caps.flags) {
            return Err(AcpBridgeError::CapabilityDenied(cap_name));
        }
        if !required
            .resource_scope
            .subset_of(&self.effective_caps.resource_scope)
        {
            return Err(AcpBridgeError::ScopeDenied);
        }
        Ok(())
    }
}
