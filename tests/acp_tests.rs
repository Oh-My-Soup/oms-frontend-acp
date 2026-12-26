//! The ACP server over in-memory streams, the permission gate and the client bridge.

#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ApprovalSeverity, ArtifactDigest, AuthorizationBinding,
    BranchId, CapabilityEpoch, CapabilitySpec, ContentDigest, ContractSlot, LeaseEpoch,
    LogicalCallId, ModuleManifest, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
    SecretHandleId, SessionId, SpeculationClass,
};
use oms_frontend_acp::{
    AcpBridgeError, AcpClientBridge, AcpClientCapabilities, AcpClientTransport, AcpError,
    AcpFsCapabilities, AcpPermissionGate, AcpPermissionPolicy, AcpPermissionRequest,
    AcpPermissionResponder, AcpServer, AcpSessionBackend, AcpTerminalOutput, AcpTextChunk,
    CancelParams, CancelResult, ForkSessionParams, ForkSessionResult, InMemoryAcpBackend,
    LoadSessionParams, LoadSessionResult, NewSessionParams, NewSessionResult, PromptParams,
    PromptResult, SessionUpdate, SteeringParams, SteeringResult, canonical_session_key,
    map_engine_event_to_acp,
};
use oms_kernel::{CapFlags, CapabilitySet, ResourceScope};
use oms_sdk::TrustedApprovalChannel;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

async fn send_rpc<W: AsyncWriteExt + Unpin>(writer: &mut W, msg: Value) {
    let mut line = serde_json::to_string(&msg).unwrap();
    line.push('\n');
    writer.write_all(line.as_bytes()).await.unwrap();
    writer.flush().await.unwrap();
}

async fn read_rpc<R: AsyncBufReadExt + Unpin>(reader: &mut R) -> Value {
    let mut line = String::new();
    let n = reader.read_line(&mut line).await.unwrap();
    assert!(n > 0, "unexpected EOF reading JSON-RPC frame");
    serde_json::from_str(line.trim()).expect("strict JSON-RPC frame on wire")
}

#[test]
fn module_manifest_parses_and_validates() {
    let manifest = ModuleManifest::from_toml_str(include_str!("../oms-module.toml"))
        .expect("oms-module.toml must parse cleanly");
    assert_eq!(manifest.module_id.as_str(), "oms/frontend-acp");
    assert_eq!(manifest.module_package_version.to_string(), "0.1.0");
    assert_eq!(manifest.interfaces.len(), 1);
    assert_eq!(manifest.interfaces[0].slot, ContractSlot::Frontend);
}

#[tokio::test]
async fn duplex_jsonrpc_full_session_lifecycle_prompt_updates_steering_fork_cancel() {
    let backend = Arc::new(InMemoryAcpBackend::new());
    let mut server = AcpServer::new(Arc::clone(&backend));

    // In-memory duplex channels isolating JSON-RPC wire frames cleanly
    let (client_to_server_w, client_to_server_r) = tokio::io::duplex(64 * 1024);
    let (server_to_client_w, server_to_client_r) = tokio::io::duplex(64 * 1024);

    let server_task = tokio::spawn(async move {
        server
            .serve(BufReader::new(client_to_server_r), server_to_client_w)
            .await
            .expect("ACP server exited cleanly");
        server.client_capabilities().clone()
    });

    let mut client_w = client_to_server_w;
    let mut client_r = BufReader::new(server_to_client_r);

    // 1. Pre-initialize call MUST fail cleanly
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 0, "method": "session/new", "params": {} }),
    )
    .await;
    let pre_init = read_rpc(&mut client_r).await;
    assert!(pre_init["error"].is_object());

    // 2. initialize
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": { "readTextFile": true, "writeTextFile": false },
                    "terminal": true
                },
                "clientInfo": { "name": "test-ide", "version": "1.0.0" }
            }
        }),
    )
    .await;
    let init_resp = read_rpc(&mut client_r).await;
    assert_eq!(init_resp["id"], json!(1));
    assert_eq!(init_resp["result"]["protocolVersion"], json!(1));
    assert_eq!(
        init_resp["result"]["agentCapabilities"]["forkSession"],
        json!(true)
    );

    // 3. session/new
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": { "cwd": "/workspace" }
        }),
    )
    .await;
    let new_resp = read_rpc(&mut client_r).await;
    let session_id = new_resp["result"]["sessionId"].as_str().unwrap().to_owned();
    assert_eq!(session_id, "session:1");
    assert_eq!(new_resp["result"]["leaseEpoch"], json!(1));

    // 4. session/load (bumps lease epoch cleanly)
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/load",
            "params": { "sessionId": session_id }
        }),
    )
    .await;
    let load_resp = read_rpc(&mut client_r).await;
    assert_eq!(load_resp["result"]["loaded"], json!(true));
    assert_eq!(load_resp["result"]["leaseEpoch"], json!(2));

    // 5. session/prompt -> expect streamed `session/update` notifications followed by response id=4
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "Inspect Cargo.toml" }]
            }
        }),
    )
    .await;

    let mut updates = Vec::new();
    let prompt_resp = loop {
        let msg = read_rpc(&mut client_r).await;
        if msg.get("id").is_some() {
            break msg;
        }
        assert_eq!(msg["method"], json!("session/update"));
        assert_eq!(msg["params"]["sessionId"], json!(session_id));
        updates.push(msg["params"]["update"].clone());
    };
    assert_eq!(prompt_resp["id"], json!(4));
    assert_eq!(prompt_resp["result"]["stopReason"], json!("end_turn"));

    // Verify all mapped EngineEvent updates arrived in order!
    let update_kinds: Vec<&str> = updates
        .iter()
        .map(|update| update["sessionUpdate"].as_str().unwrap())
        .collect();
    assert_eq!(
        update_kinds,
        vec![
            "session_ready",
            "turn_started",
            "agent_message_chunk",
            "tool_call",
            "tool_call_update",
            "tool_call_update",
            "turn_completed"
        ]
    );
    assert_eq!(
        updates[2]["content"]["text"],
        json!("Echo: Inspect Cargo.toml")
    );

    // 6. _session/steering
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "_session/steering",
            "params": { "sessionId": session_id, "runId": 1, "text": "Focus only on dependencies" }
        }),
    )
    .await;
    let steer_resp = read_rpc(&mut client_r).await;
    assert_eq!(steer_resp["result"]["accepted"], json!(true));
    assert_eq!(
        backend.steering_messages(&session_id).await,
        vec!["Focus only on dependencies".to_owned()]
    );

    // 7. session/fork
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "session/fork",
            "params": { "sessionId": session_id, "label": "experiment" }
        }),
    )
    .await;
    let fork_resp = read_rpc(&mut client_r).await;
    assert_eq!(fork_resp["result"]["parentSessionId"], json!(session_id));
    assert_eq!(fork_resp["result"]["sessionId"], json!("session:2"));
    assert_eq!(fork_resp["result"]["branchId"], json!(2));

    // 8. session/cancel
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "session/cancel",
            "params": { "sessionId": session_id, "runId": 1, "reason": "user aborted" }
        }),
    )
    .await;
    let cancel_resp = read_rpc(&mut client_r).await;
    assert_eq!(cancel_resp["result"]["cancelled"], json!(true));
    assert_eq!(backend.cancelled_runs(&session_id).await, vec![1]);

    // Close client writer -> server exits cleanly
    drop(client_w);
    let negotiated = server_task.await.unwrap();
    assert!(negotiated.fs.read_text_file);
    assert!(!negotiated.fs.write_text_file);
    assert!(negotiated.terminal);
}

// ============================================================================
// Fail-Closed Permission Gate Tests (R16)
// ============================================================================

struct MockResponder {
    mode: MockResponderMode,
}

enum MockResponderMode {
    Return(Option<Value>),
    Delay(Duration),
    Error,
}

#[async_trait]
impl AcpPermissionResponder for MockResponder {
    async fn request_permission(
        &self,
        _req: AcpPermissionRequest,
    ) -> Result<Option<Value>, AcpBridgeError> {
        match &self.mode {
            MockResponderMode::Return(value) => Ok(value.clone()),
            MockResponderMode::Delay(delay) => {
                tokio::time::sleep(*delay).await;
                Ok(Some(json!({
                    "approvalId": "acp-appr-1",
                    "outcome": { "outcome": "selected", "optionId": "allow_once" },
                })))
            }
            MockResponderMode::Error => Err(AcpBridgeError::Transport("broken pipe".to_owned())),
        }
    }
}

fn make_approval_req(severity: ApprovalSeverity, caps: Vec<CapabilitySpec>) -> ApprovalRequest {
    ApprovalRequest {
        approval_id: "acp-appr-1".to_owned(),
        severity,
        summary: "Execute IDE tool action".to_owned(),
        requested_capabilities: caps,
        binding: AuthorizationBinding {
            module_digest: ArtifactDigest::sha256_of(b"acp-module"),
            tool_id: "ide_op".to_owned(),
            finalized_op_digest: ContentDigest::sha256_of(b"op-1"),
            resolved_resource_ids: vec![ResourceHandleId::new("workspace").unwrap()],
            logical_call_id: LogicalCallId::new(1),
            session_id: SessionId::new(1),
            branch_id: BranchId::new(1),
            lease_epoch: LeaseEpoch::new(1),
            policy_epoch: PolicyEpoch::new(1),
            capability_epoch: CapabilityEpoch::new(1),
        },
        speculation_class: SpeculationClass::None,
    }
}

#[tokio::test(start_paused = true)]
async fn default_permission_gate_waits_for_a_client_that_answers_after_ten_minutes() {
    let gate = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Delay(Duration::from_secs(600)),
        }),
        AcpPermissionPolicy::default(),
    );

    let decision = gate
        .request_approval(make_approval_req(ApprovalSeverity::Medium, vec![]))
        .await
        .unwrap();

    assert!(
        matches!(decision, ApprovalDecision::ApprovedOnce { .. }),
        "{decision:?}"
    );
}

#[tokio::test]
async fn permission_gate_fails_closed_on_missing_malformed_timeout_error_and_high_risk() {
    let normal_req = make_approval_req(ApprovalSeverity::Medium, vec![]);

    // 1. Missing IDE response -> Denied
    let gate_missing = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Return(None),
        }),
        AcpPermissionPolicy::default(),
    );
    let dec = gate_missing
        .request_approval(normal_req.clone())
        .await
        .unwrap();
    assert!(matches!(dec, ApprovalDecision::Denied { .. }), "{dec:?}");

    // 2. Malformed JSON response -> Denied
    let gate_malformed = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Return(Some(json!({ "outcome": "not_an_object" }))),
        }),
        AcpPermissionPolicy::default(),
    );
    let dec = gate_malformed
        .request_approval(normal_req.clone())
        .await
        .unwrap();
    assert!(matches!(dec, ApprovalDecision::Denied { .. }), "{dec:?}");

    // 3. Unknown optionId forged by buggy IDE -> Denied
    let gate_unknown_opt = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Return(Some(
                json!({ "outcome": { "outcome": "selected", "optionId": "forged_admin_allow" } }),
            )),
        }),
        AcpPermissionPolicy::default(),
    );
    let dec = gate_unknown_opt
        .request_approval(normal_req.clone())
        .await
        .unwrap();
    assert!(matches!(dec, ApprovalDecision::Denied { .. }), "{dec:?}");

    // 4. Timeout -> Denied
    let gate_timeout = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Delay(Duration::from_millis(200)),
        }),
        AcpPermissionPolicy {
            timeout: Some(Duration::from_millis(25)),
            ..AcpPermissionPolicy::default()
        },
    );
    let dec = gate_timeout
        .request_approval(normal_req.clone())
        .await
        .unwrap();
    assert!(matches!(dec, ApprovalDecision::Denied { .. }), "{dec:?}");

    // 5. Transport error -> Denied
    let gate_err = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Error,
        }),
        AcpPermissionPolicy::default(),
    );
    let dec = gate_err.request_approval(normal_req.clone()).await.unwrap();
    assert!(matches!(dec, ApprovalDecision::Denied { .. }), "{dec:?}");

    // 6. High-risk Critical severity & destructive networked ProcessSpawn / SecretUse -> Hard Denied!
    let allow_responder = Arc::new(MockResponder {
        mode: MockResponderMode::Return(Some(json!({
            "approvalId": "acp-appr-1",
            "outcome": { "outcome": "selected", "optionId": "allow_once" }
        }))),
    });
    let gate_allow = AcpPermissionGate::new(allow_responder, AcpPermissionPolicy::default());

    let critical_req = make_approval_req(ApprovalSeverity::Critical, vec![]);
    let dec_crit = gate_allow.request_approval(critical_req).await.unwrap();
    assert!(
        matches!(
            dec_crit,
            ApprovalDecision::Denied {
                hard_denial: true,
                ..
            }
        ),
        "{dec_crit:?}"
    );

    let secret_req = make_approval_req(
        ApprovalSeverity::Low,
        vec![CapabilitySpec::SecretUse {
            secret_handle: SecretHandleId::new("openai-key").unwrap(),
            destination_origin: "https://api.openai.com".to_owned(),
            operation: "bearer".to_owned(),
        }],
    );
    let dec_sec = gate_allow.request_approval(secret_req).await.unwrap();
    assert!(
        matches!(
            dec_sec,
            ApprovalDecision::Denied {
                hard_denial: true,
                ..
            }
        ),
        "{dec_sec:?}"
    );

    let net_spawn_req = make_approval_req(
        ApprovalSeverity::Medium,
        vec![CapabilitySpec::ProcessSpawn {
            allowed_program_handles: vec![],
            allow_network: true,
        }],
    );
    let dec_spawn = gate_allow.request_approval(net_spawn_req).await.unwrap();
    assert!(
        matches!(
            dec_spawn,
            ApprovalDecision::Denied {
                hard_denial: true,
                ..
            }
        ),
        "{dec_spawn:?}"
    );

    // 7. Valid medium-risk allow_once succeeds bound to exact AuthorizationBinding
    let dec_ok = gate_allow
        .request_approval(normal_req.clone())
        .await
        .unwrap();
    match dec_ok {
        ApprovalDecision::ApprovedOnce { binding, .. } => assert_eq!(binding, normal_req.binding),
        other => panic!("expected ApprovedOnce, got {other:?}"),
    }
}

// ============================================================================
// Attenuated AcpClientBridge Tests (RFC-0001 R13, oms_kernel::delegate_capabilities)
// ============================================================================

struct DummyIdeTransport;

#[async_trait]
impl AcpClientTransport for DummyIdeTransport {
    async fn read_text_file(
        &self,
        _session_id: &str,
        relative_path: &RelativeResourcePath,
    ) -> Result<String, AcpBridgeError> {
        Ok(format!("contents of {}", relative_path.as_str()))
    }

    async fn write_text_file(
        &self,
        _session_id: &str,
        _relative_path: &RelativeResourcePath,
        _content: &str,
    ) -> Result<(), AcpBridgeError> {
        Ok(())
    }

    async fn create_terminal(
        &self,
        _session_id: &str,
        command: &str,
        _args: &[String],
    ) -> Result<AcpTerminalOutput, AcpBridgeError> {
        Ok(AcpTerminalOutput {
            terminal_id: "term-1".to_owned(),
            stdout: format!("ran {command}"),
            exit_code: Some(0),
        })
    }
}

#[tokio::test]
async fn attenuated_client_bridge_enforces_kernel_non_amplification() {
    let transport: Arc<dyn AcpClientTransport> = Arc::new(DummyIdeTransport);
    let ide_caps = AcpClientCapabilities {
        fs: AcpFsCapabilities {
            read_text_file: true,
            write_text_file: true,
        },
        terminal: true,
    };

    // Session has read-only FS + delegate scoped to workspace 42 (NO fs_write, NO process_spawn)
    let session_authority = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            delegate: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(42),
        secret_scope: ResourceScope::Empty,
    };

    // 1. Amplification attempt: requesting fs_write when session only has fs_read MUST be rejected!
    let amplified_flags = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            fs_write: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(42),
        secret_scope: ResourceScope::Empty,
    };
    let err = AcpClientBridge::attenuate(
        "session:1",
        &session_authority,
        &amplified_flags,
        &ide_caps,
        Arc::clone(&transport),
    )
    .err()
    .expect("amplifying fs_write must be rejected by oms_kernel::delegate_capabilities");
    assert_eq!(err, AcpBridgeError::AuthorityAmplification);

    // 2. Scope amplification attempt: ResourceScope::Any or Single(99) broader than Single(42) MUST fail!
    let amplified_scope = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Any,
        secret_scope: ResourceScope::Empty,
    };
    let err = AcpClientBridge::attenuate(
        "session:1",
        &session_authority,
        &amplified_scope,
        &ide_caps,
        Arc::clone(&transport),
    )
    .err()
    .expect("amplifying resource scope must be rejected");
    assert_eq!(err, AcpBridgeError::AuthorityAmplification);

    // 3. Session lacking `delegate` permission -> DelegationDenied!
    let no_delegate_session = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            delegate: false,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(42),
        secret_scope: ResourceScope::Empty,
    };
    let valid_subset = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(42),
        secret_scope: ResourceScope::Empty,
    };
    let err = AcpClientBridge::attenuate(
        "session:1",
        &no_delegate_session,
        &valid_subset,
        &ide_caps,
        Arc::clone(&transport),
    )
    .err()
    .expect("session without delegate flag cannot create bridge");
    assert_eq!(err, AcpBridgeError::DelegationDenied);

    // 4. Attempting to delegate secret_use over IDE bridge is ALWAYS forbidden!
    let secret_session = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            secret_use: true,
            delegate: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(42),
        secret_scope: ResourceScope::Single(7),
    };
    let secret_req = CapabilitySet {
        flags: CapFlags {
            secret_use: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(42),
        secret_scope: ResourceScope::Single(7),
    };
    let err = AcpClientBridge::attenuate(
        "session:1",
        &secret_session,
        &secret_req,
        &ide_caps,
        Arc::clone(&transport),
    )
    .err()
    .expect("secret_use must never be delegated to IDE bridge");
    assert_eq!(
        err,
        AcpBridgeError::DisallowedBridgeCapability("secret_use")
    );

    // 5. Valid attenuated bridge G_bridge ⊆ G_session succeeds and enforces scope & path traversal!
    let bridge = AcpClientBridge::attenuate(
        "session:1",
        &session_authority,
        &valid_subset,
        &ide_caps,
        Arc::clone(&transport),
    )
    .expect("valid attenuated subset succeeds");
    assert!(
        bridge
            .effective_capabilities()
            .subset_of(&session_authority)
    );

    // Permitted read inside scope 42 works
    let text = bridge
        .read_text_file("src/lib.rs", ResourceScope::Single(42))
        .await
        .expect("read within scope succeeds");
    assert_eq!(text, "contents of src/lib.rs");

    // Wrong resource scope is rejected
    let scope_err = bridge
        .read_text_file("src/lib.rs", ResourceScope::Single(999))
        .await
        .expect_err("out-of-scope read rejected");
    assert_eq!(scope_err, AcpBridgeError::ScopeDenied);

    // Path traversal `../etc/passwd` is rejected
    let path_err = bridge
        .read_text_file("../etc/passwd", ResourceScope::Single(42))
        .await
        .expect_err("path traversal rejected");
    assert!(matches!(path_err, AcpBridgeError::InvalidPath(_)));

    // Unpermitted write and terminal spawn are rejected
    let write_err = bridge
        .write_text_file("src/lib.rs", "hack", ResourceScope::Single(42))
        .await
        .expect_err("fs_write denied");
    assert_eq!(write_err, AcpBridgeError::CapabilityDenied("fs_write"));

    let term_err = bridge
        .create_terminal("sh", &[], ResourceScope::Single(42))
        .await
        .expect_err("process_spawn denied");
    assert_eq!(term_err, AcpBridgeError::CapabilityDenied("process_spawn"));
}

// ============================================================================
// Concurrent requests, empty scopes and mismatched approvals
// ============================================================================

struct BlockingCancelBackend {
    prompt_started: Arc<tokio::sync::Notify>,
    cancel_signal: Arc<tokio::sync::Notify>,
    steered: Arc<tokio::sync::Mutex<Vec<String>>>,
}

#[async_trait]
impl AcpSessionBackend for BlockingCancelBackend {
    async fn new_session(&self, _params: NewSessionParams) -> Result<NewSessionResult, AcpError> {
        Ok(NewSessionResult {
            session_id: "session:live".to_owned(),
            branch_id: 1,
            lease_epoch: 1,
        })
    }

    async fn load_session(&self, params: LoadSessionParams) -> Result<LoadSessionResult, AcpError> {
        Ok(LoadSessionResult {
            session_id: params.session_id,
            branch_id: 1,
            lease_epoch: 2,
            loaded: true,
        })
    }

    async fn fork_session(&self, params: ForkSessionParams) -> Result<ForkSessionResult, AcpError> {
        Ok(ForkSessionResult {
            session_id: "session:fork".to_owned(),
            parent_session_id: params.session_id,
            branch_id: 2,
            lease_epoch: 1,
        })
    }

    async fn prompt(
        &self,
        _params: PromptParams,
        event_tx: tokio::sync::mpsc::Sender<oms_contracts::EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        let _ = event_tx
            .send(oms_contracts::EngineEvent::TurnStarted {
                session_id: SessionId::new(1),
                run_id: oms_contracts::RunId::new(1),
                turn_id: oms_contracts::TurnId::new(1),
            })
            .await;
        self.prompt_started.notify_one();
        // Block until `session/cancel` arrives concurrently!
        self.cancel_signal.notified().await;
        Ok(PromptResult {
            stop_reason: "cancelled".to_owned(),
            run_id: 1,
            turn_id: 1,
        })
    }

    async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
        self.steered.lock().await.push(params.text);
        Ok(SteeringResult {
            accepted: true,
            session_id: params.session_id,
            run_id: params.run_id.unwrap_or(1),
        })
    }

    async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError> {
        self.cancel_signal.notify_waiters();
        Ok(CancelResult {
            cancelled: true,
            session_id: params.session_id,
        })
    }
}

#[tokio::test]
async fn concurrent_steering_and_cancel_unblock_in_flight_prompt() {
    let prompt_started = Arc::new(tokio::sync::Notify::new());
    let cancel_signal = Arc::new(tokio::sync::Notify::new());
    let steered = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let backend = Arc::new(BlockingCancelBackend {
        prompt_started: Arc::clone(&prompt_started),
        cancel_signal: Arc::clone(&cancel_signal),
        steered: Arc::clone(&steered),
    });

    let mut server = AcpServer::new(Arc::clone(&backend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);

    let server_task = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .expect("ACP server clean exit");
    });

    // Initialize
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    assert_eq!(read_rpc(&mut client_r).await["id"], json!(1));

    // Fire blocking prompt (id=2) — does NOT finish until `session/cancel` is dispatched!
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": { "sessionId": "session:live", "text": "long running turn" }
        }),
    )
    .await;

    // Wait until prompt is actively running on its background task
    tokio::time::timeout(Duration::from_secs(2), prompt_started.notified())
        .await
        .expect("prompt task must start");

    // Dispatch live `_session/steering` (id=3) WHILE prompt (id=2) is still blocked!
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "_session/steering",
            "params": { "sessionId": "session:live", "text": "change course" }
        }),
    )
    .await;

    // Dispatch live `session/cancel` (id=4) WHILE prompt (id=2) is blocked!
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/cancel",
            "params": { "sessionId": "session:live", "reason": "abort now" }
        }),
    )
    .await;

    // Collect responses for ids 2, 3, and 4 within 2s (proving zero head-of-line deadlock!).
    let mut responses = std::collections::BTreeMap::new();
    tokio::time::timeout(Duration::from_secs(2), async {
        while responses.len() < 3 {
            let msg = read_rpc(&mut client_r).await;
            if let Some(id) = msg.get("id").and_then(Value::as_i64) {
                responses.insert(id, msg);
            }
        }
    })
    .await
    .expect("concurrent steering + cancel must unblock in-flight prompt without deadlock");

    assert_eq!(responses[&3]["result"]["accepted"], json!(true));
    assert_eq!(responses[&4]["result"]["cancelled"], json!(true));
    assert_eq!(responses[&2]["result"]["stopReason"], json!("cancelled"));
    assert_eq!(*steered.lock().await, vec!["change course".to_owned()]);

    drop(client_w);
    server_task.await.unwrap();
}

#[tokio::test]
async fn empty_resource_scope_fails_closed_and_mismatched_approval_id_is_rejected() {
    // 1. `ResourceScope::Empty` as target_scope on a valid Single(42) bridge MUST fail closed!
    let transport: Arc<dyn AcpClientTransport> = Arc::new(DummyIdeTransport);
    let ide_caps = AcpClientCapabilities {
        fs: AcpFsCapabilities {
            read_text_file: true,
            write_text_file: true,
        },
        terminal: true,
    };
    let session_authority = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            fs_write: true,
            process_spawn: true,
            delegate: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(42),
        secret_scope: ResourceScope::Empty,
    };
    let bridge_single = AcpClientBridge::attenuate(
        "session:1",
        &session_authority,
        &CapabilitySet {
            flags: CapFlags {
                fs_read: true,
                fs_write: true,
                process_spawn: true,
                ..CapFlags::empty()
            },
            resource_scope: ResourceScope::Single(42),
            secret_scope: ResourceScope::Empty,
        },
        &ide_caps,
        Arc::clone(&transport),
    )
    .unwrap();

    assert_eq!(
        bridge_single
            .read_text_file("src/lib.rs", ResourceScope::Empty)
            .await
            .unwrap_err(),
        AcpBridgeError::CapabilityDenied("fs_read")
    );
    assert_eq!(
        bridge_single
            .write_text_file("src/lib.rs", "x", ResourceScope::Empty)
            .await
            .unwrap_err(),
        AcpBridgeError::CapabilityDenied("fs_write")
    );
    assert_eq!(
        bridge_single
            .create_terminal("echo", &[], ResourceScope::Empty)
            .await
            .unwrap_err(),
        AcpBridgeError::CapabilityDenied("process_spawn")
    );

    // 2. A bridge whose effective_caps.resource_scope is `ResourceScope::Empty` MUST deny ALL ops!
    let bridge_empty = AcpClientBridge::attenuate(
        "session:1",
        &session_authority,
        &CapabilitySet {
            flags: CapFlags {
                fs_read: true,
                ..CapFlags::empty()
            },
            resource_scope: ResourceScope::Empty,
            secret_scope: ResourceScope::Empty,
        },
        &ide_caps,
        Arc::clone(&transport),
    )
    .unwrap();
    assert_eq!(
        bridge_empty
            .read_text_file("src/lib.rs", ResourceScope::Empty)
            .await
            .unwrap_err(),
        AcpBridgeError::CapabilityDenied("fs_read")
    );
    assert_eq!(
        bridge_empty
            .read_text_file("src/lib.rs", ResourceScope::Single(42))
            .await
            .unwrap_err(),
        AcpBridgeError::CapabilityDenied("fs_read")
    );

    // 3. `parse_ide_response` MUST reject missing or mismatched `approvalId` fail-closed!
    let req = make_approval_req(ApprovalSeverity::Medium, vec![]);

    let gate_missing_id = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Return(Some(
                json!({ "outcome": { "outcome": "selected", "optionId": "allow_once" } }),
            )),
        }),
        AcpPermissionPolicy::default(),
    );
    assert!(matches!(
        gate_missing_id.request_approval(req.clone()).await.unwrap(),
        ApprovalDecision::Denied { .. }
    ));

    let gate_wrong_id = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Return(Some(json!({
                "approvalId": "acp-appr-WRONG",
                "outcome": { "outcome": "selected", "optionId": "allow_once" }
            }))),
        }),
        AcpPermissionPolicy::default(),
    );
    assert!(matches!(
        gate_wrong_id.request_approval(req.clone()).await.unwrap(),
        ApprovalDecision::Denied { .. }
    ));

    let gate_conflicting_ids = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Return(Some(json!({
                "approvalId": "acp-appr-1",
                "approval_id": "acp-appr-OTHER",
                "outcome": { "outcome": "selected", "optionId": "allow_once" }
            }))),
        }),
        AcpPermissionPolicy::default(),
    );
    assert!(matches!(
        gate_conflicting_ids
            .request_approval(req.clone())
            .await
            .unwrap(),
        ApprovalDecision::Denied { .. }
    ));
}

// ============================================================================
// Event mapping, session aliases, slow loads and backend panics
// ============================================================================

struct FailingReasoningBackend;

#[async_trait]
impl AcpSessionBackend for FailingReasoningBackend {
    async fn new_session(&self, _params: NewSessionParams) -> Result<NewSessionResult, AcpError> {
        Ok(NewSessionResult {
            session_id: "sess-1".to_owned(),
            branch_id: 1,
            lease_epoch: 1,
        })
    }

    async fn load_session(&self, params: LoadSessionParams) -> Result<LoadSessionResult, AcpError> {
        Ok(LoadSessionResult {
            session_id: params.session_id,
            branch_id: 1,
            lease_epoch: 1,
            loaded: true,
        })
    }

    async fn fork_session(&self, params: ForkSessionParams) -> Result<ForkSessionResult, AcpError> {
        Ok(ForkSessionResult {
            session_id: "sess-2".to_owned(),
            parent_session_id: params.session_id,
            branch_id: 2,
            lease_epoch: 1,
        })
    }

    async fn prompt(
        &self,
        _params: PromptParams,
        event_tx: tokio::sync::mpsc::Sender<oms_contracts::EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        let _ = event_tx
            .send(oms_contracts::EngineEvent::TurnStarted {
                session_id: SessionId::new(1),
                run_id: oms_contracts::RunId::new(1),
                turn_id: oms_contracts::TurnId::new(1),
            })
            .await;
        let _ = event_tx
            .send(oms_contracts::EngineEvent::AssistantReasoningDelta {
                session_id: SessionId::new(1),
                run_id: oms_contracts::RunId::new(1),
                turn_id: oms_contracts::TurnId::new(1),
                delta: "step 1: check config".to_owned(),
            })
            .await;
        let _ = event_tx
            .send(oms_contracts::EngineEvent::TurnFailed {
                session_id: SessionId::new(1),
                run_id: oms_contracts::RunId::new(1),
                turn_id: oms_contracts::TurnId::new(1),
                code: "PROVIDER_UNAVAILABLE".to_owned(),
                message: "upstream reset".to_owned(),
            })
            .await;
        Err(AcpError::Io("upstream reset".to_owned()))
    }

    async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
        Ok(SteeringResult {
            accepted: true,
            session_id: params.session_id,
            run_id: 1,
        })
    }

    async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError> {
        Ok(CancelResult {
            cancelled: true,
            session_id: params.session_id,
        })
    }
}

#[tokio::test]
async fn map_engine_event_reasoning_delta_and_turn_failed() {
    let reasoning_ev = oms_contracts::EngineEvent::AssistantReasoningDelta {
        session_id: SessionId::new(1),
        run_id: oms_contracts::RunId::new(3),
        turn_id: oms_contracts::TurnId::new(9),
        delta: "evaluating borrow checker constraints".to_owned(),
    };
    let mapped_reasoning = map_engine_event_to_acp("sess-1", &reasoning_ev);
    assert_eq!(mapped_reasoning.session_id, "sess-1");
    assert_eq!(
        mapped_reasoning.update,
        SessionUpdate::AgentThoughtChunk {
            content: AcpTextChunk {
                kind: "text".to_owned(),
                text: "evaluating borrow checker constraints".to_owned(),
            },
        }
    );
    let reasoning_wire = serde_json::to_value(&mapped_reasoning).unwrap();
    assert_eq!(
        reasoning_wire["update"]["sessionUpdate"],
        json!("agent_thought_chunk")
    );
    assert_eq!(
        reasoning_wire["update"]["content"]["text"],
        json!("evaluating borrow checker constraints")
    );

    let failed_ev = oms_contracts::EngineEvent::TurnFailed {
        session_id: SessionId::new(1),
        run_id: oms_contracts::RunId::new(3),
        turn_id: oms_contracts::TurnId::new(9),
        code: "TURN_ERROR".to_owned(),
        message: "provider timeout".to_owned(),
    };
    let mapped_failed = map_engine_event_to_acp("sess-1", &failed_ev);
    assert_eq!(mapped_failed.session_id, "sess-1");
    assert_eq!(
        mapped_failed.update,
        SessionUpdate::TurnFailed {
            run_id: 3,
            turn_id: 9,
            code: "TURN_ERROR".to_owned(),
            message: "provider timeout".to_owned(),
        }
    );
    let failed_wire = serde_json::to_value(&mapped_failed).unwrap();
    assert_eq!(failed_wire["update"]["sessionUpdate"], json!("turn_failed"));
    assert_eq!(failed_wire["update"]["run_id"], json!(3));
    assert_eq!(failed_wire["update"]["turn_id"], json!(9));
    assert_eq!(failed_wire["update"]["code"], json!("TURN_ERROR"));
    assert_eq!(failed_wire["update"]["message"], json!("provider timeout"));

    // Verify end-to-end streaming of AssistantReasoningDelta + TurnFailed over AcpServer.
    let mut server = AcpServer::new(Arc::new(FailingReasoningBackend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);

    let server_task = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .expect("clean exit");
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": { "sessionId": "sess-1", "text": "trigger failure" }
        }),
    )
    .await;

    let mut updates = Vec::new();
    let final_resp = loop {
        let msg = read_rpc(&mut client_r).await;
        if msg.get("id").is_some() {
            break msg;
        }
        updates.push(msg["params"]["update"].clone());
    };
    let kinds: Vec<&str> = updates
        .iter()
        .map(|update| update["sessionUpdate"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        vec!["turn_started", "agent_thought_chunk", "turn_failed"]
    );
    assert_eq!(updates[1]["content"]["text"], json!("step 1: check config"));
    assert_eq!(updates[2]["code"], json!("PROVIDER_UNAVAILABLE"));
    assert!(final_resp["error"].is_object());

    drop(client_w);
    server_task.await.unwrap();
}

#[tokio::test]
async fn canonical_session_id_aliases_cannot_bypass_prompt_serialization() {
    assert_eq!(canonical_session_key("sess-1"), "sess-1");
    assert_eq!(canonical_session_key("1"), "sess-1");
    assert_eq!(canonical_session_key("session:1"), "sess-1");
    assert_eq!(canonical_session_key("session-1"), "sess-1");
    assert_eq!(canonical_session_key("  sess-1  "), "sess-1");
    assert_eq!(canonical_session_key("001"), "sess-1");
    assert_eq!(canonical_session_key("sess-2"), "sess-2");
    assert_eq!(canonical_session_key("session:live"), "session:live");
    // These are no numbers, so they must not name session 1.
    for other in ["+1", "sess-+1", "-1", "0", "sess-0", "sess-"] {
        assert_eq!(canonical_session_key(other), other);
    }

    let prompt_started = Arc::new(tokio::sync::Notify::new());
    let cancel_signal = Arc::new(tokio::sync::Notify::new());
    let backend = Arc::new(BlockingCancelBackend {
        prompt_started: Arc::clone(&prompt_started),
        cancel_signal: Arc::clone(&cancel_signal),
        steered: Arc::new(tokio::sync::Mutex::new(Vec::new())),
    });

    let mut server = AcpServer::new(Arc::clone(&backend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);

    let server_task = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .expect("ACP server clean exit");
    });

    // Initialize
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    assert_eq!(read_rpc(&mut client_r).await["id"], json!(1));

    // Start blocking prompt under `"sess-1"`
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": { "sessionId": "sess-1", "text": "in flight" }
        }),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), prompt_started.notified())
        .await
        .expect("prompt must start");

    // Attempt concurrent prompts using every alias form of session 1: ALL MUST BE REJECTED!
    for (req_id, alias) in [
        (3, "1"),
        (4, "session:1"),
        (5, "session-1"),
        (6, " sess-1 "),
    ] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": { "sessionId": alias, "text": "bypass attempt" }
            }),
        )
        .await;
    }

    let mut responses = std::collections::BTreeMap::new();
    tokio::time::timeout(Duration::from_secs(2), async {
        while responses.len() < 4 {
            let msg = read_rpc(&mut client_r).await;
            if let Some(id) = msg.get("id").and_then(Value::as_i64) {
                responses.insert(id, msg);
            }
        }
    })
    .await
    .expect("all alias prompts must receive immediate rejection");

    for req_id in [3, 4, 5, 6] {
        assert_eq!(
            responses[&req_id]["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_REQUEST),
            "alias request id={req_id} must be rejected as already in flight: {:?}",
            responses[&req_id]
        );
    }

    // Cancel `"sess-1"` so id=2 completes cleanly.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "session/cancel",
            "params": { "sessionId": "sess-1" }
        }),
    )
    .await;

    let mut done = std::collections::BTreeMap::new();
    tokio::time::timeout(Duration::from_secs(2), async {
        while done.len() < 2 {
            let msg = read_rpc(&mut client_r).await;
            if let Some(id) = msg.get("id").and_then(Value::as_i64) {
                done.insert(id, msg);
            }
        }
    })
    .await
    .expect("cancel and in-flight prompt must finish");
    assert_eq!(done[&2]["result"]["stopReason"], json!("cancelled"));
    assert_eq!(done[&7]["result"]["cancelled"], json!(true));

    drop(client_w);
    server_task.await.unwrap();
}

#[tokio::test]
async fn blocking_session_load_does_not_head_of_line_block_session_cancel() {
    // Backend where `prompt` holds `session_lock` until cancelled and `load_session`
    // also awaits `session_lock` (mirroring contention on a live session stack).
    struct ContendedLoadBackend {
        session_lock: Arc<tokio::sync::Mutex<()>>,
        prompt_started: Arc<tokio::sync::Notify>,
        load_started: Arc<tokio::sync::Notify>,
        cancel_signal: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl AcpSessionBackend for ContendedLoadBackend {
        async fn new_session(
            &self,
            _params: NewSessionParams,
        ) -> Result<NewSessionResult, AcpError> {
            Ok(NewSessionResult {
                session_id: "sess-1".to_owned(),
                branch_id: 1,
                lease_epoch: 1,
            })
        }

        async fn load_session(
            &self,
            params: LoadSessionParams,
        ) -> Result<LoadSessionResult, AcpError> {
            self.load_started.notify_one();
            let _guard = self.session_lock.lock().await;
            Ok(LoadSessionResult {
                session_id: params.session_id,
                branch_id: 1,
                lease_epoch: 2,
                loaded: true,
            })
        }

        async fn fork_session(
            &self,
            params: ForkSessionParams,
        ) -> Result<ForkSessionResult, AcpError> {
            Ok(ForkSessionResult {
                session_id: "sess-2".to_owned(),
                parent_session_id: params.session_id,
                branch_id: 2,
                lease_epoch: 1,
            })
        }

        async fn prompt(
            &self,
            _params: PromptParams,
            _event_tx: tokio::sync::mpsc::Sender<oms_contracts::EngineEvent>,
        ) -> Result<PromptResult, AcpError> {
            let _guard = self.session_lock.lock().await;
            self.prompt_started.notify_one();
            self.cancel_signal.notified().await;
            Ok(PromptResult {
                stop_reason: "cancelled".to_owned(),
                run_id: 1,
                turn_id: 1,
            })
        }

        async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
            Ok(SteeringResult {
                accepted: true,
                session_id: params.session_id,
                run_id: 1,
            })
        }

        async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError> {
            self.cancel_signal.notify_waiters();
            Ok(CancelResult {
                cancelled: true,
                session_id: params.session_id,
            })
        }
    }

    let prompt_started = Arc::new(tokio::sync::Notify::new());
    let load_started = Arc::new(tokio::sync::Notify::new());
    let backend = Arc::new(ContendedLoadBackend {
        session_lock: Arc::new(tokio::sync::Mutex::new(())),
        prompt_started: Arc::clone(&prompt_started),
        load_started: Arc::clone(&load_started),
        cancel_signal: Arc::new(tokio::sync::Notify::new()),
    });

    let mut server = AcpServer::new(backend);
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);

    let server_task = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .expect("ACP server clean exit");
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    assert_eq!(read_rpc(&mut client_r).await["id"], json!(1));

    // 1. Start blocking prompt holding `session_lock`
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": { "sessionId": "sess-1", "text": "hold lock" }
        }),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), prompt_started.notified())
        .await
        .expect("prompt must start");

    // 2. Fire `session/load` which blocks waiting on `session_lock`
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/load",
            "params": { "sessionId": "sess-1" }
        }),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), load_started.notified())
        .await
        .expect("session/load must begin executing concurrently");

    // 3. Fire `session/cancel` — MUST NOT be blocked behind `session/load`!
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/cancel",
            "params": { "sessionId": "sess-1", "reason": "unblock" }
        }),
    )
    .await;

    let mut responses = std::collections::BTreeMap::new();
    tokio::time::timeout(Duration::from_secs(2), async {
        while responses.len() < 3 {
            let msg = read_rpc(&mut client_r).await;
            if let Some(id) = msg.get("id").and_then(Value::as_i64) {
                responses.insert(id, msg);
            }
        }
    })
    .await
    .expect("session/cancel must unblock both prompt and contended session/load without deadlock");

    assert_eq!(responses[&4]["result"]["cancelled"], json!(true));
    assert_eq!(responses[&2]["result"]["stopReason"], json!("cancelled"));
    assert_eq!(responses[&3]["result"]["loaded"], json!(true));

    drop(client_w);
    server_task.await.unwrap();
}

#[tokio::test]
async fn backend_panic_answers_the_request_with_an_internal_error() {
    struct PanickingBackend;

    #[async_trait]
    impl AcpSessionBackend for PanickingBackend {
        async fn new_session(
            &self,
            _params: NewSessionParams,
        ) -> Result<NewSessionResult, AcpError> {
            panic!("new_session secret-detail");
        }

        async fn load_session(
            &self,
            _params: LoadSessionParams,
        ) -> Result<LoadSessionResult, AcpError> {
            panic!("load_session secret-detail");
        }

        async fn fork_session(
            &self,
            _params: ForkSessionParams,
        ) -> Result<ForkSessionResult, AcpError> {
            panic!("fork_session secret-detail");
        }

        async fn prompt(
            &self,
            _params: PromptParams,
            _event_tx: tokio::sync::mpsc::Sender<oms_contracts::EngineEvent>,
        ) -> Result<PromptResult, AcpError> {
            panic!("prompt secret-detail");
        }

        async fn steer(&self, _params: SteeringParams) -> Result<SteeringResult, AcpError> {
            panic!("steer secret-detail");
        }

        async fn cancel(&self, _params: CancelParams) -> Result<CancelResult, AcpError> {
            panic!("cancel secret-detail");
        }
    }

    let mut server = AcpServer::new(Arc::new(PanickingBackend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);

    let server_task = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .expect("ACP server clean exit");
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    assert_eq!(read_rpc(&mut client_r).await["id"], json!(1));

    let requests = [
        ("session/new", json!({})),
        ("session/load", json!({ "sessionId": "sess-1" })),
        ("session/fork", json!({ "sessionId": "sess-1" })),
        (
            "session/prompt",
            json!({ "sessionId": "sess-1", "text": "hello" }),
        ),
        (
            "_session/steering",
            json!({ "sessionId": "sess-1", "text": "hello" }),
        ),
        ("session/cancel", json!({ "sessionId": "sess-1" })),
    ];
    for (id, (method, params)) in (2..).zip(requests) {
        send_rpc(
            &mut client_w,
            json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }),
        )
        .await;
        let response = tokio::time::timeout(Duration::from_secs(5), read_rpc(&mut client_r))
            .await
            .unwrap_or_else(|_| panic!("no response to `{method}` after a backend panic"));
        assert_eq!(response["id"], json!(id), "{method}: {response}");
        assert_eq!(
            response["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INTERNAL),
            "{method}: {response}"
        );
        assert!(
            !response.to_string().contains("secret-detail"),
            "{method}: {response}"
        );
    }

    drop(client_w);
    server_task.await.unwrap();
}

#[tokio::test]
async fn permission_request_carries_the_whole_multi_line_summary() {
    struct RecordingResponder {
        seen: tokio::sync::Mutex<Option<AcpPermissionRequest>>,
    }

    #[async_trait]
    impl AcpPermissionResponder for RecordingResponder {
        async fn request_permission(
            &self,
            req: AcpPermissionRequest,
        ) -> Result<Option<Value>, AcpBridgeError> {
            *self.seen.lock().await = Some(req);
            Ok(None)
        }
    }

    let summary = format!(
        "Approve tool `shell` (call 1)\ncommand: set -e\nrm -rf build\n{}\ncwd: /工作",
        "x".repeat(4096)
    );
    let mut request = make_approval_req(ApprovalSeverity::Medium, vec![]);
    request.summary.clone_from(&summary);

    let responder = Arc::new(RecordingResponder {
        seen: tokio::sync::Mutex::new(None),
    });
    let shared: Arc<dyn AcpPermissionResponder> = responder.clone();
    let gate = AcpPermissionGate::new(shared, AcpPermissionPolicy::default());
    let decision = gate.request_approval(request).await.unwrap();
    assert!(
        matches!(decision, ApprovalDecision::Denied { .. }),
        "{decision:?}"
    );

    let sent = responder.seen.lock().await.take().expect("request sent");
    let wire = serde_json::to_string(&sent).unwrap();
    assert!(!wire.contains('\n'), "frames are newline-delimited");
    let received: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(received["summary"], json!(summary));
}

/// Starts a server for `backend` and completes `initialize` with the ID `init`.
async fn connect<B: AcpSessionBackend + 'static>(
    backend: B,
) -> (
    tokio::io::DuplexStream,
    BufReader<tokio::io::DuplexStream>,
    tokio::task::JoinHandle<Result<(), AcpError>>,
) {
    let mut server = AcpServer::new(Arc::new(backend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving =
        tokio::spawn(async move { server.serve(BufReader::new(server_r), server_w).await });
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": "init", "method": "initialize", "params": {} }),
    )
    .await;
    assert_eq!(read_rpc(&mut client_r).await["id"], json!("init"));
    (client_w, client_r, serving)
}

#[tokio::test]
async fn a_message_that_is_no_request_never_answers_an_open_request() {
    let (mut client_w, mut client_r, serving) = connect(InMemoryAcpBackend::new()).await;
    let request = json!({ "jsonrpc": "2.0", "id": 0, "method": "session/cancel" });
    for (message, id, code) in [
        (
            "{\"jsonrpc\":\"2.0\",\"id\":0,".to_owned(),
            json!(null),
            -32700,
        ),
        (json!([request, request]).to_string(), json!(null), -32600),
        (json!([]).to_string(), json!(null), -32600),
        (
            json!({ "jsonrpc": "2.0", "id": 1.5, "method": "x" }).to_string(),
            json!(null),
            -32600,
        ),
        (
            json!({ "jsonrpc": "2.0", "id": 7 }).to_string(),
            json!(7),
            -32600,
        ),
        (
            json!({ "jsonrpc": "2.0", "id": null, "method": "x" }).to_string(),
            json!(null),
            -32601,
        ),
        (
            json!({ "jsonrpc": "2.0", "id": "a", "method": "x" }).to_string(),
            json!("a"),
            -32601,
        ),
    ] {
        client_w
            .write_all(format!("{message}\n").as_bytes())
            .await
            .unwrap();
        let answer = tokio::time::timeout(Duration::from_secs(5), read_rpc(&mut client_r))
            .await
            .unwrap_or_else(|_| panic!("no answer to {message}"));
        assert_eq!(answer["id"], id, "{message}: {answer}");
        assert!(answer.get("id").is_some(), "{message}: {answer}");
        assert_eq!(answer["error"]["code"], json!(code), "{message}: {answer}");
    }

    // Neither a response nor a notification gets an answer.
    for message in [
        json!({ "jsonrpc": "2.0", "id": 0, "result": {} }),
        json!({ "jsonrpc": "2.0", "id": 0, "error": { "code": 1, "message": "no" } }),
        json!({ "jsonrpc": "2.0", "method": "x" }),
    ] {
        send_rpc(&mut client_w, message).await;
    }
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": "last", "method": "x" }),
    )
    .await;
    assert_eq!(read_rpc(&mut client_r).await["id"], json!("last"));

    drop(client_w);
    serving.await.unwrap().unwrap();
}

#[tokio::test]
async fn an_oversized_or_binary_message_is_refused_and_the_connection_goes_on() {
    let (mut client_w, mut client_r, serving) = connect(InMemoryAcpBackend::new()).await;
    let mut oversized = vec![b' '; oms_frontend_acp::MAX_ACP_LINE_BYTES];
    oversized.push(b'\n');
    for (message, code) in [
        (oversized, -32600),
        (b"{\"id\":1,\"\xff\"}\n".to_vec(), -32700),
    ] {
        client_w.write_all(&message).await.unwrap();
        let answer = read_rpc(&mut client_r).await;
        assert_eq!(answer["id"], json!(null), "{answer}");
        assert_eq!(answer["error"]["code"], json!(code), "{answer}");
    }
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 5, "method": "session/new", "params": {} }),
    )
    .await;
    let answer = read_rpc(&mut client_r).await;
    assert_eq!(answer["id"], json!(5));
    assert!(answer["result"]["sessionId"].is_string(), "{answer}");

    drop(client_w);
    serving.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_next_prompt_may_follow_the_answer_at_once() {
    let (mut client_w, mut client_r, serving) = connect(InMemoryAcpBackend::new()).await;
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": "new", "method": "session/new", "params": {} }),
    )
    .await;
    let created = read_rpc(&mut client_r).await;
    let session_id = &created["result"]["sessionId"];
    // The answer and the end of the turn are close together, so one attempt proves little.
    for id in 0..500 {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "session/prompt",
                "params": { "sessionId": session_id, "text": "next" }
            }),
        )
        .await;
        let answer = loop {
            let message = read_rpc(&mut client_r).await;
            if message.get("id").is_some() {
                break message;
            }
        };
        assert_eq!(answer["id"], json!(id));
        assert!(answer["result"].is_object(), "{answer}");
    }
    drop(client_w);
    serving.await.unwrap().unwrap();
}

/// A backend whose turn can be cancelled only once it has started, which `may_start` allows.
#[derive(Default)]
struct LateStartBackend {
    may_start: Arc<tokio::sync::Notify>,
    turn: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

#[async_trait]
impl AcpSessionBackend for LateStartBackend {
    async fn new_session(&self, _params: NewSessionParams) -> Result<NewSessionResult, AcpError> {
        Err(AcpError::SessionNotFound("new".to_owned()))
    }

    async fn load_session(&self, params: LoadSessionParams) -> Result<LoadSessionResult, AcpError> {
        Err(AcpError::SessionNotFound(params.session_id))
    }

    async fn fork_session(&self, params: ForkSessionParams) -> Result<ForkSessionResult, AcpError> {
        Err(AcpError::SessionNotFound(params.session_id))
    }

    async fn prompt(
        &self,
        _params: PromptParams,
        event_tx: tokio::sync::mpsc::Sender<oms_contracts::EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        self.may_start.notified().await;
        let (cancel, cancelled) = tokio::sync::oneshot::channel();
        *self.turn.lock().unwrap() = Some(cancel);
        let started = oms_contracts::EngineEvent::TurnStarted {
            session_id: SessionId::new(1),
            run_id: oms_contracts::RunId::new(1),
            turn_id: oms_contracts::TurnId::new(1),
        };
        event_tx.send(started).await.unwrap();
        tokio::select! {
            result = cancelled => result.unwrap(),
            () = event_tx.closed() => {}
        }
        Ok(PromptResult {
            stop_reason: "cancelled".to_owned(),
            run_id: 1,
            turn_id: 1,
        })
    }

    async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
        Err(AcpError::SessionNotFound(params.session_id))
    }

    async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError> {
        let turn = self.turn.lock().unwrap().take();
        Ok(CancelResult {
            cancelled: turn.is_some_and(|turn| turn.send(()).is_ok()),
            session_id: params.session_id,
        })
    }
}

#[tokio::test]
async fn a_cancel_request_that_overtakes_the_start_of_the_turn_is_not_lost() {
    let backend = LateStartBackend::default();
    let may_start = Arc::clone(&backend.may_start);
    let (mut client_w, mut client_r, serving) = connect(backend).await;
    let params = json!({ "sessionId": "sess-1", "text": "a mistake" });
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "session/prompt", "params": params }),
    )
    .await;
    // The session has another name here, but it is the same one.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/cancel", "params": { "sessionId": "1" } }),
    )
    .await;
    let answer = read_rpc(&mut client_r).await;
    assert_eq!(answer["id"], json!(2));
    assert_eq!(answer["result"]["cancelled"], json!(true), "{answer}");

    may_start.notify_one();
    let answer = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let message = read_rpc(&mut client_r).await;
            if message.get("id").is_some() {
                break message;
            }
        }
    })
    .await
    .expect("the turn must end");
    assert_eq!(answer["id"], json!(1));
    assert_eq!(answer["result"]["stopReason"], json!("cancelled"));

    // Now no turn is running, and there is nothing to keep.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "session/cancel", "params": { "sessionId": "1" } }),
    )
    .await;
    let answer = read_rpc(&mut client_r).await;
    assert_eq!(answer["result"]["cancelled"], json!(false), "{answer}");
    drop(client_w);
    serving.await.unwrap().unwrap();
}

/// Input that is one text and then fails.
struct BrokenInput(&'static [u8]);

impl tokio::io::AsyncRead for BrokenInput {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        _context: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        if self.0.is_empty() {
            return std::task::Poll::Ready(Err(std::io::Error::other("input is gone")));
        }
        buf.put_slice(std::mem::take(&mut self.0));
        std::task::Poll::Ready(Ok(()))
    }
}

const OPEN_AND_PROMPT: &str = concat!(
    r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#,
    "\n",
    r#"{"jsonrpc":"2.0","id":2,"method":"session/prompt","params":{"sessionId":"1","text":"x"}}"#,
    "\n",
);

/// A backend whose turn has no events and says how it ended.
struct SilentTurnBackend {
    started: Arc<tokio::sync::Notify>,
    client_gone: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl AcpSessionBackend for SilentTurnBackend {
    async fn new_session(&self, _params: NewSessionParams) -> Result<NewSessionResult, AcpError> {
        Err(AcpError::SessionNotFound("new".to_owned()))
    }

    async fn load_session(&self, params: LoadSessionParams) -> Result<LoadSessionResult, AcpError> {
        Err(AcpError::SessionNotFound(params.session_id))
    }

    async fn fork_session(&self, params: ForkSessionParams) -> Result<ForkSessionResult, AcpError> {
        Err(AcpError::SessionNotFound(params.session_id))
    }

    async fn prompt(
        &self,
        params: PromptParams,
        event_tx: tokio::sync::mpsc::Sender<oms_contracts::EngineEvent>,
    ) -> Result<PromptResult, AcpError> {
        self.started.notify_one();
        event_tx.closed().await;
        self.client_gone.notify_one();
        Err(AcpError::SessionNotFound(params.session_id))
    }

    async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
        Err(AcpError::SessionNotFound(params.session_id))
    }

    async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError> {
        Err(AcpError::SessionNotFound(params.session_id))
    }
}

fn silent_turn() -> (
    SilentTurnBackend,
    Arc<tokio::sync::Notify>,
    Arc<tokio::sync::Notify>,
) {
    let started = Arc::new(tokio::sync::Notify::new());
    let client_gone = Arc::new(tokio::sync::Notify::new());
    let backend = SilentTurnBackend {
        started: Arc::clone(&started),
        client_gone: Arc::clone(&client_gone),
    };
    (backend, started, client_gone)
}

#[tokio::test]
async fn a_read_error_lets_the_running_turn_end_by_itself() {
    let (backend, _started, client_gone) = silent_turn();
    let mut server = AcpServer::new(Arc::new(backend));
    let input = BufReader::new(BrokenInput(OPEN_AND_PROMPT.as_bytes()));
    let error = server.serve(input, tokio::io::sink()).await.unwrap_err();
    assert_eq!(error, AcpError::Io("input is gone".to_owned()));
    tokio::time::timeout(Duration::from_secs(5), client_gone.notified())
        .await
        .expect("the turn must see that the client is gone");
}

#[tokio::test]
async fn a_client_that_no_longer_reads_ends_the_server_and_the_turn() {
    let (backend, started, client_gone) = silent_turn();
    let mut server = AcpServer::new(Arc::new(backend));
    let (mut client_w, server_r) = tokio::io::duplex(1024);
    let (server_w, mut client_r) = tokio::io::duplex(1024);
    let serving =
        tokio::spawn(async move { server.serve(BufReader::new(server_r), server_w).await });
    client_w
        .write_all(OPEN_AND_PROMPT.as_bytes())
        .await
        .unwrap();
    started.notified().await;
    let mut answer = [0; 1];
    tokio::io::AsyncReadExt::read_exact(&mut client_r, &mut answer)
        .await
        .unwrap();
    drop(client_r);

    // The answer to this cannot be written. The client keeps its end of the input open.
    client_w.write_all(b"[]\n").await.unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(5), serving)
        .await
        .expect("the server must end")
        .unwrap();
    let broken_pipe = std::io::Error::from(std::io::ErrorKind::BrokenPipe).to_string();
    assert_eq!(outcome, Err(AcpError::Io(broken_pipe)));
    tokio::time::timeout(Duration::from_secs(5), client_gone.notified())
        .await
        .expect("the turn must see that the client is gone");
}

#[tokio::test]
async fn session_new_accepts_omitted_or_null_params() {
    struct RecordingNewSessionBackend {
        seen_params: Arc<tokio::sync::Mutex<Vec<NewSessionParams>>>,
        inner: InMemoryAcpBackend,
    }

    #[async_trait]
    impl AcpSessionBackend for RecordingNewSessionBackend {
        async fn new_session(
            &self,
            params: NewSessionParams,
        ) -> Result<NewSessionResult, AcpError> {
            self.seen_params.lock().await.push(params.clone());
            self.inner.new_session(params).await
        }

        async fn load_session(
            &self,
            params: LoadSessionParams,
        ) -> Result<LoadSessionResult, AcpError> {
            self.inner.load_session(params).await
        }

        async fn fork_session(
            &self,
            params: ForkSessionParams,
        ) -> Result<ForkSessionResult, AcpError> {
            self.inner.fork_session(params).await
        }

        async fn prompt(
            &self,
            params: PromptParams,
            event_tx: tokio::sync::mpsc::Sender<oms_contracts::EngineEvent>,
        ) -> Result<PromptResult, AcpError> {
            self.inner.prompt(params, event_tx).await
        }

        async fn steer(&self, params: SteeringParams) -> Result<SteeringResult, AcpError> {
            self.inner.steer(params).await
        }

        async fn cancel(&self, params: CancelParams) -> Result<CancelResult, AcpError> {
            self.inner.cancel(params).await
        }
    }

    let seen_params = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let backend = RecordingNewSessionBackend {
        seen_params: Arc::clone(&seen_params),
        inner: InMemoryAcpBackend::new(),
    };
    let mut server = AcpServer::new(Arc::new(backend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving =
        tokio::spawn(async move { server.serve(BufReader::new(server_r), server_w).await });

    // Pre-initialize `session/new` without params must still be rejected as not initialized.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 0, "method": "session/new" }),
    )
    .await;
    let pre_init = read_rpc(&mut client_r).await;
    assert_eq!(
        pre_init["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INVALID_REQUEST),
        "{pre_init}"
    );

    // Initialize with null params succeeds.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": null }),
    )
    .await;
    let init_resp = read_rpc(&mut client_r).await;
    assert_eq!(init_resp["id"], json!(1));
    assert!(init_resp["result"].is_object(), "{init_resp}");

    // 1. Omitted params (valid JSON-RPC 2.0 §4.1) creates a session with default params.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new" }),
    )
    .await;
    let omitted_resp = read_rpc(&mut client_r).await;
    assert_eq!(omitted_resp["id"], json!(2));
    assert_eq!(
        omitted_resp["result"]["sessionId"],
        json!("session:1"),
        "{omitted_resp}"
    );

    // 2. Explicit null params also creates a session with default params.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "session/new", "params": null }),
    )
    .await;
    let null_resp = read_rpc(&mut client_r).await;
    assert_eq!(null_resp["id"], json!(3));
    assert_eq!(
        null_resp["result"]["sessionId"],
        json!("session:2"),
        "{null_resp}"
    );

    // 3. Non-null invalid params must still be rejected with ERR_INVALID_PARAMS.
    for (req_id, bad_params) in [
        (4, json!("invalid")),
        (5, json!(42)),
        (6, json!({ "cwd": 42 })),
    ] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/new",
                "params": bad_params
            }),
        )
        .await;
        let err_resp = read_rpc(&mut client_r).await;
        assert_eq!(err_resp["id"], json!(req_id));
        assert_eq!(
            err_resp["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS),
            "{err_resp}"
        );
    }

    assert_eq!(
        *seen_params.lock().await,
        vec![NewSessionParams::default(), NewSessionParams::default()]
    );

    drop(client_w);
    serving.await.unwrap().unwrap();
}
