use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ApprovalSeverity, ArtifactDigest, AuthorizationBinding,
    BranchId, CapabilityEpoch, CapabilitySpec, ContentDigest, ContractSlot, LeaseEpoch,
    LogicalCallId, ModuleManifest, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
    SecretHandleId, SessionId, SpeculationClass,
};
use oms_frontend_acp::{
    AcpBridgeError, AcpClientBridge, AcpClientCapabilities, AcpClientTransport, AcpFsCapabilities,
    AcpPermissionGate, AcpPermissionPolicy, AcpPermissionRequest, AcpPermissionResponder,
    AcpServer, AcpTerminalOutput, InMemoryAcpBackend,
};
use oms_kernel::{CapFlags, CapabilitySet, ResourceScope};
use oms_sdk::TrustedApprovalChannel;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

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

    async fn send_rpc<W: AsyncWriteExt + Unpin>(w: &mut W, msg: Value) {
        let mut line = serde_json::to_string(&msg).unwrap();
        line.push('\n');
        w.write_all(line.as_bytes()).await.unwrap();
        w.flush().await.unwrap();
    }

    async fn read_rpc<R: AsyncBufReadExt + Unpin>(r: &mut R) -> Value {
        let mut line = String::new();
        let n = r.read_line(&mut line).await.unwrap();
        assert!(n > 0, "unexpected EOF reading JSON-RPC frame");
        serde_json::from_str(line.trim()).expect("strict JSON-RPC frame on wire")
    }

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
        .map(|u| u["sessionUpdate"].as_str().unwrap())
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
            MockResponderMode::Return(v) => Ok(v.clone()),
            MockResponderMode::Delay(d) => {
                tokio::time::sleep(*d).await;
                Ok(Some(json!({ "outcome": { "outcome": "selected", "optionId": "allow_once" } })))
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
    let dec = gate_missing.request_approval(normal_req.clone()).await.unwrap();
    assert!(matches!(dec, ApprovalDecision::Denied { .. }), "{dec:?}");

    // 2. Malformed JSON response -> Denied
    let gate_malformed = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Return(Some(json!({ "outcome": "not_an_object" }))),
        }),
        AcpPermissionPolicy::default(),
    );
    let dec = gate_malformed.request_approval(normal_req.clone()).await.unwrap();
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
    let dec = gate_unknown_opt.request_approval(normal_req.clone()).await.unwrap();
    assert!(matches!(dec, ApprovalDecision::Denied { .. }), "{dec:?}");

    // 4. Timeout -> Denied
    let gate_timeout = AcpPermissionGate::new(
        Arc::new(MockResponder {
            mode: MockResponderMode::Delay(Duration::from_millis(200)),
        }),
        AcpPermissionPolicy {
            timeout: Duration::from_millis(25),
            ..AcpPermissionPolicy::default()
        },
    );
    let dec = gate_timeout.request_approval(normal_req.clone()).await.unwrap();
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
        mode: MockResponderMode::Return(Some(
            json!({ "outcome": { "outcome": "selected", "optionId": "allow_once" } }),
        )),
    });
    let gate_allow = AcpPermissionGate::new(allow_responder, AcpPermissionPolicy::default());

    let critical_req = make_approval_req(ApprovalSeverity::Critical, vec![]);
    let dec_crit = gate_allow.request_approval(critical_req).await.unwrap();
    assert!(
        matches!(dec_crit, ApprovalDecision::Denied { hard_denial: true, .. }),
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
        matches!(dec_sec, ApprovalDecision::Denied { hard_denial: true, .. }),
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
        matches!(dec_spawn, ApprovalDecision::Denied { hard_denial: true, .. }),
        "{dec_spawn:?}"
    );

    // 7. Valid medium-risk allow_once succeeds bound to exact AuthorizationBinding
    let dec_ok = gate_allow.request_approval(normal_req.clone()).await.unwrap();
    match dec_ok {
        ApprovalDecision::ApprovedOnce { binding, .. } => assert_eq!(binding, normal_req.binding),
        other => panic!("expected ApprovedOnce, got {other:?}"),
    }
}

// ============================================================================
// Attenuated AcpClientBridge Tests (§7.7, oms_kernel::delegate_capabilities)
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
    assert_eq!(err, AcpBridgeError::DisallowedBridgeCapability("secret_use"));

    // 5. Valid attenuated bridge G_bridge ⊆ G_session succeeds and enforces scope & path traversal!
    let bridge = AcpClientBridge::attenuate(
        "session:1",
        &session_authority,
        &valid_subset,
        &ide_caps,
        Arc::clone(&transport),
    )
    .expect("valid attenuated subset succeeds");
    assert!(bridge.effective_capabilities().subset_of(&session_authority));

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
