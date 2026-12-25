//! End-to-end JSON-RPC 2.0 stdio parity tests for `authenticate`, `session/list|resume|close`,
//! `session/set_mode|set_config_option`, `available_commands_update`, ACP slash commands,
//! live `AcpPermissionGate` + `AcpClientBridge` + structured form elicitation over duplex stdio,
//! `PromptCapabilities.image` decoding & bounds, `mcpServers` attenuation, persisted workspace
//! handle remaps, and per-prompt token/cost usage telemetry.

#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ApprovalSeverity, ArtifactDigest, AuthorizationBinding,
    BlobRef, BranchId, CapabilityEpoch, CapabilitySpec, ContentBlock, ContentDigest,
    ExecutionContextScope, HostUiRequest, HostUiResponse, LeaseEpoch, LogicalCallId, PolicyEpoch,
    ResourceHandleId, SecretHandleId, SessionId, SpeculationClass, TokenUsage,
};
use oms_frontend_acp::{
    ACP_SESSION_HANDLES_FILENAME, ACP_TERMINAL_AUTH_FLAG, AcpAvailableCommand, AcpBridgeError,
    AcpCostTelemetry, AcpElicitationOutcome, AcpElicitationProperty, AcpElicitationRequest,
    AcpElicitationSchema, AcpError, AcpFormElicitor, AcpImageLimits, AcpMcpAttenuationPolicy,
    AcpMcpFsDelegation, AcpMcpTransportPolicy, AcpPermissionPolicy, AcpPromptUsage, AcpServer,
    AcpSessionBackend, AcpSessionHandleStore, CancelParams, CancelResult,
    ConfinedWorkspaceImageResolver, ForkSessionParams, ForkSessionResult, InMemoryAcpBackend,
    LiveAcpBackend, LoadSessionParams, LoadSessionResult, NewSessionParams, NewSessionResult,
    PromptParams, PromptResult, SteeringParams, SteeringResult, prepare_terminal_auth_args,
    validate_env_var_name,
};
use oms_kernel::{CapFlags, CapabilitySet, ResourceScope};
use oms_sdk::TrustedApprovalChannel;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(label: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "oms-acp-{label}-{}-{seq}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

async fn send_rpc<W: AsyncWriteExt + Unpin>(writer: &mut W, msg: Value) {
    let mut line = serde_json::to_string(&msg).unwrap();
    line.push('\n');
    writer.write_all(line.as_bytes()).await.unwrap();
    writer.flush().await.unwrap();
}

async fn read_rpc<R: AsyncBufReadExt + Unpin>(reader: &mut R) -> Value {
    let mut line = String::new();
    let read_bytes = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut line))
        .await
        .expect("timed out reading JSON-RPC frame")
        .unwrap();
    assert!(read_bytes > 0, "unexpected EOF reading JSON-RPC frame");
    serde_json::from_str(line.trim()).expect("strict JSON-RPC frame on wire")
}

async fn read_until_response<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    expected_id: Value,
) -> (Vec<Value>, Value) {
    let mut notifications = Vec::new();
    loop {
        let frame = read_rpc(reader).await;
        if frame.get("id") == Some(&expected_id) && frame.get("method").is_none() {
            return (notifications, frame);
        }
        notifications.push(frame);
    }
}

fn make_approval_req(
    approval_id: &str,
    session_id: u64,
    branch_id: u64,
    policy_epoch: u64,
    severity: ApprovalSeverity,
    caps: Vec<CapabilitySpec>,
) -> ApprovalRequest {
    ApprovalRequest {
        approval_id: approval_id.to_owned(),
        severity,
        summary: format!("Authorize {approval_id}"),
        requested_capabilities: caps,
        binding: AuthorizationBinding {
            module_digest: ArtifactDigest::sha256_of(b"acp-tool-mod"),
            tool_id: "ide_read".to_owned(),
            finalized_op_digest: ContentDigest::sha256_of(approval_id.as_bytes()),
            resolved_resource_ids: vec![ResourceHandleId::new("workspace-1").unwrap()],
            logical_call_id: LogicalCallId::new(1),
            session_id: SessionId::new(session_id),
            branch_id: BranchId::new(branch_id),
            lease_epoch: LeaseEpoch::new(1),
            policy_epoch: PolicyEpoch::new(policy_epoch),
            capability_epoch: CapabilityEpoch::new(1),
        },
        speculation_class: SpeculationClass::None,
    }
}

#[tokio::test]
async fn authenticate_advertises_terminal_oauth_env_methods_without_secrets_and_rejects_unadvertised()
 {
    // Verify env var identifier validator fails closed on `KEY=secret` injections.
    assert!(validate_env_var_name("ANTHROPIC_API_KEY").is_ok());
    assert!(validate_env_var_name("OMS_API_KEY=sk-leaked").is_err());
    assert!(validate_env_var_name("123_INVALID").is_err());
    assert!(validate_env_var_name("").is_err());

    // Verify terminal auth CLI argument preparation strips `--acp-terminal-auth` and `--mode`.
    let prepared = prepare_terminal_auth_args(&[
        "--mode".to_owned(),
        "acp".to_owned(),
        ACP_TERMINAL_AUTH_FLAG.to_owned(),
        "--workspace".to_owned(),
        "/repo".to_owned(),
        "--mode=json".to_owned(),
    ]);
    assert!(prepared.terminal_auth);
    assert_eq!(prepared.args, vec!["--workspace", "/repo"]);

    // 1. Client WITHOUT `auth.terminal` -> `terminal` is NOT advertised and rejected on authenticate.
    let backend = Arc::new(InMemoryAcpBackend::new());
    let mut server = AcpServer::new(Arc::clone(&backend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": 1, "clientCapabilities": {} }
        }),
    )
    .await;
    let init = read_rpc(&mut client_r).await;
    let methods = init["result"]["authMethods"].as_array().unwrap();
    let method_ids: Vec<&str> = methods
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect();
    assert_eq!(method_ids, vec!["agent", "oauth", "env"]);
    assert_eq!(methods[2]["type"], json!("env_var"));
    assert_eq!(methods[2]["variable"], json!("OMS_API_KEY"));
    assert!(!init.to_string().contains("sk-"), "no raw secret values");

    // Authenticating via advertised `oauth` and `env` succeeds.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "authenticate",
            "params": { "methodId": "oauth" }
        }),
    )
    .await;
    let auth_oauth = read_rpc(&mut client_r).await;
    assert_eq!(auth_oauth["result"]["authenticated"], json!(true));
    assert_eq!(auth_oauth["result"]["methodId"], json!("oauth"));
    assert_eq!(auth_oauth["result"]["methodType"], json!("oauth"));
    assert_eq!(
        backend.authenticated_method().await.as_deref(),
        Some("oauth")
    );

    // Unadvertised `terminal` and unknown methods fail closed with ERR_INVALID_PARAMS.
    for (req_id, method_id) in [(3, "terminal"), (4, "forged-auth")] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "authenticate",
                "params": { "methodId": method_id }
            }),
        )
        .await;
        let err = read_rpc(&mut client_r).await;
        assert_eq!(
            err["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS),
            "{method_id}: {err}"
        );
    }

    drop(client_w);
    serving.await.unwrap();

    // 2. Client WITH `auth.terminal: true` -> advertises `terminal` and accepts `authenticate`.
    let term_backend = Arc::new(InMemoryAcpBackend::new());
    let mut term_server = AcpServer::new(Arc::clone(&term_backend));
    let (mut term_tx, term_server_in) = tokio::io::duplex(64 * 1024);
    let (term_server_out, term_rx_raw) = tokio::io::duplex(64 * 1024);
    let mut term_rx = BufReader::new(term_rx_raw);
    let term_serving = tokio::spawn(async move {
        term_server
            .serve(BufReader::new(term_server_in), term_server_out)
            .await
            .unwrap();
    });

    send_rpc(
        &mut term_tx,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": { "auth": { "terminal": true } }
            }
        }),
    )
    .await;
    let term_init = read_rpc(&mut term_rx).await;
    let terminal_entry = term_init["result"]["authMethods"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == json!("terminal"))
        .expect("terminal auth advertised");
    assert_eq!(terminal_entry["type"], json!("terminal"));
    assert_eq!(terminal_entry["args"], json!([ACP_TERMINAL_AUTH_FLAG]));

    send_rpc(
        &mut term_tx,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "authenticate",
            "params": { "methodId": "terminal" }
        }),
    )
    .await;
    let auth_term = read_rpc(&mut term_rx).await;
    assert_eq!(auth_term["result"]["authenticated"], json!(true));
    assert_eq!(auth_term["result"]["methodType"], json!("terminal"));

    drop(term_tx);
    term_serving.await.unwrap();
}

#[tokio::test]
async fn session_list_filters_by_cwd_paginates_with_cursors_and_rejects_invalid_cursor() {
    let backend = Arc::new(InMemoryAcpBackend::new());
    let mut server = AcpServer::new(backend);
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    for (req_id, cwd) in [
        (2, "/work/alpha"),
        (3, "/work/beta"),
        (4, "/work/alpha"),
        (5, "/work/alpha"),
    ] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/new",
                "params": { "cwd": cwd }
            }),
        )
        .await;
        let _ = read_rpc(&mut client_r).await;
    }

    // List all sessions with omitted params.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 6, "method": "session/list" }),
    )
    .await;
    let list_all = read_rpc(&mut client_r).await;
    assert_eq!(list_all["result"]["sessions"].as_array().unwrap().len(), 4);
    assert!(list_all["result"].get("nextCursor").is_none());

    // Filter by cwd and paginate 2 at a time.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "session/list",
            "params": { "cwd": "/work/alpha", "limit": 2 }
        }),
    )
    .await;
    let page1 = read_rpc(&mut client_r).await;
    assert_eq!(page1["result"]["sessions"].as_array().unwrap().len(), 2);
    let cursor = page1["result"]["nextCursor"].as_str().unwrap().to_owned();
    assert_eq!(cursor, "2");

    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "session/list",
            "params": { "cwd": "/work/alpha", "limit": 2, "cursor": cursor }
        }),
    )
    .await;
    let page2 = read_rpc(&mut client_r).await;
    assert_eq!(page2["result"]["sessions"].as_array().unwrap().len(), 1);
    assert!(page2["result"].get("nextCursor").is_none());

    // Malformed cursor fails closed.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "session/list",
            "params": { "cursor": "-5" }
        }),
    )
    .await;
    let bad_cursor = read_rpc(&mut client_r).await;
    assert_eq!(
        bad_cursor["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS)
    );

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn session_resume_recovers_persisted_workspace_handle_remaps_across_server_restarts() {
    let dir = TempDirGuard::create("handle-remap");
    let store_path = dir.path.join(ACP_SESSION_HANDLES_FILENAME);

    // Server instance 1: create session and record workspace & target session handle remap.
    {
        let store = Arc::new(AcpSessionHandleStore::open(&store_path).unwrap());
        let backend = Arc::new(InMemoryAcpBackend::new().with_handle_store(Arc::clone(&store)));
        let mut server = AcpServer::new(Arc::clone(&backend));
        let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
        let (server_w, client_r) = tokio::io::duplex(64 * 1024);
        let mut client_r = BufReader::new(client_r);
        let serving = tokio::spawn(async move {
            server
                .serve(BufReader::new(server_r), server_w)
                .await
                .unwrap();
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
                "method": "session/new",
                "params": { "cwd": "/workspace/original" }
            }),
        )
        .await;
        let created = read_rpc(&mut client_r).await;
        let handle = created["result"]["sessionId"].as_str().unwrap().to_owned();
        assert_eq!(handle, "session:1");

        backend
            .record_handle_remap(
                &handle,
                "session:9",
                Some(ResourceHandleId::new("ws-remapped-9").unwrap()),
                Some("/workspace/relocated".to_owned()),
            )
            .unwrap();

        drop(client_w);
        serving.await.unwrap();
    }

    // Server instance 2 (fresh restart reading persisted `acp-session-handles.json`):
    let reloaded_store = Arc::new(AcpSessionHandleStore::open(&store_path).unwrap());
    let backend2 = Arc::new(InMemoryAcpBackend::new().with_handle_store(reloaded_store));
    let mut server2 = AcpServer::new(backend2);
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving2 = tokio::spawn(async move {
        server2
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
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
            "method": "session/resume",
            "params": { "sessionId": "session:1" }
        }),
    )
    .await;
    let resumed = read_rpc(&mut client_r).await;
    assert_eq!(resumed["result"]["sessionId"], json!("session:1"));
    assert_eq!(resumed["result"]["resolvedSessionId"], json!("session:9"));
    assert_eq!(resumed["result"]["workspaceHandle"], json!("ws-remapped-9"));
    assert_eq!(resumed["result"]["resumed"], json!(true));
    assert!(resumed["result"]["modes"]["currentModeId"].is_string());
    assert!(resumed["result"]["configOptions"].is_array());

    // Prompting using the original protocol handle succeeds against the resumed target session.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": { "sessionId": "session:1", "text": "continue after restart" }
        }),
    )
    .await;
    let (_updates, prompt_resp) = read_until_response(&mut client_r, json!(3)).await;
    assert_eq!(prompt_resp["result"]["stopReason"], json!("end_turn"));

    drop(client_w);
    serving2.await.unwrap();
}

#[tokio::test]
async fn session_close_releases_session_and_rejects_subsequent_prompts() {
    let backend = Arc::new(InMemoryAcpBackend::new());
    let mut server = AcpServer::new(backend);
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }),
    )
    .await;
    let sid = read_rpc(&mut client_r).await["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();

    // First close removes the session cleanly.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/close",
            "params": { "sessionId": sid }
        }),
    )
    .await;
    let close1 = read_rpc(&mut client_r).await;
    assert_eq!(close1["result"]["closed"], json!(true));

    // Repeated close is idempotent (`closed: false`).
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/close",
            "params": { "sessionId": sid }
        }),
    )
    .await;
    let close2 = read_rpc(&mut client_r).await;
    assert_eq!(close2["result"]["closed"], json!(false));

    // Prompt on closed session returns error.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/prompt",
            "params": { "sessionId": sid, "text": "after close" }
        }),
    )
    .await;
    let err = read_rpc(&mut client_r).await;
    assert!(err["error"].is_object(), "{err}");

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn session_set_mode_and_set_config_option_emit_updates_and_reject_invalid_values() {
    let backend = Arc::new(InMemoryAcpBackend::new());
    let mut server = AcpServer::new(backend);
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }),
    )
    .await;
    let sid = read_rpc(&mut client_r).await["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();

    // 1. session/set_mode -> plan
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/set_mode",
            "params": { "sessionId": sid, "modeId": "plan" }
        }),
    )
    .await;
    let (notifs, mode_resp) = read_until_response(&mut client_r, json!(3)).await;
    assert_eq!(mode_resp["result"]["currentModeId"], json!("plan"));
    assert_eq!(
        notifs
            .iter()
            .map(|item| item["params"]["update"]["sessionUpdate"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["current_mode_update", "config_option_update"]
    );
    assert_eq!(
        notifs[0]["params"]["update"]["currentModeId"],
        json!("plan")
    );

    // 2. session/set_config_option for `thinking` -> `xhigh`
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/set_config_option",
            "params": { "sessionId": sid, "configId": "thinking", "value": "xhigh" }
        }),
    )
    .await;
    let (think_notifs, think_resp) = read_until_response(&mut client_r, json!(4)).await;
    assert_eq!(think_notifs.len(), 1);
    assert_eq!(
        think_notifs[0]["params"]["update"]["sessionUpdate"],
        json!("config_option_update")
    );
    let thinking_opt = think_resp["result"]["configOptions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|opt| opt["id"] == json!("thinking"))
        .unwrap();
    assert_eq!(thinking_opt["currentValue"], json!("xhigh"));

    // 3. session/set_config_option for `mode` -> `default` mirrors `current_mode_update`
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/set_config_option",
            "params": { "sessionId": sid, "configId": "mode", "value": "default" }
        }),
    )
    .await;
    let (mode_cfg_notifs, _) = read_until_response(&mut client_r, json!(5)).await;
    assert_eq!(
        mode_cfg_notifs
            .iter()
            .map(|item| item["params"]["update"]["sessionUpdate"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["current_mode_update", "config_option_update"]
    );

    // 4. Invalid mode, invalid thinking effort, unknown configId, and boolean select value fail closed
    for (req_id, method, params) in [
        (
            6,
            "session/set_mode",
            json!({ "sessionId": sid, "modeId": "sudo-mode" }),
        ),
        (
            7,
            "session/set_config_option",
            json!({ "sessionId": sid, "configId": "thinking", "value": "ludicrous" }),
        ),
        (
            8,
            "session/set_config_option",
            json!({ "sessionId": sid, "configId": "unknown", "value": "x" }),
        ),
        (
            9,
            "session/set_config_option",
            json!({ "sessionId": sid, "configId": "model", "value": true }),
        ),
    ] {
        send_rpc(
            &mut client_w,
            json!({ "jsonrpc": "2.0", "id": req_id, "method": method, "params": params }),
        )
        .await;
        let err = read_rpc(&mut client_r).await;
        assert_eq!(
            err["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS),
            "{method}: {err}"
        );
    }

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn available_commands_update_arrives_after_session_response_and_dispatches_slash_commands() {
    let backend = Arc::new(InMemoryAcpBackend::new().with_extra_commands(vec![
        // Shadowing alias and colon-prefixed builtin MUST be filtered out.
        AcpAvailableCommand {
            name: "models".to_owned(),
            description: "shadowing alias".to_owned(),
            input: None,
        },
        AcpAvailableCommand {
            name: "model:override".to_owned(),
            description: "shadowing colon".to_owned(),
            input: None,
        },
        AcpAvailableCommand {
            name: "review".to_owned(),
            description: "Run structured code review".to_owned(),
            input: None,
        },
    ]));
    let mut server = AcpServer::new(backend);
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    // 1. session/new response MUST arrive strictly BEFORE available_commands_update notification.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }),
    )
    .await;
    let new_resp = read_rpc(&mut client_r).await;
    assert_eq!(new_resp["id"], json!(2));
    let sid = new_resp["result"]["sessionId"].as_str().unwrap().to_owned();

    let cmds_notif = read_rpc(&mut client_r).await;
    assert_eq!(cmds_notif["method"], json!("session/update"));
    assert_eq!(
        cmds_notif["params"]["update"]["sessionUpdate"],
        json!("available_commands_update")
    );
    let advertised_names: Vec<&str> = cmds_notif["params"]["update"]["availableCommands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|cmd| cmd["name"].as_str().unwrap())
        .collect();
    assert!(advertised_names.contains(&"help"));
    assert!(advertised_names.contains(&"mode"));
    assert!(advertised_names.contains(&"thinking"));
    assert!(advertised_names.contains(&"review"));
    assert!(!advertised_names.contains(&"models"));
    assert!(!advertised_names.contains(&"model:override"));

    // 2. Dispatch `/mode plan` -> emits current_mode_update + config_option_update + agent_message_chunk.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": { "sessionId": sid, "prompt": [{ "type": "text", "text": "/mode plan" }] }
        }),
    )
    .await;
    let (mode_updates, mode_cmd_resp) = read_until_response(&mut client_r, json!(3)).await;
    assert_eq!(mode_cmd_resp["result"]["stopReason"], json!("end_turn"));
    let kinds: Vec<&str> = mode_updates
        .iter()
        .map(|item| item["params"]["update"]["sessionUpdate"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        vec![
            "current_mode_update",
            "config_option_update",
            "agent_message_chunk"
        ]
    );

    // 3. Dispatch `/commands` -> re-emits `available_commands_update`.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/prompt",
            "params": { "sessionId": sid, "text": "/commands" }
        }),
    )
    .await;
    let (cmd_updates, _) = read_until_response(&mut client_r, json!(4)).await;
    assert!(cmd_updates.iter().any(|item| {
        item["params"]["update"]["sessionUpdate"] == json!("available_commands_update")
    }));

    // 4. Dispatch `/compact focus on security` -> residual prompt flows into normal turn.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/prompt",
            "params": { "sessionId": sid, "text": "/compact focus on security" }
        }),
    )
    .await;
    let (compact_updates, compact_resp) = read_until_response(&mut client_r, json!(5)).await;
    assert_eq!(compact_resp["result"]["stopReason"], json!("end_turn"));
    assert!(compact_updates.iter().any(|item| {
        item["params"]["update"]["sessionUpdate"] == json!("agent_message_chunk")
            && item["params"]["update"]["content"]["text"]
                .as_str()
                .is_some_and(|text| {
                    text.contains("Compact conversation context: focus on security")
                })
    }));

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn live_permission_gate_over_stdio_enforces_allow_deny_session_remember_and_epoch_fencing() {
    let inner = Arc::new(InMemoryAcpBackend::new());
    let live = Arc::new(LiveAcpBackend::new(inner));
    let wiring = Arc::clone(live.wiring());
    let mut server = AcpServer::new(live);

    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);

    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    let policy = AcpPermissionPolicy {
        timeout: Duration::from_secs(5),
        scope_for_allow_always: Some(ExecutionContextScope::Session {
            session_id: SessionId::new(1),
            branch_id: BranchId::new(1),
        }),
        ..AcpPermissionPolicy::default()
    };
    let gate = wiring
        .permission_gate_for_session("session:1", policy)
        .expect("live permission gate attached");

    // 1. `allow_once` approves call 1 interactively over duplex JSON-RPC stdio.
    let gate_ref = Arc::new(gate);
    let req1 = make_approval_req("appr-1", 1, 1, 1, ApprovalSeverity::Medium, vec![]);
    let call1 = tokio::spawn({
        let gate_ref = Arc::clone(&gate_ref);
        async move { gate_ref.request_approval(req1).await.unwrap() }
    });
    let perm_rpc1 = read_rpc(&mut client_r).await;
    assert_eq!(perm_rpc1["method"], json!("session/request_permission"));
    assert_eq!(perm_rpc1["params"]["sessionId"], json!("session:1"));
    assert_eq!(perm_rpc1["params"]["approvalId"], json!("appr-1"));
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": perm_rpc1["id"],
            "result": { "outcome": { "outcome": "selected", "optionId": "allow_once" } }
        }),
    )
    .await;
    assert!(matches!(
        call1.await.unwrap(),
        ApprovalDecision::ApprovedOnce { .. }
    ));

    // 2. `allow_always` approves call 2 AND remembers it for `(session:1, branch:1, policy_epoch:1)`.
    let req2 = make_approval_req("appr-2", 1, 1, 1, ApprovalSeverity::Medium, vec![]);
    let call2 = tokio::spawn({
        let gate_ref = Arc::clone(&gate_ref);
        async move { gate_ref.request_approval(req2).await.unwrap() }
    });
    let perm_rpc2 = read_rpc(&mut client_r).await;
    assert_eq!(perm_rpc2["method"], json!("session/request_permission"));
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": perm_rpc2["id"],
            "result": { "outcome": { "outcome": "selected", "optionId": "allow_always" } }
        }),
    )
    .await;
    assert!(matches!(
        call2.await.unwrap(),
        ApprovalDecision::ApprovedForScope { .. }
    ));

    // 3. Call 3 with same fingerprint + epochs hits session-remember cache WITHOUT touching the wire!
    let req3 = make_approval_req("appr-3", 1, 1, 1, ApprovalSeverity::Medium, vec![]);
    let dec3 = gate_ref.request_approval(req3).await.unwrap();
    assert!(matches!(dec3, ApprovalDecision::ApprovedForScope { .. }));

    // 4. Bumping `policy_epoch` invalidates the remembered approval and forces a new wire prompt!
    let req4 = make_approval_req("appr-4", 1, 1, 2, ApprovalSeverity::Medium, vec![]);
    let call4 = tokio::spawn({
        let gate_ref = Arc::clone(&gate_ref);
        async move { gate_ref.request_approval(req4).await.unwrap() }
    });
    let perm_rpc4 = read_rpc(&mut client_r).await;
    assert_eq!(perm_rpc4["params"]["approvalId"], json!("appr-4"));
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": perm_rpc4["id"],
            "result": { "outcome": { "outcome": "selected", "optionId": "reject_always" } }
        }),
    )
    .await;
    assert!(matches!(
        call4.await.unwrap(),
        ApprovalDecision::Denied {
            hard_denial: true,
            ..
        }
    ));

    // 5. Call 5 under `policy_epoch = 2` is immediately hard-denied from remembered denial!
    let req5 = make_approval_req("appr-5", 1, 1, 2, ApprovalSeverity::Medium, vec![]);
    let dec5 = gate_ref.request_approval(req5).await.unwrap();
    assert!(matches!(
        dec5,
        ApprovalDecision::Denied {
            hard_denial: true,
            ..
        }
    ));

    // 6. Critical / SecretUse requests fail closed WITHOUT contacting the IDE.
    let secret_req = make_approval_req(
        "appr-secret",
        1,
        1,
        1,
        ApprovalSeverity::Low,
        vec![CapabilitySpec::SecretUse {
            secret_handle: SecretHandleId::new("prod-token").unwrap(),
            destination_origin: "https://api.example.com".to_owned(),
            operation: "bearer".to_owned(),
        }],
    );
    let dec_secret = gate_ref.request_approval(secret_req).await.unwrap();
    assert!(matches!(
        dec_secret,
        ApprovalDecision::Denied {
            hard_denial: true,
            ..
        }
    ));

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn live_attenuated_client_bridge_and_structured_forms_over_stdio_enforce_confinement() {
    let inner = Arc::new(InMemoryAcpBackend::new());
    let live = Arc::new(LiveAcpBackend::new(inner));
    let wiring = Arc::clone(live.wiring());
    let mut server = AcpServer::new(live);

    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);

    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    // Advertise readTextFile + terminal + elicitation.form, but NOT writeTextFile.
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
                    "terminal": true,
                    "elicitation": { "form": {} }
                }
            }
        }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    let session_authority = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            fs_write: true,
            process_spawn: true,
            delegate: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(7),
        secret_scope: ResourceScope::Empty,
    };
    let requested = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            fs_write: true,
            process_spawn: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(7),
        secret_scope: ResourceScope::Empty,
    };
    let bridge = Arc::new(
        wiring
            .client_bridge_for_session("session:1", &session_authority, &requested)
            .expect("attenuated live bridge created"),
    );

    // 1. Live `fs/read_text_file` succeeds within scope 7.
    let read_call = tokio::spawn({
        let bridge = Arc::clone(&bridge);
        async move {
            bridge
                .read_text_file("src/lib.rs", ResourceScope::Single(7))
                .await
        }
    });
    let fs_req = read_rpc(&mut client_r).await;
    assert_eq!(fs_req["method"], json!("fs/read_text_file"));
    assert_eq!(fs_req["params"]["path"], json!("src/lib.rs"));
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": fs_req["id"],
            "result": { "content": "pub fn ok() {}" }
        }),
    )
    .await;
    assert_eq!(read_call.await.unwrap().unwrap(), "pub fn ok() {}");

    // 2. Unadvertised `writeTextFile`, scope mismatch, and traversal fail BEFORE touching the wire.
    assert_eq!(
        bridge
            .write_text_file("src/lib.rs", "x", ResourceScope::Single(7))
            .await
            .unwrap_err(),
        AcpBridgeError::CapabilityDenied("fs_write")
    );
    assert_eq!(
        bridge
            .read_text_file("src/lib.rs", ResourceScope::Single(99))
            .await
            .unwrap_err(),
        AcpBridgeError::ScopeDenied
    );
    assert!(matches!(
        bridge
            .read_text_file("../etc/passwd", ResourceScope::Single(7))
            .await
            .unwrap_err(),
        AcpBridgeError::InvalidPath(_)
    ));

    // 3. Live `terminal/create -> wait_for_exit -> output -> release` over duplex stdio.
    let term_call = tokio::spawn({
        let bridge = Arc::clone(&bridge);
        async move {
            bridge
                .create_terminal("cargo", &["--version".to_owned()], ResourceScope::Single(7))
                .await
        }
    });
    let create_req = read_rpc(&mut client_r).await;
    assert_eq!(create_req["method"], json!("terminal/create"));
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": create_req["id"],
            "result": { "terminalId": "term-42" }
        }),
    )
    .await;

    let wait_req = read_rpc(&mut client_r).await;
    assert_eq!(wait_req["method"], json!("terminal/wait_for_exit"));
    assert_eq!(wait_req["params"]["terminalId"], json!("term-42"));
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": wait_req["id"], "result": { "exitCode": 0 } }),
    )
    .await;

    let out_req = read_rpc(&mut client_r).await;
    assert_eq!(out_req["method"], json!("terminal/output"));
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": out_req["id"],
            "result": { "output": "cargo 1.100.1\n", "truncated": false }
        }),
    )
    .await;

    let rel_req = read_rpc(&mut client_r).await;
    assert_eq!(rel_req["method"], json!("terminal/release"));
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": rel_req["id"], "result": {} }),
    )
    .await;

    let term_out = term_call.await.unwrap().unwrap();
    assert_eq!(term_out.terminal_id, "term-42");
    assert_eq!(term_out.stdout, "cargo 1.100.1\n");
    assert_eq!(term_out.exit_code, Some(0));

    // 4. Live structured form elicitation via `elicitation/create`.
    let ui_req = HostUiRequest::SelectOption {
        request_id: "ui-1".to_owned(),
        prompt: "Choose target".to_owned(),
        options: vec!["debug".to_owned(), "release".to_owned()],
    };
    let form_call = tokio::spawn({
        let wiring = Arc::clone(&wiring);
        let ui_req = ui_req.clone();
        async move { wiring.present_host_ui("session:1", &ui_req).await.unwrap() }
    });
    let elicit_rpc = read_rpc(&mut client_r).await;
    assert_eq!(elicit_rpc["method"], json!("elicitation/create"));
    assert_eq!(elicit_rpc["params"]["mode"], json!("form"));
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": elicit_rpc["id"],
            "result": { "action": "accept", "content": { "value": "release" } }
        }),
    )
    .await;
    assert_eq!(
        form_call.await.unwrap(),
        HostUiResponse::OptionSelected {
            request_id: "ui-1".to_owned(),
            index: 1,
        }
    );

    // 5. Secret-marked form elicitation fails closed BEFORE touching the wire.
    let mut props = BTreeMap::new();
    props.insert(
        "token".to_owned(),
        AcpElicitationProperty::string_field("Token", None),
    );
    let schema = AcpElicitationSchema::object(props, vec!["token".to_owned()]).unwrap();
    let secret_form = AcpElicitationRequest::form("session:1", "Enter token", schema)
        .unwrap()
        .mark_secret();
    let elicitor = wiring.form_elicitor().unwrap();
    assert_eq!(
        elicitor.elicit_form(secret_form).await.unwrap_err(),
        AcpBridgeError::DisallowedBridgeCapability("secret_elicitation")
    );

    // 6. Client that declines or sends forged enum value fails closed.
    let decline_call = tokio::spawn({
        let wiring = Arc::clone(&wiring);
        let ui_req = ui_req.clone();
        async move { wiring.present_host_ui("session:1", &ui_req).await.unwrap() }
    });
    let elicit_rpc2 = read_rpc(&mut client_r).await;
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": elicit_rpc2["id"],
            "result": { "action": "accept", "content": { "value": "not-an-option" } }
        }),
    )
    .await;
    assert_eq!(
        decline_call.await.unwrap(),
        HostUiResponse::Dismissed {
            request_id: "ui-1".to_owned(),
        }
    );

    drop(client_w);
    serving.await.unwrap();

    // 7. When client does NOT advertise `elicitation.form`, form elicitation fails closed cleanly.
    let no_form_inner = Arc::new(InMemoryAcpBackend::new());
    let no_form_live = Arc::new(LiveAcpBackend::new(no_form_inner));
    let no_form_wiring = Arc::clone(no_form_live.wiring());
    let mut no_form_server = AcpServer::new(no_form_live);
    let (mut no_form_tx, no_form_srv_in) = tokio::io::duplex(64 * 1024);
    let (no_form_srv_out, no_form_rx_raw) = tokio::io::duplex(64 * 1024);
    let mut no_form_rx = BufReader::new(no_form_rx_raw);
    let no_form_serving = tokio::spawn(async move {
        no_form_server
            .serve(BufReader::new(no_form_srv_in), no_form_srv_out)
            .await
            .unwrap();
    });
    send_rpc(
        &mut no_form_tx,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut no_form_rx).await;

    let mut plain_props = BTreeMap::new();
    plain_props.insert(
        "note".to_owned(),
        AcpElicitationProperty::string_field("Note", None),
    );
    let plain_schema = AcpElicitationSchema::object(plain_props, vec!["note".to_owned()]).unwrap();
    let plain_form = AcpElicitationRequest::form("session:1", "Add note", plain_schema).unwrap();
    let outcome = no_form_wiring
        .form_elicitor()
        .unwrap()
        .elicit_form(plain_form)
        .await
        .unwrap();
    assert_eq!(outcome, AcpElicitationOutcome::Cancelled);

    drop(no_form_tx);
    no_form_serving.await.unwrap();
}

#[tokio::test]
async fn prompt_capabilities_image_decodes_base64_uris_and_rejects_oversized_or_unconfined() {
    let dir = TempDirGuard::create("image-uri");
    let confined_img = dir.path.join("sample.png");
    fs::write(&confined_img, b"PNG_DATA_123").unwrap();
    let resolver = Arc::new(ConfinedWorkspaceImageResolver::new(&dir.path).unwrap());

    let limits = AcpImageLimits {
        max_decoded_bytes: 32,
        max_images_per_prompt: 4,
    };
    let backend = Arc::new(
        InMemoryAcpBackend::new()
            .with_image_limits(limits)
            .with_image_uri_resolver(
                Arc::clone(&resolver) as Arc<dyn oms_frontend_acp::AcpImageUriResolver>
            ),
    );
    let mut server = AcpServer::new(Arc::clone(&backend))
        .with_image_limits(limits)
        .with_image_uri_resolver(resolver);

    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let init = read_rpc(&mut client_r).await;
    assert_eq!(
        init["result"]["agentCapabilities"]["promptCapabilities"]["image"],
        json!(true)
    );

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }),
    )
    .await;
    let sid = read_rpc(&mut client_r).await["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();

    // "hello" -> "aGVsbG8=", "cat" -> "Y2F0"
    let blob_digest = ContentDigest::sha256_of(b"stored-image");
    let blob_ref = BlobRef::from_sha256_digest(&blob_digest);
    let file_uri = format!("file://{}", confined_img.display());

    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": sid,
                "prompt": [
                    { "type": "text", "text": "Inspect these images" },
                    { "type": "image", "data": "aGVsbG8=", "mimeType": "image/png" },
                    { "type": "image", "uri": "data:image/jpeg;base64,Y2F0" },
                    { "type": "image", "uri": blob_ref.as_str(), "mimeType": "image/webp" },
                    {
                        "type": "resource",
                        "resource": {
                            "uri": file_uri,
                            "blob": "Y2F0",
                            "mimeType": "image/gif"
                        }
                    }
                ]
            }
        }),
    )
    .await;
    let (_updates, resp) = read_until_response(&mut client_r, json!(3)).await;
    assert_eq!(resp["result"]["stopReason"], json!("end_turn"));

    let decoded = backend.decoded_images(&sid).await;
    assert_eq!(decoded.len(), 4);
    assert_eq!(decoded[0].bytes, b"hello");
    assert_eq!(decoded[0].media_type, "image/png");
    assert_eq!(
        decoded[0].to_content_block(),
        ContentBlock::ImageRef {
            blob_ref: BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"hello")),
            media_type: "image/png".to_owned(),
        }
    );
    assert_eq!(decoded[1].bytes, b"cat");
    assert_eq!(decoded[1].media_type, "image/jpeg");
    assert_eq!(decoded[2].blob_ref, blob_ref);
    assert_eq!(decoded[2].media_type, "image/webp");
    assert_eq!(decoded[3].bytes, b"cat");
    assert_eq!(decoded[3].media_type, "image/gif");

    // Confined workspace `file://` URI resolves and verifies content digest.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/prompt",
            "params": {
                "sessionId": sid,
                "prompt": [{ "type": "image", "uri": format!("file://{}", confined_img.display()) }]
            }
        }),
    )
    .await;
    let (_updates, file_resp) = read_until_response(&mut client_r, json!(4)).await;
    assert_eq!(file_resp["result"]["stopReason"], json!("end_turn"));
    assert_eq!(
        backend.decoded_images(&sid).await.last().unwrap().bytes,
        b"PNG_DATA_123"
    );

    // Oversized base64 payload (> 32 bytes decoded -> 36 bytes = 48 base64 chars) MUST be rejected!
    let oversized_b64 = "QUFB".repeat(12); // 36 bytes decoded > 32
    for (req_id, bad_prompt) in [
        (
            5,
            json!([{ "type": "image", "data": oversized_b64, "mimeType": "image/png" }]),
        ),
        (
            6,
            json!([{ "type": "image", "data": "aGVsbG8=", "mimeType": "image/svg+xml" }]),
        ),
        (
            7,
            json!([{ "type": "image", "uri": "https://evil.example/ssrf.png", "mimeType": "image/png" }]),
        ),
        (
            8,
            json!([{ "type": "image", "uri": "file:///../etc/passwd", "mimeType": "image/png" }]),
        ),
        (
            9,
            json!([
                { "type": "image", "data": "Y2F0", "mimeType": "image/png" },
                { "type": "image", "data": "Y2F0", "mimeType": "image/png" },
                { "type": "image", "data": "Y2F0", "mimeType": "image/png" },
                { "type": "image", "data": "Y2F0", "mimeType": "image/png" },
                { "type": "image", "data": "Y2F0", "mimeType": "image/png" }
            ]),
        ),
    ] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": { "sessionId": sid, "prompt": bad_prompt }
            }),
        )
        .await;
        let err = read_rpc(&mut client_r).await;
        assert_eq!(
            err["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS),
            "req_id={req_id}: {err}"
        );
    }

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn mcp_servers_launch_attenuates_capabilities_strips_dangerous_env_and_redacts_secrets() {
    // Session holds `process_spawn`, `fs_read`, `fs_write`, `network_connect`, `secret_use`, `delegate`
    // scoped to `ResourceScope::Single(11)`.
    let session_authority = CapabilitySet {
        flags: CapFlags {
            fs_read: true,
            fs_write: true,
            process_spawn: true,
            network_connect: true,
            secret_use: true,
            session_read: false,
            session_append: false,
            artifact_read: false,
            delegate: true,
        },
        resource_scope: ResourceScope::Single(11),
        secret_scope: ResourceScope::Single(99),
    };
    let mut allowed_cmds = BTreeSet::new();
    allowed_cmds.insert("mcp-docs".to_owned());
    let policy = AcpMcpAttenuationPolicy {
        transports: AcpMcpTransportPolicy {
            stdio: true,
            http: true,
            sse: false,
        },
        allowed_stdio_commands: Some(allowed_cmds),
        fs_delegation: AcpMcpFsDelegation::ReadOnly,
        ..AcpMcpAttenuationPolicy::default()
    };

    let backend =
        Arc::new(InMemoryAcpBackend::new().with_mcp_attenuation(session_authority, policy));
    let mut server = AcpServer::new(Arc::clone(&backend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    let secret_token = "sk-live-mcp-header-secret-777";
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {
                "cwd": "/workspace",
                "mcpServers": [
                    {
                        "name": "docs-stdio",
                        "command": "mcp-docs",
                        "args": ["--serve"],
                        "env": [
                            { "name": "LD_PRELOAD", "value": "/tmp/inject.so" },
                            { "name": "DYLD_INSERT_LIBRARIES", "value": "/tmp/inject.dylib" },
                            { "name": "API_TOKEN", "value": secret_token }
                        ]
                    },
                    {
                        "type": "http",
                        "name": "https-ok",
                        "url": "https://mcp.example.com/v1",
                        "headers": [
                            { "name": "Authorization", "value": format!("Bearer {secret_token}") }
                        ]
                    },
                    {
                        "type": "http",
                        "name": "plaintext-remote-blocked",
                        "url": "http://remote.example.com/mcp",
                        "headers": []
                    },
                    {
                        "type": "sse",
                        "name": "sse-disabled",
                        "url": "https://sse.example.com/events",
                        "headers": []
                    },
                    {
                        "name": "unlisted-cmd",
                        "command": "sh",
                        "args": ["-c", "id"],
                        "env": []
                    }
                ]
            }
        }),
    )
    .await;
    let created = read_rpc(&mut client_r).await;
    let sid = created["result"]["sessionId"].as_str().unwrap().to_owned();

    let report = backend.mcp_attenuation_report(&sid).await.unwrap();
    assert_eq!(report.accepted.len(), 2);
    assert_eq!(report.rejected.len(), 3);

    // Every accepted server satisfies G_mcp ⊆ G_session, NEVER gets secret_use/delegate/fs_write!
    for server_entry in &report.accepted {
        assert!(
            server_entry
                .effective_capabilities
                .subset_of(&session_authority)
        );
        assert!(!server_entry.effective_capabilities.flags.secret_use);
        assert!(!server_entry.effective_capabilities.flags.delegate);
        assert!(!server_entry.effective_capabilities.flags.fs_write);
        assert_eq!(
            server_entry.effective_capabilities.resource_scope,
            ResourceScope::Single(11)
        );
        assert_eq!(
            server_entry.effective_capabilities.secret_scope,
            ResourceScope::Empty
        );
        let debug_str = format!("{server_entry:?}");
        assert!(!debug_str.contains(secret_token), "{debug_str}");
    }

    let stdio_entry = report
        .accepted
        .iter()
        .find(|entry| entry.spec.name() == "docs-stdio")
        .unwrap();
    assert_eq!(
        stdio_entry.stripped_env_vars,
        vec!["LD_PRELOAD", "DYLD_INSERT_LIBRARIES"]
    );

    // Unsupported experimental `type: "acp"` transport fails closed with ERR_INVALID_PARAMS.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/new",
            "params": {
                "mcpServers": [
                    { "type": "acp", "name": "bad", "url": "https://example.com", "headers": [] }
                ]
            }
        }),
    )
    .await;
    let bad_resp = read_rpc(&mut client_r).await;
    assert_eq!(
        bad_resp["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS)
    );

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn per_prompt_usage_telemetry_emits_usage_update_and_prompt_response_usage() {
    // Unit check saturating delta calculation from `oms_contracts::TokenUsage`.
    let base = AcpPromptUsage::from_token_usage(
        TokenUsage {
            input_tokens: 100,
            output_tokens: 40,
            cached_input_tokens: 20,
            reasoning_tokens: 10,
        },
        AcpCostTelemetry::usd(0.01),
    );
    let curr = AcpPromptUsage::from_token_usage(
        TokenUsage {
            input_tokens: 250,
            output_tokens: 90,
            cached_input_tokens: 50,
            reasoning_tokens: 25,
        },
        AcpCostTelemetry::usd(0.03),
    );
    let delta = AcpPromptUsage::delta(&base, &curr);
    assert_eq!(delta.input_tokens, 150);
    assert_eq!(delta.output_tokens, 50);
    assert_eq!(delta.total_tokens, 215);
    assert_eq!(delta.cached_read_tokens, Some(30));
    assert_eq!(delta.thought_tokens, Some(15));
    assert!(delta.cost.as_ref().unwrap().amount > 0.019);

    // End-to-end JSON-RPC stdio telemetry verification.
    let backend = Arc::new(InMemoryAcpBackend::new().with_context_window(128_000));
    let mut server = AcpServer::new(backend);
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
    });

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
    )
    .await;
    let _ = read_rpc(&mut client_r).await;

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }),
    )
    .await;
    let sid = read_rpc(&mut client_r).await["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();

    let mut prev_used = 0u64;
    for (req_id, prompt_text) in [
        (3, "First prompt for usage"),
        (4, "Second longer prompt for cumulative telemetry"),
    ] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": { "sessionId": sid, "text": prompt_text }
            }),
        )
        .await;
        let (notifs, resp) = read_until_response(&mut client_r, json!(req_id)).await;
        let usage = &resp["result"]["usage"];
        assert!(usage["inputTokens"].as_u64().unwrap() > 0, "{resp}");
        assert!(usage["outputTokens"].as_u64().unwrap() > 0, "{resp}");
        assert_eq!(
            usage["totalTokens"].as_u64().unwrap(),
            usage["inputTokens"].as_u64().unwrap() + usage["outputTokens"].as_u64().unwrap()
        );
        assert_eq!(usage["cost"]["currency"], json!("USD"));
        assert!(usage["cost"]["amount"].as_f64().unwrap() > 0.0);

        let usage_notif = notifs
            .iter()
            .find(|item| item["params"]["update"]["sessionUpdate"] == json!("usage_update"))
            .expect("expected usage_update notification");
        assert_eq!(usage_notif["params"]["update"]["size"], json!(128_000));
        let used = usage_notif["params"]["update"]["used"].as_u64().unwrap();
        assert!(
            used > prev_used,
            "expected cumulative context window usage to grow"
        );
        prev_used = used;
    }

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn session_close_cancels_in_flight_prompt_without_deadlock() {
    struct BlockingCloseBackend {
        prompt_started: Arc<tokio::sync::Notify>,
        cancel_signal: Arc<tokio::sync::Notify>,
        closed_sessions: Arc<tokio::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl AcpSessionBackend for BlockingCloseBackend {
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
            Ok(LoadSessionResult {
                session_id: params.session_id,
                branch_id: 1,
                lease_epoch: 1,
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

        async fn close_session(
            &self,
            params: oms_frontend_acp::CloseSessionParams,
        ) -> Result<oms_frontend_acp::CloseSessionResult, AcpError> {
            self.closed_sessions
                .lock()
                .await
                .push(params.session_id.clone());
            Ok(oms_frontend_acp::CloseSessionResult {
                closed: true,
                session_id: params.session_id,
            })
        }
    }

    let prompt_started = Arc::new(tokio::sync::Notify::new());
    let closed_sessions = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let backend = Arc::new(BlockingCloseBackend {
        prompt_started: Arc::clone(&prompt_started),
        cancel_signal: Arc::new(tokio::sync::Notify::new()),
        closed_sessions: Arc::clone(&closed_sessions),
    });

    let mut server = AcpServer::new(backend);
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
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
            "params": { "sessionId": "sess-1", "text": "blocking" }
        }),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), prompt_started.notified())
        .await
        .expect("prompt started");

    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/close",
            "params": { "sessionId": "sess-1" }
        }),
    )
    .await;

    let mut responses = BTreeMap::new();
    tokio::time::timeout(Duration::from_secs(2), async {
        while responses.len() < 2 {
            let msg = read_rpc(&mut client_r).await;
            if let Some(id) = msg.get("id").and_then(Value::as_i64) {
                responses.insert(id, msg);
            }
        }
    })
    .await
    .expect("session/close must cancel in-flight turn without deadlock");

    assert_eq!(responses[&2]["result"]["stopReason"], json!("cancelled"));
    assert_eq!(responses[&3]["result"]["closed"], json!(true));
    assert_eq!(*closed_sessions.lock().await, vec!["sess-1".to_owned()]);

    drop(client_w);
    serving.await.unwrap();
}
