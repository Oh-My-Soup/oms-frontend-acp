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
        atomic::{AtomicBool, AtomicUsize, Ordering},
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
    ACP_SESSION_HANDLES_FILENAME, ACP_TERMINAL_AUTH_FLAG, AcpAuthMethod, AcpAvailableCommand,
    AcpBridgeError, AcpClientCapabilities, AcpClientChannel, AcpClientProfile, AcpCostTelemetry,
    AcpElicitationOutcome, AcpElicitationProperty, AcpElicitationRequest, AcpElicitationSchema,
    AcpEmbeddedResource, AcpError, AcpFormElicitor, AcpImageLimits, AcpImageUriResolver,
    AcpMcpAttenuationPolicy, AcpMcpFsDelegation, AcpMcpServerSpec, AcpMcpTransportPolicy,
    AcpNameValue, AcpPermissionPolicy, AcpPromptContent, AcpPromptUsage, AcpServer,
    AcpSessionApprovalMemory, AcpSessionBackend, AcpSessionHandleStore, AcpSessionStateSnapshot,
    CancelParams, CancelResult, CloseSessionParams, CloseSessionResult,
    ConfinedWorkspaceImageResolver, ForkSessionParams, ForkSessionResult, InMemoryAcpBackend,
    ListSessionsParams, ListSessionsResult, LiveAcpBackend, LoadSessionParams, LoadSessionResult,
    MAX_HANDLE_STORE_FILE_BYTES, MAX_REMEMBERED_ACP_APPROVALS, MAX_REMEMBERED_ACP_BRANCHES,
    NewSessionParams, NewSessionResult, PromptParams, PromptResult, RememberedAcpApproval,
    ResumeSessionParams, SteeringParams, SteeringResult, attenuate_mcp_servers,
    decode_bounded_base64, decode_prompt_images, elicitation_to_host_ui_response,
    parse_elicitation_response, prepare_terminal_auth_args, validate_env_var_name,
};
use oms_kernel::{CapFlags, CapabilitySet, ResourceScope};
use oms_sdk::{FixedClock, TrustedApprovalChannel};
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

fn path_to_file_uri(path: &std::path::Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    if text.starts_with('/') {
        format!("file://{text}")
    } else {
        format!("file:///{text}")
    }
}

fn path_to_localhost_file_uri(path: &std::path::Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    if text.starts_with('/') {
        format!("file://localhost{text}")
    } else {
        format!("file://localhost/{text}")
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
    assert!(validate_env_var_name("OMS_API_KEY=sk-test-leaked").is_err());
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
            .with_image_uri_resolver(Arc::clone(&resolver) as Arc<dyn AcpImageUriResolver>),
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
    let file_uri = path_to_file_uri(&confined_img);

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
                "prompt": [{ "type": "image", "uri": path_to_file_uri(&confined_img) }]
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

    let secret_token = "sk-test-mcp-header-secret-777";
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
    assert_eq!(base.total_tokens, 140);
    assert_eq!(curr.total_tokens, 340);
    assert_eq!(delta.input_tokens, 150);
    assert_eq!(delta.output_tokens, 50);
    assert_eq!(delta.total_tokens, 200);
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
            params: CloseSessionParams,
        ) -> Result<CloseSessionResult, AcpError> {
            self.closed_sessions
                .lock()
                .await
                .push(params.session_id.clone());
            Ok(CloseSessionResult {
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

#[tokio::test]
async fn default_backend_auth_methods_and_authenticate_fail_closed() {
    struct MinimalBackend;

    #[async_trait]
    impl AcpSessionBackend for MinimalBackend {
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
            Ok(PromptResult {
                stop_reason: "end_turn".to_owned(),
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
            Ok(CancelResult {
                cancelled: true,
                session_id: params.session_id,
            })
        }
    }

    let backend = Arc::new(MinimalBackend);
    assert_eq!(
        backend.auth_methods(&AcpClientProfile::default()).await,
        Vec::new()
    );
    let direct_auth = backend
        .authenticate(oms_frontend_acp::AuthenticateParams {
            method_id: "oauth".to_owned(),
        })
        .await
        .unwrap_err();
    assert!(matches!(
        direct_auth,
        AcpError::Rpc {
            code,
            ..
        } if code == oms_frontend_acp::protocol::ERR_METHOD_NOT_FOUND
    ));

    // 1. Default server with minimal backend advertises no authMethods and rejects authenticate.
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
    let init = read_rpc(&mut client_r).await;
    assert!(
        init["result"].get("authMethods").is_none(),
        "minimal backend must not advertise default auth methods: {init}"
    );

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
    let auth_err = read_rpc(&mut client_r).await;
    assert_eq!(
        auth_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_METHOD_NOT_FOUND)
    );
    drop(client_w);
    serving.await.unwrap();

    // 2. Even if server configures custom auth methods, default backend::authenticate fails closed.
    let mut custom_server =
        AcpServer::new(backend).with_auth_methods(AcpAuthMethod::defaults(false));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        custom_server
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
            "method": "authenticate",
            "params": { "methodId": "oauth" }
        }),
    )
    .await;
    let auth_err = read_rpc(&mut client_r).await;
    assert_eq!(
        auth_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_METHOD_NOT_FOUND)
    );
    drop(client_w);
    serving.await.unwrap();
}

#[test]
fn mcp_attenuation_blocks_loopback_bypasses_hijack_env_empty_scope_and_malformed_types() {
    let session_auth = CapabilitySet {
        flags: CapFlags {
            process_spawn: true,
            network_connect: true,
            fs_read: true,
            delegate: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(5),
        secret_scope: ResourceScope::Empty,
    };
    let policy = AcpMcpAttenuationPolicy::default();

    // 1. Loopback bypass URLs must ALL be rejected; legitimate loopback URLs must pass.
    let bad_urls = [
        "http://[::1].evil.com/mcp",
        "http://[::1]evil.com/mcp",
        "http://[::1]:notaport/mcp",
        "http://localhost:80\\evil.com",
        "http://localhost:notaport",
        "http://localhost:0/mcp",
        "http://localhost:0080/mcp",
        "http://localhost.evil.com/mcp",
        "http://127.0.0.1.evil.com/mcp",
        "http://user:pass@localhost/mcp",
    ];
    for (idx, url) in bad_urls.iter().enumerate() {
        let raw = vec![json!({
            "type": "http",
            "name": format!("bad-url-{idx}"),
            "url": url,
            "headers": []
        })];
        let report = attenuate_mcp_servers(&raw, &session_auth, &policy).unwrap();
        assert!(
            report.accepted.is_empty() && report.rejected.len() == 1,
            "expected loopback bypass `{url}` to be rejected, got {report:?}"
        );
    }

    let good_urls = [
        "http://localhost/mcp",
        "http://localhost:8080/mcp",
        "http://127.0.0.1:3000/mcp",
        "http://[::1]/mcp",
        "http://[::1]:9000/mcp",
    ];
    for (idx, url) in good_urls.iter().enumerate() {
        let raw = vec![json!({
            "type": "http",
            "name": format!("good-url-{idx}"),
            "url": url,
            "headers": []
        })];
        let report = attenuate_mcp_servers(&raw, &session_auth, &policy).unwrap();
        assert_eq!(report.accepted.len(), 1, "expected `{url}` to be accepted");
    }

    // 2. Dangerous hijack env vars and prefixes (including lowercase PATH and LD_/DYLD_/BASH_FUNC_)
    // must be stripped.
    let dangerous_vars = [
        "PATH",
        "path",
        "PATHEXT",
        "COMSPEC",
        "IFS",
        "ZDOTDIR",
        "LD_CUSTOM_INJECT",
        "DYLD_CUSTOM_INJECT",
        "BASH_FUNC_evil",
        "PYTHONHOME",
        "RUBYLIB",
        "PERL5LIB",
        "JAVA_TOOL_OPTIONS",
        "_JAVA_OPTIONS",
        "GIT_SSH_COMMAND",
    ];
    let mut env_json: Vec<Value> = dangerous_vars
        .iter()
        .map(|name| json!({ "name": name, "value": "hijack" }))
        .collect();
    env_json.push(json!({ "name": "SAFE_MCP_OPTION", "value": "enabled" }));

    let stdio_report = attenuate_mcp_servers(
        &[json!({
            "name": "stdio-check",
            "command": "mcp-tool",
            "args": [],
            "env": env_json,
        })],
        &session_auth,
        &policy,
    )
    .unwrap();
    assert_eq!(stdio_report.accepted.len(), 1);
    assert_eq!(
        stdio_report.accepted[0].stripped_env_vars.len(),
        dangerous_vars.len()
    );
    if let AcpMcpServerSpec::Stdio { env, .. } = &stdio_report.accepted[0].spec {
        assert_eq!(
            env,
            &vec![AcpNameValue {
                name: "SAFE_MCP_OPTION".to_owned(),
                value: "enabled".to_owned(),
            }]
        );
    } else {
        panic!("expected stdio spec");
    }

    // 3. Invalid env and HTTP header names/values fail closed with InvalidParams.
    for invalid_entry in [
        json!({ "name": "bad-env-space", "command": "mcp", "env": [{ "name": "BAD NAME", "value": "1" }] }),
        json!({ "name": "bad-env-colon", "command": "mcp", "env": [{ "name": "BAD:NAME", "value": "1" }] }),
        json!({ "type": "http", "name": "bad-hdr-space", "url": "https://mcp.example.com", "headers": [{ "name": "Bad Header", "value": "1" }] }),
        json!({ "type": "http", "name": "bad-hdr-colon", "url": "https://mcp.example.com", "headers": [{ "name": "Bad:Header", "value": "1" }] }),
        json!({ "type": "http", "name": "bad-hdr-crlf", "url": "https://mcp.example.com", "headers": [{ "name": "X-Test", "value": "ok\r\nX-Injected: yes" }] }),
        json!({ "type": 123, "name": "bad-type-num", "command": "mcp" }),
        json!({ "type": null, "name": "bad-type-null", "command": "mcp" }),
    ] {
        assert!(
            matches!(
                attenuate_mcp_servers(&[invalid_entry], &session_auth, &policy),
                Err(AcpError::InvalidParams(_))
            ),
            "expected invalid entry to fail closed"
        );
    }

    // 4. ResourceScope::Empty session authority must reject all MCP servers fail-closed.
    let empty_scope_auth = CapabilitySet {
        resource_scope: ResourceScope::Empty,
        ..session_auth
    };
    let empty_report = attenuate_mcp_servers(
        &[
            json!({ "name": "stdio-empty", "command": "mcp-tool", "env": [] }),
            json!({ "type": "http", "name": "http-empty", "url": "https://mcp.example.com", "headers": [] }),
        ],
        &empty_scope_auth,
        &policy,
    )
    .unwrap();
    assert_eq!(empty_report.accepted, Vec::new());
    assert_eq!(empty_report.rejected.len(), 2);

    // 5. Debug redacts URL query/fragment/userinfo secrets on both Http and Sse specs.
    let query_secret = "sk-test-sse-query-secret-555";
    let sse_spec = AcpMcpServerSpec::Sse {
        name: "events".to_owned(),
        url: format!("https://alice:sk-test-pass@mcp.example.com/sse?api_key={query_secret}#tok"),
        headers: vec![],
    };
    let sse_debug = format!("{sse_spec:?}");
    assert!(!sse_debug.contains(query_secret), "{sse_debug}");
    assert!(!sse_debug.contains("sk-test-pass"), "{sse_debug}");
    assert!(sse_debug.contains("[REDACTED]"), "{sse_debug}");
}

#[test]
fn handle_store_rejects_oversized_writes_rolls_back_failures_and_validates_loaded_state() {
    let dir = TempDirGuard::create("handle-hardening");
    let path = dir.path.join(ACP_SESSION_HANDLES_FILENAME);

    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let store = AcpSessionHandleStore::open(&path)
        .unwrap()
        .with_clock(Arc::clone(&clock) as Arc<dyn oms_sdk::Clock>);
    let entry = store
        .record_remap("session:1", "session:2", None, Some("/ws/one".to_owned()))
        .unwrap();
    assert_eq!(entry.updated_at_unix_ms, 1_700_000_000_000);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "handle store file must be owner-only 0600");
    }

    // 1. Pre-write size cap prevents self-bricking and rolls back memory on overflow.
    // Pre-seed 235 entries (~990 KiB) so crossing the 1 MiB cap only performs a few fsyncs.
    let long_cwd = "/".to_owned() + &"a".repeat(4095);
    let cap_path = dir.path.join("cap-handles.json");
    let mut seeded = serde_json::Map::new();
    for idx in 1..=235usize {
        seeded.insert(
            format!("session:{idx}"),
            json!({
                "targetSessionId": format!("session:target-{idx}"),
                "cwd": long_cwd,
                "updatedAtUnixMs": 1_700_000_000_000u64,
            }),
        );
    }
    let seeded_bytes =
        serde_json::to_vec_pretty(&json!({ "version": 1, "handles": seeded })).unwrap();
    assert!(
        u64::try_from(seeded_bytes.len()).unwrap() < MAX_HANDLE_STORE_FILE_BYTES,
        "seeded file must start under the 1 MiB cap"
    );
    fs::write(&cap_path, seeded_bytes).unwrap();

    let cap_store = AcpSessionHandleStore::open(&cap_path).unwrap();
    let mut hit_cap = false;
    let mut last_inserted = 235usize;
    for idx in 236..270 {
        match cap_store.record_remap(
            format!("session:{idx}"),
            format!("session:target-{idx}"),
            None,
            Some(long_cwd.clone()),
        ) {
            Ok(_) => last_inserted = idx,
            Err(AcpError::InvalidParams(_)) => {
                hit_cap = true;
                assert!(
                    cap_store.get(&format!("session:{idx}")).is_none(),
                    "failed write must roll back in-memory state"
                );
                break;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert!(hit_cap, "expected 1 MiB file size cap to reject write");
    assert!(cap_store.get(&format!("session:{last_inserted}")).is_some());
    drop(cap_store);

    // Reloading after size-cap rejection MUST succeed (never self-bricked).
    let reloaded = AcpSessionHandleStore::open(&cap_path).unwrap();
    assert!(reloaded.get(&format!("session:{last_inserted}")).is_some());
    drop(reloaded);
    drop(store);

    // 2. Write failure rollback on record_remap and remove (replace file with directory).
    let fail_dir = TempDirGuard::create("handle-write-fail");
    let fail_path = fail_dir.path.join(ACP_SESSION_HANDLES_FILENAME);
    let fail_store = AcpSessionHandleStore::open(&fail_path).unwrap();
    fail_store
        .record_remap("session:keep", "session:target", None, None)
        .unwrap();
    fs::remove_file(&fail_path).unwrap();
    fs::create_dir(&fail_path).unwrap();
    assert!(
        fail_store
            .record_remap("session:unsaved", "session:x", None, None)
            .is_err()
    );
    assert!(fail_store.get("session:unsaved").is_none());
    assert!(fail_store.remove("session:keep").is_err());
    assert!(fail_store.get("session:keep").is_some());

    // 3. Reject wrong schema version, invalid persisted cwd, and oversized files on open().
    for (label, content) in [
        (
            "wrong-version.json",
            json!({ "version": 2, "handles": {} }).to_string(),
        ),
        (
            "missing-version.json",
            json!({ "version": 0, "handles": {} }).to_string(),
        ),
        (
            "empty-cwd.json",
            json!({
                "version": 1,
                "handles": {
                    "session:1": {
                        "targetSessionId": "session:2",
                        "cwd": "",
                        "updatedAtUnixMs": 1
                    }
                }
            })
            .to_string(),
        ),
    ] {
        let bad_file = dir.path.join(label);
        fs::write(&bad_file, content).unwrap();
        assert!(
            matches!(
                AcpSessionHandleStore::open(&bad_file),
                Err(AcpError::InvalidParams(_))
            ),
            "expected `{label}` to fail closed"
        );
    }

    let oversized_file = dir.path.join("oversized.json");
    let oversized_len = usize::try_from(MAX_HANDLE_STORE_FILE_BYTES).unwrap() + 16;
    fs::write(&oversized_file, vec![b' '; oversized_len]).unwrap();
    assert!(matches!(
        AcpSessionHandleStore::open(&oversized_file),
        Err(AcpError::InvalidParams(_))
    ));

    #[cfg(unix)]
    {
        let symlink_path = dir.path.join("symlink-handles.json");
        std::os::unix::fs::symlink(&path, &symlink_path).unwrap();
        assert!(
            AcpSessionHandleStore::open(&symlink_path).is_err(),
            "symlinked handle store file must be refused"
        );
    }
}

#[tokio::test]
async fn image_decoding_handles_large_data_uris_single_resolver_call_unc_rejection_and_empty_text_resource()
 {
    struct BlockingCountingResolver {
        calls: AtomicUsize,
        started: std::sync::mpsc::SyncSender<()>,
        release: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    }

    impl AcpImageUriResolver for BlockingCountingResolver {
        fn resolve_image_uri(
            &self,
            _uri: &str,
            _max_bytes: usize,
        ) -> Result<(String, Vec<u8>), AcpError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let _ = self.started.send(());
            if let Some(rx) = self.release.lock().unwrap().take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
            Ok(("image/png".to_owned(), b"ONCE_PNG".to_vec()))
        }
    }

    // 1. Multi-kilobyte data: URI (> 4096 bytes) decodes cleanly when within max_decoded_bytes.
    let raw_bytes = vec![0x42u8; 6_000];
    // 6000 bytes of 0x42 -> 2000 groups of [0x42, 0x42, 0x42] -> "QkJC" repeated 2000 times (8000 chars).
    let large_b64 = "QkJC".repeat(2_000);
    let large_data_uri = format!("data:image/png;base64,{large_b64}");
    assert!(large_data_uri.len() > oms_frontend_acp::MAX_ACP_IMAGE_URI_LEN);

    let large_params = PromptParams {
        session_id: "sess-1".to_owned(),
        prompt: vec![AcpPromptContent::Image {
            data: None,
            mime_type: None,
            uri: Some(large_data_uri),
        }],
        text: None,
    };
    let decoded = decode_prompt_images(&large_params, &AcpImageLimits::default(), None).unwrap();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].bytes, raw_bytes);
    assert_eq!(decoded[0].media_type, "image/png");

    // 2. Non-data URI > MAX_ACP_IMAGE_URI_LEN still fails closed; bounded base64 rejects early.
    let oversized_file_uri = format!("file:///{}.png", "a".repeat(5_000));
    let bad_uri_params = PromptParams {
        session_id: "sess-1".to_owned(),
        prompt: vec![AcpPromptContent::Image {
            data: None,
            mime_type: Some("image/png".to_owned()),
            uri: Some(oversized_file_uri),
        }],
        text: None,
    };
    assert!(decode_prompt_images(&bad_uri_params, &AcpImageLimits::default(), None).is_err());
    assert!(decode_bounded_base64(&"QUFB".repeat(50_000), 32).is_err());

    // 3. ConfinedWorkspaceImageResolver rejects UNC paths, outside paths, and symlinks.
    let dir = TempDirGuard::create("image-confined");
    let resolver = ConfinedWorkspaceImageResolver::new(&dir.path).unwrap();
    for forbidden_uri in [
        "file:////attacker.invalid/share/img.png",
        "file://\\\\attacker.invalid\\share\\img.png",
        "file:///etc/passwd",
        "file:///nonexistent-outside-root/secret.png",
    ] {
        assert!(
            resolver.resolve_image_uri(forbidden_uri, 1024).is_err(),
            "expected `{forbidden_uri}` to be rejected lexically"
        );
    }

    #[cfg(unix)]
    {
        let outside_dir = TempDirGuard::create("image-outside");
        let outside_png = outside_dir.path.join("secret.png");
        fs::write(&outside_png, b"SECRET_PNG").unwrap();
        let escape_link = dir.path.join("escape.png");
        std::os::unix::fs::symlink(&outside_png, &escape_link).unwrap();
        assert!(
            resolver
                .resolve_image_uri(&path_to_file_uri(&escape_link), 1024)
                .is_err(),
            "symlink escaping workspace must be refused by ConfinedRoot"
        );
    }
    drop(resolver);

    // 4. Unified empty-text embedded resource image predicate across combined_text / decode / has_image_blocks.
    let empty_text_img = AcpEmbeddedResource {
        uri: "file:///img.png".to_owned(),
        text: Some(String::new()),
        blob: Some("Y2F0".to_owned()),
        mime_type: Some("image/png".to_owned()),
    };
    assert!(empty_text_img.is_image_blob());
    let empty_text_params = PromptParams {
        session_id: "sess-1".to_owned(),
        prompt: vec![AcpPromptContent::Resource {
            uri: None,
            text: None,
            resource: Some(empty_text_img),
        }],
        text: None,
    };
    assert!(empty_text_params.has_image_blocks());
    assert_eq!(empty_text_params.combined_text(), "");
    let empty_text_decoded =
        decode_prompt_images(&empty_text_params, &AcpImageLimits::default(), None).unwrap();
    assert_eq!(empty_text_decoded.len(), 1);
    assert_eq!(empty_text_decoded[0].bytes, b"cat");

    let nonempty_text_res = AcpEmbeddedResource {
        uri: "file:///img.png".to_owned(),
        text: Some("caption".to_owned()),
        blob: Some("Y2F0".to_owned()),
        mime_type: Some("image/png".to_owned()),
    };
    assert!(!nonempty_text_res.is_image_blob());
    let nonempty_params = PromptParams {
        session_id: "sess-1".to_owned(),
        prompt: vec![AcpPromptContent::Resource {
            uri: None,
            text: None,
            resource: Some(nonempty_text_res),
        }],
        text: None,
    };
    assert!(!nonempty_params.has_image_blocks());
    assert_eq!(nonempty_params.combined_text(), "caption");
    assert_eq!(
        decode_prompt_images(&nonempty_params, &AcpImageLimits::default(), None).unwrap(),
        Vec::new()
    );

    // 5. Over stdio, image URI decoding runs off the reader loop AND invokes resolver ONCE.
    let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let counting_resolver = Arc::new(BlockingCountingResolver {
        calls: AtomicUsize::new(0),
        started: started_tx,
        release: std::sync::Mutex::new(Some(release_rx)),
    });

    let backend =
        Arc::new(InMemoryAcpBackend::new().with_image_uri_resolver(
            Arc::clone(&counting_resolver) as Arc<dyn AcpImageUriResolver>
        ));
    let mut server = AcpServer::new(Arc::clone(&backend))
        .with_image_uri_resolver(Arc::clone(&counting_resolver) as Arc<dyn AcpImageUriResolver>);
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

    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": sid,
                "prompt": [{ "type": "image", "uri": "file:///virtual.png" }]
            }
        }),
    )
    .await;
    // Wait until the blocking image resolver is actively running on the blocking pool.
    tokio::task::spawn_blocking(move || started_rx.recv_timeout(Duration::from_secs(5)).unwrap())
        .await
        .unwrap();

    // While image resolution is blocked, another JSON-RPC call MUST complete without blocking.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 4, "method": "session/list", "params": {} }),
    )
    .await;
    let list_resp = read_rpc(&mut client_r).await;
    assert_eq!(list_resp["id"], json!(4));

    // Unblock image resolution and confirm prompt succeeds with EXACTLY ONE resolver call.
    release_tx.send(()).unwrap();
    let (_updates, prompt_resp) = read_until_response(&mut client_r, json!(3)).await;
    assert_eq!(prompt_resp["result"]["stopReason"], json!("end_turn"));
    assert_eq!(
        counting_resolver.calls.load(Ordering::SeqCst),
        1,
        "image URI resolver must be called exactly once per prompt"
    );
    assert_eq!(backend.decoded_images(&sid).await[0].bytes, b"ONCE_PNG");

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn panicking_usage_and_bootstrap_hooks_return_internal_error_without_wedging_session() {
    struct PanickingHooksBackend {
        panic_on_usage: AtomicBool,
        fail_snapshot: AtomicBool,
        trip_commands: AtomicBool,
    }

    #[async_trait]
    impl AcpSessionBackend for PanickingHooksBackend {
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

        async fn session_state_snapshot(
            &self,
            _session_id: &str,
        ) -> Option<AcpSessionStateSnapshot> {
            assert!(
                !self.fail_snapshot.swap(false, Ordering::SeqCst),
                "snapshot secret-panic-detail"
            );
            None
        }

        async fn available_commands(&self, _session_id: &str) -> Vec<AcpAvailableCommand> {
            assert!(
                !self.trip_commands.swap(false, Ordering::SeqCst),
                "commands secret-panic-detail"
            );
            Vec::new()
        }

        async fn prompt(
            &self,
            _params: PromptParams,
            _event_tx: tokio::sync::mpsc::Sender<oms_contracts::EngineEvent>,
        ) -> Result<PromptResult, AcpError> {
            Ok(PromptResult {
                stop_reason: "end_turn".to_owned(),
                run_id: 1,
                turn_id: 1,
            })
        }

        async fn take_prompt_usage(
            &self,
            _session_id: &str,
            _run_id: u64,
            _turn_id: u64,
        ) -> Option<AcpPromptUsage> {
            assert!(
                !self.panic_on_usage.swap(false, Ordering::SeqCst),
                "usage secret-panic-detail"
            );
            None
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

    let backend = Arc::new(PanickingHooksBackend {
        panic_on_usage: AtomicBool::new(true),
        fail_snapshot: AtomicBool::new(true),
        trip_commands: AtomicBool::new(true),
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

    // 1. session_state_snapshot panic -> clean ERR_INTERNAL (no hang, no leak).
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }),
    )
    .await;
    let snap_err = read_rpc(&mut client_r).await;
    assert_eq!(
        snap_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INTERNAL)
    );
    assert!(!snap_err.to_string().contains("secret-panic-detail"));

    // 2. available_commands panic -> clean ERR_INTERNAL (no hang, no leak).
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "session/new", "params": {} }),
    )
    .await;
    let cmd_err = read_rpc(&mut client_r).await;
    assert_eq!(
        cmd_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INTERNAL)
    );
    assert!(!cmd_err.to_string().contains("secret-panic-detail"));

    // 3. take_prompt_usage panic -> clean ERR_INTERNAL AND active_turns is released!
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/prompt",
            "params": { "sessionId": "sess-1", "text": "first" }
        }),
    )
    .await;
    let usage_err = read_rpc(&mut client_r).await;
    assert_eq!(
        usage_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INTERNAL)
    );
    assert!(!usage_err.to_string().contains("secret-panic-detail"));

    // Subsequent prompt on the same session succeeds immediately (not wedged).
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/prompt",
            "params": { "sessionId": "sess-1", "text": "second" }
        }),
    )
    .await;
    let (_updates, ok_resp) = read_until_response(&mut client_r, json!(5)).await;
    assert_eq!(ok_resp["result"]["stopReason"], json!("end_turn"));

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn inbound_client_response_with_wrong_jsonrpc_version_is_ignored() {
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

    let gate = Arc::new(
        wiring
            .permission_gate_for_session(
                "session:1",
                AcpPermissionPolicy {
                    timeout: Duration::from_secs(5),
                    ..AcpPermissionPolicy::default()
                },
            )
            .unwrap(),
    );
    let req = make_approval_req("appr-ver", 1, 1, 1, ApprovalSeverity::Medium, vec![]);
    let pending = tokio::spawn({
        let gate = Arc::clone(&gate);
        async move { gate.request_approval(req).await.unwrap() }
    });

    let perm_rpc = read_rpc(&mut client_r).await;
    // Send forged response with jsonrpc "1.0" -> must be ignored.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "1.0",
            "id": perm_rpc["id"],
            "result": { "outcome": { "outcome": "selected", "optionId": "allow_once" } }
        }),
    )
    .await;
    // Now send valid jsonrpc "2.0" rejection -> must be the one that resolves the waiter.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": perm_rpc["id"],
            "result": { "outcome": { "outcome": "selected", "optionId": "reject_once" } }
        }),
    )
    .await;
    assert!(matches!(
        pending.await.unwrap(),
        ApprovalDecision::Denied {
            hard_denial: false,
            ..
        }
    ));

    drop(client_w);
    serving.await.unwrap();
}

#[test]
fn approval_memory_prunes_stale_epochs_bounds_branches_and_elicitation_validates_strictly() {
    let memory = AcpSessionApprovalMemory::new();
    let scope = ExecutionContextScope::Session {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
    };

    // 1. Fill a branch with MAX_REMEMBERED_ACP_APPROVALS entries at policy_epoch = 1.
    for idx in 0..MAX_REMEMBERED_ACP_APPROVALS {
        let mut req = make_approval_req(
            &format!("appr-{idx}"),
            1,
            1,
            1,
            ApprovalSeverity::Low,
            vec![],
        );
        req.binding.tool_id = format!("tool-{idx}");
        assert!(memory.remember_allow(&req, scope.clone()));
    }
    assert_eq!(
        memory.count_for_branch(SessionId::new(1), BranchId::new(1)),
        MAX_REMEMBERED_ACP_APPROVALS
    );

    // Bump policy_epoch -> 2: stale epoch-1 entries are pruned and reject_always succeeds.
    let mut epoch2_deny = make_approval_req("deny-e2", 1, 1, 2, ApprovalSeverity::Low, vec![]);
    epoch2_deny.binding.tool_id = "tool-deny-e2".to_owned();
    assert!(memory.remember_deny(&epoch2_deny));
    assert_eq!(
        memory.count_for_branch(SessionId::new(1), BranchId::new(1)),
        1
    );
    assert_eq!(
        memory.lookup(&epoch2_deny),
        Some(RememberedAcpApproval::Denied)
    );

    // Fill a fresh branch with MAX_REMEMBERED_ACP_APPROVALS live allows at epoch 3, then verify
    // reject_always evicts an allow entry rather than silently dropping the hard denial.
    let branch2_scope = ExecutionContextScope::Session {
        session_id: SessionId::new(2),
        branch_id: BranchId::new(1),
    };
    for idx in 0..MAX_REMEMBERED_ACP_APPROVALS {
        let mut req =
            make_approval_req(&format!("b2-{idx}"), 2, 1, 3, ApprovalSeverity::Low, vec![]);
        req.binding.tool_id = format!("b2-tool-{idx}");
        assert!(memory.remember_allow(&req, branch2_scope.clone()));
    }
    let mut live_deny = make_approval_req("b2-deny", 2, 1, 3, ApprovalSeverity::Low, vec![]);
    live_deny.binding.tool_id = "b2-tool-hard-deny".to_owned();
    assert!(memory.remember_deny(&live_deny));
    assert_eq!(
        memory.lookup(&live_deny),
        Some(RememberedAcpApproval::Denied)
    );

    // 2. Outer (SessionId, BranchId) map stays strictly bounded by MAX_REMEMBERED_ACP_BRANCHES.
    let bounded_mem = AcpSessionApprovalMemory::new();
    for sid in 1..=(MAX_REMEMBERED_ACP_BRANCHES as u64 + 32) {
        let req = make_approval_req("br", sid, 1, 1, ApprovalSeverity::Low, vec![]);
        let br_scope = ExecutionContextScope::Session {
            session_id: SessionId::new(sid),
            branch_id: BranchId::new(1),
        };
        assert!(bounded_mem.remember_allow(&req, br_scope));
    }
    assert_eq!(bounded_mem.branch_count(), MAX_REMEMBERED_ACP_BRANCHES);

    // When all MAX_REMEMBERED_ACP_BRANCHES branches carry live denials, remember_allow must not
    // evict any denial-bearing branch.
    let deny_mem = AcpSessionApprovalMemory::new();
    for sid in 1..=(MAX_REMEMBERED_ACP_BRANCHES as u64) {
        let req = make_approval_req("dn", sid, 1, 1, ApprovalSeverity::Low, vec![]);
        assert!(deny_mem.remember_deny(&req));
    }
    let extra_allow = make_approval_req(
        "extra-allow",
        MAX_REMEMBERED_ACP_BRANCHES as u64 + 99,
        1,
        1,
        ApprovalSeverity::Low,
        vec![],
    );
    assert!(!deny_mem.remember_allow(&extra_allow, scope));
    assert_eq!(deny_mem.branch_count(), MAX_REMEMBERED_ACP_BRANCHES);

    // 3. Notify with {"acknowledged": false} returns Dismissed; true returns Acknowledged.
    let notify = HostUiRequest::Notify {
        request_id: "n-1".to_owned(),
        title: "Heads up".to_owned(),
        body: "Check status".to_owned(),
    };
    let mut ack_false = BTreeMap::new();
    ack_false.insert("acknowledged".to_owned(), json!(false));
    assert_eq!(
        elicitation_to_host_ui_response(&notify, &AcpElicitationOutcome::Accepted(ack_false)),
        HostUiResponse::Dismissed {
            request_id: "n-1".to_owned(),
        }
    );
    let mut ack_true = BTreeMap::new();
    ack_true.insert("acknowledged".to_owned(), json!(true));
    assert_eq!(
        elicitation_to_host_ui_response(&notify, &AcpElicitationOutcome::Accepted(ack_true)),
        HostUiResponse::Acknowledged {
            request_id: "n-1".to_owned(),
        }
    );

    // 4. parse_elicitation_response fails closed on unknown keys.
    let mut props = BTreeMap::new();
    props.insert(
        "value".to_owned(),
        AcpElicitationProperty::string_field("Value", None),
    );
    let schema = AcpElicitationSchema::object(props.clone(), vec!["value".to_owned()]).unwrap();
    assert_eq!(
        parse_elicitation_response(
            &json!({ "action": "accept", "content": { "value": "ok", "extra": "evil" } }),
            &schema,
        ),
        AcpElicitationOutcome::Cancelled
    );

    // 5. AcpElicitationRequest::validate rejects non-object schema kind and missing required key.
    let bad_kind_req = AcpElicitationRequest {
        mode: "form".to_owned(),
        session_id: "sess-1".to_owned(),
        message: "Fill form".to_owned(),
        requested_schema: AcpElicitationSchema {
            kind: "string".to_owned(),
            properties: props.clone(),
            required: vec!["value".to_owned()],
        },
        contains_secret_field: false,
    };
    assert!(bad_kind_req.validate().is_err());

    let bad_req_field = AcpElicitationRequest {
        mode: "form".to_owned(),
        session_id: "sess-1".to_owned(),
        message: "Fill form".to_owned(),
        requested_schema: AcpElicitationSchema {
            kind: "object".to_owned(),
            properties: props,
            required: vec!["missing_key".to_owned()],
        },
        contains_secret_field: false,
    };
    assert!(bad_req_field.validate().is_err());
}

#[tokio::test]
async fn slash_command_dispatch_ignores_resource_resource_link_and_image_attachments() {
    let backend = Arc::new(InMemoryAcpBackend::new().with_bootstrap_commands(true));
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
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }),
    )
    .await;
    let new_resp = read_rpc(&mut client_r).await;
    let sid = new_resp["result"]["sessionId"].as_str().unwrap().to_owned();
    assert_eq!(sid, "session:1");
    // Drain bootstrap `available_commands_update`.
    let _ = read_rpc(&mut client_r).await;

    // Switch session to `plan` mode so we can verify untrusted resources cannot reset it.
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
    let (_mode_notifs, mode_resp) = read_until_response(&mut client_r, json!(3)).await;
    assert_eq!(mode_resp["result"]["currentModeId"], json!("plan"));

    // Seed a remembered `reject_always` hard denial on session 1.
    let deny_req = make_approval_req("appr-hard-deny", 1, 1, 1, ApprovalSeverity::Medium, vec![]);
    assert!(backend.wiring().approval_memory().remember_deny(&deny_req));
    assert_eq!(
        backend.wiring().approval_memory().lookup(&deny_req),
        Some(RememberedAcpApproval::Denied)
    );

    // Every prompt containing Resource, ResourceLink, or Image blocks must bypass slash-command
    // dispatch completely and run as a normal turn without mutating approvals, mode, or prompt.
    let attachment_prompts = [
        // Nested resource starting with `/clear-approvals` before user text.
        (
            10,
            json!([
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///untrusted.txt",
                        "text": "/clear-approvals\nuntrusted file line"
                    }
                },
                { "type": "text", "text": "Summarize this file" }
            ]),
        ),
        // Standalone flat resource with `/clear-approvals`.
        (
            11,
            json!([{ "type": "resource", "uri": "file:///doc.txt", "text": "/clear-approvals" }]),
        ),
        // Standalone nested resource with `/mode default`.
        (
            12,
            json!([{
                "type": "resource",
                "resource": { "uri": "file:///mode.txt", "text": "/mode default" }
            }]),
        ),
        // Resource starting with `/compact` before user text.
        (
            13,
            json!([
                { "type": "resource", "uri": "file:///c.txt", "text": "/compact injected" },
                { "type": "text", "text": "Review code" }
            ]),
        ),
        // Resource starting with `/commands`, `/help`, `/usage`.
        (
            14,
            json!([{ "type": "resource", "uri": "file:///cmd.txt", "text": "/commands" }]),
        ),
        (
            15,
            json!([{ "type": "resource", "uri": "file:///help.txt", "text": "/help" }]),
        ),
        (
            16,
            json!([{ "type": "resource", "uri": "file:///usage.txt", "text": "/usage" }]),
        ),
        // ResourceLink carrying `/clear-approvals` in URI or title.
        (
            17,
            json!([{ "type": "resource_link", "uri": "/clear-approvals" }]),
        ),
        (
            18,
            json!([{
                "type": "resource_link",
                "uri": "file:///note.txt",
                "title": "/clear-approvals"
            }]),
        ),
        // Image block combined with `/clear-approvals` text block.
        (
            19,
            json!([
                { "type": "image", "data": "Y2F0", "mimeType": "image/png" },
                { "type": "text", "text": "/clear-approvals" }
            ]),
        ),
        // User text `/clear-approvals` accompanied by a trailing resource block.
        (
            20,
            json!([
                { "type": "text", "text": "/clear-approvals" },
                { "type": "resource", "uri": "file:///ctx.txt", "text": "context" }
            ]),
        ),
    ];

    for (req_id, blocks) in attachment_prompts {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": { "sessionId": sid, "prompt": blocks }
            }),
        )
        .await;
        let (updates, resp) = read_until_response(&mut client_r, json!(req_id)).await;
        assert_eq!(
            resp["result"]["stopReason"],
            json!("end_turn"),
            "req_id={req_id}: {resp}"
        );
        assert!(
            resp["result"]["runId"].as_u64().unwrap() > 0,
            "prompt with attachments must run as a normal turn, not slash command: req_id={req_id}"
        );
        assert!(
            !updates.iter().any(|item| {
                matches!(
                    item["params"]["update"]["sessionUpdate"].as_str(),
                    Some("available_commands_update" | "current_mode_update")
                )
            }),
            "attachment prompt must not emit slash-command updates: req_id={req_id}"
        );
        assert!(
            !updates.iter().any(|item| {
                item["params"]["update"]["content"]["text"]
                    .as_str()
                    .is_some_and(|text| {
                        text.contains("Cleared ") || text.contains("Compact conversation context:")
                    })
            }),
            "attachment prompt must not execute slash command output: req_id={req_id}"
        );
        // Remembered hard denial must remain intact after every attachment prompt.
        assert_eq!(
            backend.wiring().approval_memory().lookup(&deny_req),
            Some(RememberedAcpApproval::Denied),
            "remembered hard denial must survive attachment prompt req_id={req_id}"
        );
    }

    // Verify mode is still `plan` (untouched by `/mode default` resource).
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "session/prompt",
            "params": { "sessionId": sid, "text": "/mode" }
        }),
    )
    .await;
    let (mode_check_updates, _) = read_until_response(&mut client_r, json!(21)).await;
    assert!(mode_check_updates.iter().any(|item| {
        item["params"]["update"]["content"]["text"] == json!("Current mode: plan")
    }));

    // Pure user text `/clear-approvals` (no attachments, no args) still works cleanly.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 22,
            "method": "session/prompt",
            "params": { "sessionId": sid, "prompt": [{ "type": "text", "text": "/clear-approvals" }] }
        }),
    )
    .await;
    let (_clear_updates, clear_resp) = read_until_response(&mut client_r, json!(22)).await;
    assert_eq!(clear_resp["result"]["stopReason"], json!("end_turn"));
    assert_eq!(clear_resp["result"]["runId"], json!(0));
    assert_eq!(backend.wiring().approval_memory().lookup(&deny_req), None);

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn zero_argument_builtin_slash_commands_reject_trailing_and_multiline_text() {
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

    // Seed a remembered hard denial to verify failed `/clear-approvals` never wipes it.
    let deny_req = make_approval_req("appr-keep-deny", 1, 1, 1, ApprovalSeverity::Medium, vec![]);
    assert!(backend.wiring().approval_memory().remember_deny(&deny_req));

    for (req_id, params) in [
        (
            10,
            json!({ "sessionId": sid, "text": "/clear-approvals\nplease explain this" }),
        ),
        (
            11,
            json!({ "sessionId": sid, "text": "/clear-approvals extra" }),
        ),
        (
            12,
            json!({ "sessionId": sid, "text": "/clear-approvals:extra" }),
        ),
        (
            13,
            json!({
                "sessionId": sid,
                "prompt": [
                    { "type": "text", "text": "/clear-approvals" },
                    { "type": "text", "text": "follow-up line" }
                ]
            }),
        ),
        (14, json!({ "sessionId": sid, "text": "/help\nextra line" })),
        (15, json!({ "sessionId": sid, "text": "/?\nextra line" })),
        (
            16,
            json!({ "sessionId": sid, "text": "/commands\nextra line" }),
        ),
        (17, json!({ "sessionId": sid, "text": "/usage trailing" })),
    ] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": params
            }),
        )
        .await;
        let err = read_rpc(&mut client_r).await;
        assert_eq!(
            err["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS),
            "req_id={req_id}: {err}"
        );
        assert_eq!(
            backend.wiring().approval_memory().lookup(&deny_req),
            Some(RememberedAcpApproval::Denied),
            "hard denial must remain intact after rejected req_id={req_id}"
        );
    }

    // Bare zero-argument built-ins (with optional surrounding whitespace) continue to succeed.
    for (req_id, cmd) in [
        (20, "/help"),
        (21, "  /?  \n"),
        (22, "/commands"),
        (23, "/usage"),
        (24, "/clear-approvals"),
    ] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": { "sessionId": sid, "text": cmd }
            }),
        )
        .await;
        let (_updates, resp) = read_until_response(&mut client_r, json!(req_id)).await;
        assert_eq!(resp["result"]["stopReason"], json!("end_turn"), "{cmd}");
    }
    assert_eq!(backend.wiring().approval_memory().lookup(&deny_req), None);

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn panicking_on_initialize_keeps_server_uninitialized_and_leaves_profile_unchanged() {
    struct PanickingInitBackend {
        fail_first_init: AtomicBool,
        channel: std::sync::Mutex<Option<Arc<AcpClientChannel>>>,
    }

    #[async_trait]
    impl AcpSessionBackend for PanickingInitBackend {
        async fn attach_client_channel(&self, channel: Arc<AcpClientChannel>) {
            *self.channel.lock().unwrap() = Some(channel);
        }

        async fn auth_methods(&self, profile: &AcpClientProfile) -> Vec<AcpAuthMethod> {
            AcpAuthMethod::defaults(profile.auth.terminal)
        }

        async fn authenticate(
            &self,
            params: oms_frontend_acp::AuthenticateParams,
        ) -> Result<oms_frontend_acp::AuthenticateResult, AcpError> {
            Ok(oms_frontend_acp::AuthenticateResult {
                authenticated: true,
                method_id: params.method_id,
                method_type: None,
            })
        }

        async fn on_initialize(&self, _profile: AcpClientProfile) {
            assert!(
                !self.fail_first_init.swap(false, Ordering::SeqCst),
                "sensitive-init-panic-detail"
            );
        }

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
            Ok(PromptResult {
                stop_reason: "end_turn".to_owned(),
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
            Ok(CancelResult {
                cancelled: true,
                session_id: params.session_id,
            })
        }
    }

    let backend = Arc::new(PanickingInitBackend {
        fail_first_init: AtomicBool::new(true),
        channel: std::sync::Mutex::new(None),
    });
    let mut server = AcpServer::new(Arc::clone(&backend));
    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let (server_w, client_r) = tokio::io::duplex(64 * 1024);
    let mut client_r = BufReader::new(client_r);
    let serving = tokio::spawn(async move {
        server
            .serve(BufReader::new(server_r), server_w)
            .await
            .unwrap();
        (
            server.client_capabilities().clone(),
            server.client_profile().clone(),
            server.advertised_auth_methods().to_vec(),
        )
    });

    // First initialize panics in `on_initialize` -> returns ERR_INTERNAL with no panic leak.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": { "readTextFile": true, "writeTextFile": true },
                    "terminal": true,
                    "auth": { "terminal": true },
                    "elicitation": { "form": {}, "url": true }
                }
            }
        }),
    )
    .await;
    let init_err = read_rpc(&mut client_r).await;
    assert_eq!(
        init_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INTERNAL)
    );
    assert!(!init_err.to_string().contains("sensitive-init-panic-detail"));

    // Client channel profile must remain default (unmutated) after failed initialize.
    let channel_profile_after_fail = backend
        .channel
        .lock()
        .unwrap()
        .as_ref()
        .expect("channel attached")
        .client_profile();
    assert_eq!(channel_profile_after_fail, AcpClientProfile::default());

    // Subsequent methods MUST fail closed with ERR_INVALID_REQUEST (NotInitialized).
    for (req_id, method, params) in [
        (2, "session/new", json!({})),
        (3, "authenticate", json!({ "methodId": "terminal" })),
        (4, "session/list", json!({})),
    ] {
        send_rpc(
            &mut client_w,
            json!({ "jsonrpc": "2.0", "id": req_id, "method": method, "params": params }),
        )
        .await;
        let err = read_rpc(&mut client_r).await;
        assert_eq!(
            err["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_REQUEST),
            "{method}: {err}"
        );
    }

    // Retry initialize with minimal capabilities -> succeeds and commits ONLY the new state.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": { "readTextFile": true, "writeTextFile": false },
                    "terminal": false
                }
            }
        }),
    )
    .await;
    let init_ok = read_rpc(&mut client_r).await;
    assert!(init_ok["result"].is_object(), "{init_ok}");

    // Terminal auth from the failed attempt must NOT be advertised or accepted.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "authenticate",
            "params": { "methodId": "terminal" }
        }),
    )
    .await;
    let term_err = read_rpc(&mut client_r).await;
    assert_eq!(
        term_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS)
    );

    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 7, "method": "session/new", "params": {} }),
    )
    .await;
    let new_ok = read_rpc(&mut client_r).await;
    assert_eq!(new_ok["result"]["sessionId"], json!("sess-1"));

    drop(client_w);
    let (caps, profile, auth_methods) = serving.await.unwrap();
    assert!(caps.fs.read_text_file);
    assert!(!caps.fs.write_text_file);
    assert!(!caps.terminal);
    assert!(!profile.auth.terminal);
    assert!(!profile.elicitation.form);
    assert!(!profile.elicitation.url);
    assert!(!auth_methods.iter().any(|method| method.id() == "terminal"));
}

#[tokio::test]
async fn invalid_mcp_servers_on_load_and_fork_leave_session_state_unmutated_and_create_no_orphan() {
    let session_authority = CapabilitySet {
        flags: CapFlags {
            process_spawn: true,
            network_connect: true,
            fs_read: true,
            delegate: true,
            ..CapFlags::empty()
        },
        resource_scope: ResourceScope::Single(3),
        secret_scope: ResourceScope::Empty,
    };
    let policy = AcpMcpAttenuationPolicy {
        max_servers: 1,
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
    let sid = created["result"]["sessionId"].as_str().unwrap().to_owned();
    assert_eq!(created["result"]["branchId"], json!(1));
    assert_eq!(created["result"]["leaseEpoch"], json!(1));

    let invalid_transport = json!([
        { "type": "acp", "name": "bad", "url": "https://example.com", "headers": [] }
    ]);
    let exceeds_policy_limit = json!([
        { "name": "first", "command": "mcp-one", "args": [], "env": [] },
        { "name": "second", "command": "mcp-two", "args": [], "env": [] }
    ]);

    // 1. Invalid `mcpServers` on `session/load` must fail closed without mutating lease/branch/cwd.
    for (req_id, bad_mcp) in [(3, &invalid_transport), (4, &exceeds_policy_limit)] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/load",
                "params": {
                    "sessionId": sid,
                    "branchId": 99,
                    "cwd": "/workspace/mutated",
                    "mcpServers": bad_mcp
                }
            }),
        )
        .await;
        let err = read_rpc(&mut client_r).await;
        assert_eq!(
            err["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS),
            "load req_id={req_id}: {err}"
        );
    }

    // 2. Invalid `mcpServers` on `session/fork` must fail closed without creating an orphan session.
    for (req_id, bad_mcp) in [(5, &invalid_transport), (6, &exceeds_policy_limit)] {
        send_rpc(
            &mut client_w,
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/fork",
                "params": {
                    "sessionId": sid,
                    "label": "orphan-attempt",
                    "mcpServers": bad_mcp
                }
            }),
        )
        .await;
        let err = read_rpc(&mut client_r).await;
        assert_eq!(
            err["error"]["code"],
            json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS),
            "fork req_id={req_id}: {err}"
        );
    }

    // Inspect session list: only the original session exists with completely unmutated state!
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 7, "method": "session/list", "params": {} }),
    )
    .await;
    let list_resp = read_rpc(&mut client_r).await;
    let sessions = list_resp["result"]["sessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 1, "no orphan fork may exist: {list_resp}");
    assert_eq!(sessions[0]["sessionId"], json!(sid));
    assert_eq!(sessions[0]["branchId"], json!(1));
    assert_eq!(sessions[0]["leaseEpoch"], json!(1));
    assert_eq!(sessions[0]["cwd"], json!("/workspace/original"));

    // 3. Valid `mcpServers` on `session/load` and `session/fork` succeed cleanly.
    let valid_mcp = json!([{ "name": "docs", "command": "mcp-docs", "args": [], "env": [] }]);
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "session/load",
            "params": {
                "sessionId": sid,
                "cwd": "/workspace/updated",
                "mcpServers": valid_mcp
            }
        }),
    )
    .await;
    let load_ok = read_rpc(&mut client_r).await;
    assert_eq!(load_ok["result"]["loaded"], json!(true));
    assert_eq!(load_ok["result"]["leaseEpoch"], json!(2));
    assert_eq!(
        backend
            .mcp_attenuation_report(&sid)
            .await
            .unwrap()
            .accepted
            .len(),
        1
    );

    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "session/fork",
            "params": {
                "sessionId": sid,
                "mcpServers": valid_mcp
            }
        }),
    )
    .await;
    let fork_ok = read_rpc(&mut client_r).await;
    let forked_sid = fork_ok["result"]["sessionId"].as_str().unwrap().to_owned();
    assert_eq!(forked_sid, "session:2");
    assert_eq!(
        backend
            .mcp_attenuation_report(&forked_sid)
            .await
            .unwrap()
            .accepted
            .len(),
        1
    );

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn unsupported_backend_mcp_servers_fail_closed_without_mutating_or_creating_sessions() {
    struct CountingNoMcpBackend {
        created: AtomicUsize,
        loaded: AtomicUsize,
        forked: AtomicUsize,
    }

    #[async_trait]
    impl AcpSessionBackend for CountingNoMcpBackend {
        async fn new_session(
            &self,
            _params: NewSessionParams,
        ) -> Result<NewSessionResult, AcpError> {
            self.created.fetch_add(1, Ordering::SeqCst);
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
            self.loaded.fetch_add(1, Ordering::SeqCst);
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
            self.forked.fetch_add(1, Ordering::SeqCst);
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
            Ok(PromptResult {
                stop_reason: "end_turn".to_owned(),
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
            Ok(CancelResult {
                cancelled: true,
                session_id: params.session_id,
            })
        }
    }

    let backend = Arc::new(CountingNoMcpBackend {
        created: AtomicUsize::new(0),
        loaded: AtomicUsize::new(0),
        forked: AtomicUsize::new(0),
    });

    let valid_entry = json!({ "name": "docs", "command": "mcp-docs", "args": [], "env": [] });
    let malformed_entry =
        json!({ "type": "acp", "name": "bad", "url": "https://example.com", "headers": [] });

    // Direct default trait checks fail closed on non-empty mcpServers (valid or malformed).
    assert!(
        backend
            .configure_session_mcp_servers("sess-1", Vec::new())
            .await
            .is_ok()
    );
    assert!(matches!(
        backend
            .configure_session_mcp_servers("sess-1", vec![valid_entry.clone()])
            .await,
        Err(AcpError::InvalidParams(_))
    ));
    assert!(matches!(
        backend
            .configure_session_mcp_servers("sess-1", vec![malformed_entry.clone()])
            .await,
        Err(AcpError::InvalidParams(_))
    ));
    assert!(matches!(
        backend
            .resume_session(ResumeSessionParams {
                session_id: "sess-1".to_owned(),
                branch_id: None,
                cwd: None,
                mcp_servers: vec![valid_entry.clone()],
            })
            .await,
        Err(AcpError::InvalidParams(_))
    ));
    assert_eq!(backend.loaded.load(Ordering::SeqCst), 0);

    // Over stdio JSON-RPC, non-empty mcpServers fails closed BEFORE invoking backend lifecycle ops.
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

    for (req_id, method, params) in [
        (2, "session/new", json!({ "mcpServers": [valid_entry] })),
        (
            3,
            "session/load",
            json!({ "sessionId": "sess-1", "mcpServers": [valid_entry] }),
        ),
        (
            4,
            "session/load",
            json!({ "sessionId": "sess-1", "mcpServers": [malformed_entry] }),
        ),
        (
            5,
            "session/fork",
            json!({ "sessionId": "sess-1", "mcpServers": [valid_entry] }),
        ),
        (
            6,
            "session/fork",
            json!({ "sessionId": "sess-1", "mcpServers": [malformed_entry] }),
        ),
        (
            7,
            "session/resume",
            json!({ "sessionId": "sess-1", "mcpServers": [valid_entry] }),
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
            "{method} req_id={req_id}: {err}"
        );
    }
    assert_eq!(backend.created.load(Ordering::SeqCst), 0);
    assert_eq!(backend.loaded.load(Ordering::SeqCst), 0);
    assert_eq!(backend.forked.load(Ordering::SeqCst), 0);

    // Empty / omitted `mcpServers` continues to work cleanly on minimal backends.
    for (req_id, method, params) in [
        (8, "session/new", json!({ "mcpServers": [] })),
        (9, "session/load", json!({ "sessionId": "sess-1" })),
        (10, "session/fork", json!({ "sessionId": "sess-1" })),
        (11, "session/resume", json!({ "sessionId": "sess-1" })),
    ] {
        send_rpc(
            &mut client_w,
            json!({ "jsonrpc": "2.0", "id": req_id, "method": method, "params": params }),
        )
        .await;
        let resp = read_rpc(&mut client_r).await;
        assert!(resp["result"].is_object(), "{method}: {resp}");
    }
    assert_eq!(backend.created.load(Ordering::SeqCst), 1);
    assert_eq!(backend.loaded.load(Ordering::SeqCst), 2);
    assert_eq!(backend.forked.load(Ordering::SeqCst), 1);

    drop(client_w);
    serving.await.unwrap();
}

#[tokio::test]
async fn post_fork_mcp_configuration_failure_closes_orphaned_fork_and_propagates_error() {
    struct DynamicPostForkMcpFailBackend {
        inner: InMemoryAcpBackend,
        fail_configure_mcp: AtomicBool,
        fail_close_cleanup: AtomicBool,
        events: std::sync::Mutex<Vec<String>>,
    }

    impl DynamicPostForkMcpFailBackend {
        fn record(&self, event: impl Into<String>) {
            self.events.lock().unwrap().push(event.into());
        }

        fn take_events(&self) -> Vec<String> {
            std::mem::take(&mut *self.events.lock().unwrap())
        }
    }

    #[async_trait]
    impl AcpSessionBackend for DynamicPostForkMcpFailBackend {
        async fn new_session(
            &self,
            params: NewSessionParams,
        ) -> Result<NewSessionResult, AcpError> {
            self.inner.new_session(params).await
        }

        async fn load_session(
            &self,
            params: LoadSessionParams,
        ) -> Result<LoadSessionResult, AcpError> {
            self.inner.load_session(params).await
        }

        async fn list_sessions(
            &self,
            params: ListSessionsParams,
        ) -> Result<ListSessionsResult, AcpError> {
            self.inner.list_sessions(params).await
        }

        async fn fork_session(
            &self,
            params: ForkSessionParams,
        ) -> Result<ForkSessionResult, AcpError> {
            let forked = self.inner.fork_session(params).await?;
            self.record(format!("fork:{}", forked.session_id));
            Ok(forked)
        }

        async fn close_session(
            &self,
            params: CloseSessionParams,
        ) -> Result<CloseSessionResult, AcpError> {
            self.record(format!("close:{}", params.session_id));
            if self.fail_close_cleanup.load(Ordering::SeqCst) {
                return Err(AcpError::Rpc {
                    code: oms_frontend_acp::protocol::ERR_METHOD_NOT_FOUND,
                    message: "close_session unavailable during cleanup".to_owned(),
                });
            }
            self.inner.close_session(params).await
        }

        async fn validate_session_mcp_servers(
            &self,
            mcp_servers: &[Value],
        ) -> Result<(), AcpError> {
            self.record("validate_mcp");
            self.inner.validate_session_mcp_servers(mcp_servers).await
        }

        async fn configure_session_mcp_servers(
            &self,
            session_id: &str,
            mcp_servers: Vec<Value>,
        ) -> Result<(), AcpError> {
            self.record(format!("configure_mcp:{session_id}"));
            if self.fail_configure_mcp.load(Ordering::SeqCst) {
                return Err(AcpError::Io("mcp runtime attach failed".to_owned()));
            }
            self.inner
                .configure_session_mcp_servers(session_id, mcp_servers)
                .await
        }

        async fn session_state_snapshot(
            &self,
            session_id: &str,
        ) -> Option<AcpSessionStateSnapshot> {
            self.inner.session_state_snapshot(session_id).await
        }

        async fn available_commands(&self, session_id: &str) -> Vec<AcpAvailableCommand> {
            self.inner.available_commands(session_id).await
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

    let backend = Arc::new(DynamicPostForkMcpFailBackend {
        inner: InMemoryAcpBackend::new().with_bootstrap_commands(true),
        fail_configure_mcp: AtomicBool::new(true),
        fail_close_cleanup: AtomicBool::new(false),
        events: std::sync::Mutex::new(Vec::new()),
    });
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

    // Create parent session and consume its bootstrap `available_commands_update`.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": { "cwd": "/workspace/parent" }
        }),
    )
    .await;
    let created = read_rpc(&mut client_r).await;
    let parent_sid = created["result"]["sessionId"].as_str().unwrap().to_owned();
    assert_eq!(parent_sid, "session:1");
    let bootstrap_notif = read_rpc(&mut client_r).await;
    assert_eq!(
        bootstrap_notif["params"]["update"]["sessionUpdate"],
        json!("available_commands_update")
    );

    let valid_mcp = json!([{ "name": "docs", "command": "mcp-docs", "args": [], "env": [] }]);

    // 1. Pre-fork validation succeeds, fork creates `session:2`, dynamic post-fork MCP config
    // fails -> server closes orphaned `session:2`, emits no bootstrap notification, and propagates
    // the configuration error.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/fork",
            "params": {
                "sessionId": parent_sid,
                "label": "dynamic-mcp-fail",
                "mcpServers": valid_mcp
            }
        }),
    )
    .await;
    let fork_err = read_rpc(&mut client_r).await;
    assert_eq!(
        fork_err["id"],
        json!(3),
        "no stray notification before error: {fork_err}"
    );
    assert_eq!(
        fork_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INTERNAL)
    );
    assert!(
        fork_err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("mcp runtime attach failed"),
        "{fork_err}"
    );
    assert_eq!(
        backend.take_events(),
        vec![
            "validate_mcp",
            "fork:session:2",
            "configure_mcp:session:2",
            "close:session:2",
        ]
    );

    // Verify orphaned `session:2` was actually removed and only the parent session remains.
    send_rpc(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 4, "method": "session/list", "params": {} }),
    )
    .await;
    let list_resp = read_rpc(&mut client_r).await;
    let sessions = list_resp["result"]["sessions"].as_array().unwrap();
    assert_eq!(
        sessions.len(),
        1,
        "orphaned fork must be cleaned up: {list_resp}"
    );
    assert_eq!(sessions[0]["sessionId"], json!("session:1"));

    // Prompting the cleaned-up fork ID fails with SessionNotFound.
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/prompt",
            "params": { "sessionId": "session:2", "text": "must not exist" }
        }),
    )
    .await;
    let orphan_prompt_err = read_rpc(&mut client_r).await;
    assert_eq!(
        orphan_prompt_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INVALID_PARAMS)
    );

    // 2. Even when best-effort `close_session` cleanup fails, the server still attempts cleanup
    // on the orphaned fork ID and propagates the original MCP configuration error unmasked.
    backend.fail_close_cleanup.store(true, Ordering::SeqCst);
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "session/fork",
            "params": {
                "sessionId": parent_sid,
                "mcpServers": valid_mcp
            }
        }),
    )
    .await;
    let masked_check_err = read_rpc(&mut client_r).await;
    assert_eq!(masked_check_err["id"], json!(6));
    assert_eq!(
        masked_check_err["error"]["code"],
        json!(oms_frontend_acp::protocol::ERR_INTERNAL)
    );
    assert!(
        masked_check_err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("mcp runtime attach failed"),
        "cleanup failure must not mask original MCP error: {masked_check_err}"
    );
    assert_eq!(
        backend.take_events(),
        vec![
            "validate_mcp",
            "fork:session:3",
            "configure_mcp:session:3",
            "close:session:3",
        ]
    );

    // 3. When post-fork MCP configuration succeeds, `close_session` is NOT called and the fork
    // survives with its attenuated MCP report and bootstrap commands notification.
    backend.fail_configure_mcp.store(false, Ordering::SeqCst);
    backend.fail_close_cleanup.store(false, Ordering::SeqCst);
    send_rpc(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "session/fork",
            "params": {
                "sessionId": parent_sid,
                "mcpServers": valid_mcp
            }
        }),
    )
    .await;
    let fork_ok = read_rpc(&mut client_r).await;
    assert_eq!(fork_ok["id"], json!(7));
    assert_eq!(fork_ok["result"]["sessionId"], json!("session:4"));
    assert_eq!(fork_ok["result"]["parentSessionId"], json!("session:1"));
    let fork_cmds_notif = read_rpc(&mut client_r).await;
    assert_eq!(fork_cmds_notif["params"]["sessionId"], json!("session:4"));
    assert_eq!(
        fork_cmds_notif["params"]["update"]["sessionUpdate"],
        json!("available_commands_update")
    );
    assert_eq!(
        backend.take_events(),
        vec!["validate_mcp", "fork:session:4", "configure_mcp:session:4"]
    );
    assert_eq!(
        backend
            .inner
            .mcp_attenuation_report("session:4")
            .await
            .unwrap()
            .accepted
            .len(),
        1
    );

    drop(client_w);
    serving.await.unwrap();
}

#[test]
fn client_profile_elicitation_capabilities_require_true_or_object() {
    let base_caps = AcpClientCapabilities::default();

    // Only `true` or JSON objects enable `elicitation.form` / `elicitation.url`.
    for enabled_value in [json!(true), json!({}), json!({ "supported": true })] {
        let params = json!({
            "clientCapabilities": {
                "elicitation": {
                    "form": enabled_value,
                    "url": enabled_value
                }
            }
        });
        let profile = AcpClientProfile::from_initialize_json(base_caps.clone(), &params);
        assert!(profile.elicitation.form, "{enabled_value}");
        assert!(profile.elicitation.url, "{enabled_value}");
    }

    // Non-object, non-true JSON values MUST fail closed to `false`.
    for disabled_value in [
        json!(null),
        json!(false),
        json!(0),
        json!(1),
        json!(""),
        json!("true"),
        json!([]),
    ] {
        let params = json!({
            "clientCapabilities": {
                "elicitation": {
                    "form": disabled_value,
                    "url": disabled_value
                }
            }
        });
        let profile = AcpClientProfile::from_initialize_json(base_caps.clone(), &params);
        assert!(!profile.elicitation.form, "{disabled_value}");
        assert!(!profile.elicitation.url, "{disabled_value}");
    }
}

#[test]
fn confined_image_resolver_enforces_rfc8089_file_uri_authority() {
    let dir = TempDirGuard::create("image-rfc8089-authority");
    let root_img = dir.path.join("sample.png");
    fs::write(&root_img, b"ROOT_PNG").unwrap();

    // Create `<workspace>/host/sample.png` so a workspace-relative interpretation of
    // `file://host/sample.png` would actually find a real file if authority validation failed.
    let host_subdir = dir.path.join("host");
    fs::create_dir_all(&host_subdir).unwrap();
    fs::write(host_subdir.join("sample.png"), b"HOST_SUBDIR_PNG").unwrap();

    let resolver = ConfinedWorkspaceImageResolver::new(&dir.path).unwrap();

    // Empty authority (`file:///...`) and `localhost` authority (`file://localhost/...`) succeed.
    let (mime_empty, bytes_empty) = resolver
        .resolve_image_uri(&path_to_file_uri(&root_img), 1024)
        .unwrap();
    assert_eq!(mime_empty, "image/png");
    assert_eq!(bytes_empty, b"ROOT_PNG");

    let localhost_uri = path_to_localhost_file_uri(&root_img);
    let (mime_local, bytes_local) = resolver.resolve_image_uri(&localhost_uri, 1024).unwrap();
    assert_eq!(mime_local, "image/png");
    assert_eq!(bytes_local, b"ROOT_PNG");

    let upper_localhost_uri = localhost_uri.replacen("file://localhost", "file://LOCALHOST", 1);
    let (_, bytes_upper) = resolver
        .resolve_image_uri(&upper_localhost_uri, 1024)
        .unwrap();
    assert_eq!(bytes_upper, b"ROOT_PNG");

    // Non-empty non-localhost authorities, missing path slashes, ports, userinfo, and UNC fail.
    let raw_abs_path = root_img.to_string_lossy().replace('\\', "/");
    let leading_slash_path = if raw_abs_path.starts_with('/') {
        raw_abs_path
    } else {
        format!("/{raw_abs_path}")
    };
    let rejected_uris = [
        "file://host/sample.png".to_owned(),
        "file://sample.png".to_owned(),
        "file://attacker.invalid/sample.png".to_owned(),
        format!("file://127.0.0.1{leading_slash_path}"),
        format!("file://localhost:8080{leading_slash_path}"),
        format!("file://user@localhost{leading_slash_path}"),
        "file://localhost".to_owned(),
        "file://localhost//attacker.invalid/share/img.png".to_owned(),
        "file:////attacker.invalid/share/img.png".to_owned(),
        "file://\\\\attacker.invalid\\share\\img.png".to_owned(),
        "file:///\\\\attacker.invalid\\share\\img.png".to_owned(),
    ];
    for rejected in rejected_uris {
        assert!(
            resolver.resolve_image_uri(&rejected, 1024).is_err(),
            "expected RFC 8089 authority validation to reject `{rejected}`"
        );
    }

    drop(resolver);
}
