//! JSON-RPC 2.0 parameter parsing, panic-isolated backend invocation, response framing, and
//! session bootstrap enrichment helpers for [`super::AcpServer`].

use std::{future::Future, sync::Arc};

use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use tokio::{
    sync::mpsc,
    task::{JoinHandle, JoinSet},
};

use super::{AcpSessionBackend, line_io::send_json_line, turn::send_session_update};
use crate::protocol::{
    AcpError, ERR_INTERNAL, ERR_INVALID_PARAMS, JsonRpcError, JsonRpcId, JsonRpcResponse,
    SessionUpdate,
};

/// Enrich a `session/new|load|resume|fork` wire response with optional `modes` and `configOptions`,
/// send the response FIRST, and then emit `available_commands_update` if commands are advertised.
/// `warning` goes to the backend once the session is open.
pub(super) async fn finish_session_bootstrap<B, T>(
    backend: Arc<B>,
    out_tx: mpsc::Sender<String>,
    req_id: Option<JsonRpcId>,
    result: Result<T, AcpError>,
    warning: Option<String>,
    session_id_of: impl FnOnce(&T) -> String,
) where
    B: AcpSessionBackend + 'static,
    T: Serialize,
{
    match result {
        Ok(value) => {
            let sid = session_id_of(&value);
            if let Some(warning) = warning {
                let backend = Arc::clone(&backend);
                let sid = sid.clone();
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "the session is open, and a failed warning must not take it away"
                )]
                let _ = run_backend_call(async move {
                    backend.on_session_warning(&sid, &warning).await;
                    Ok(())
                })
                .await;
            }
            let snapshot = match run_backend_call({
                let backend = Arc::clone(&backend);
                let sid = sid.clone();
                async move { Ok(backend.session_state_snapshot(&sid).await) }
            })
            .await
            {
                Ok(snapshot) => snapshot,
                Err(error) => {
                    send_answer(&out_tx, req_id, Err(error.to_json_rpc_error())).await;
                    return;
                }
            };
            let mut outcome = to_outcome(Ok(value));
            let mut commands = Vec::new();
            if let Some(snap) = snapshot {
                if let Ok(Value::Object(ref mut map)) = outcome {
                    if let Some(modes) = snap.modes {
                        if !map.contains_key("modes") {
                            if let Ok(modes_val) = serde_json::to_value(modes) {
                                map.insert("modes".to_owned(), modes_val);
                            }
                        }
                    }
                    if !snap.config_options.is_empty() && !map.contains_key("configOptions") {
                        if let Ok(opts_val) = serde_json::to_value(snap.config_options) {
                            map.insert("configOptions".to_owned(), opts_val);
                        }
                    }
                }
                commands = snap.available_commands;
            }
            if commands.is_empty() {
                commands = match run_backend_call({
                    let backend = Arc::clone(&backend);
                    let sid = sid.clone();
                    async move { Ok(backend.available_commands(&sid).await) }
                })
                .await
                {
                    Ok(cmds) => cmds,
                    Err(error) => {
                        send_answer(&out_tx, req_id, Err(error.to_json_rpc_error())).await;
                        return;
                    }
                };
            }

            // Strictly send the session response BEFORE any `session/update` notification so
            // clients never observe a notification for an unknown session ID.
            send_answer(&out_tx, req_id, outcome).await;

            if !commands.is_empty() {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "writer closure means the client disconnected right after receiving the response"
                )]
                let _ = send_session_update(
                    &out_tx,
                    &sid,
                    SessionUpdate::AvailableCommandsUpdate {
                        available_commands: commands,
                    },
                )
                .await;
            }
        }
        Err(error) => {
            send_answer(&out_tx, req_id, Err(error.to_json_rpc_error())).await;
        }
    }
}

pub(super) fn extract_optional_mcp_servers(params: &Value) -> Result<Vec<Value>, JsonRpcError> {
    let camel = params.get("mcpServers");
    let snake = params.get("mcp_servers");
    let raw = match (camel, snake) {
        (Some(_), Some(_)) => {
            return Err(JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: "invalid params: conflicting `mcpServers` and `mcp_servers` fields"
                    .to_owned(),
                data: None,
            });
        }
        (Some(val), None) | (None, Some(val)) => val,
        (None, None) => return Ok(Vec::new()),
    };
    if raw.is_null() {
        return Ok(Vec::new());
    }
    raw.as_array().cloned().ok_or_else(|| JsonRpcError {
        code: ERR_INVALID_PARAMS,
        message: "invalid params: `mcpServers` must be an array".to_owned(),
        data: None,
    })
}

pub(super) async fn join_all(tasks: Vec<JoinHandle<()>>) {
    for task in tasks {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "one failed task must not stop the remaining tasks from being joined"
        )]
        let _ = task.await;
    }
}

pub(super) fn response(id: JsonRpcId, outcome: Result<Value, JsonRpcError>) -> JsonRpcResponse {
    match outcome {
        Ok(result) => JsonRpcResponse::ok(id, result),
        Err(error) => JsonRpcResponse::err(id, error),
    }
}

/// Answer the request `id`. A notification has none and gets no answer.
pub(super) async fn send_answer(
    out_tx: &mpsc::Sender<String>,
    id: Option<JsonRpcId>,
    outcome: Result<Value, JsonRpcError>,
) {
    if let Some(id) = id {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "the send fails only when the writer task has stopped, so no response can be delivered"
        )]
        let _ = send_json_line(out_tx, &response(id, outcome)).await;
    }
}

/// Run a backend call in its own task, so that a panic becomes an error response instead of
/// leaving the client waiting for a reply that never comes.
///
/// Dropping the returned future aborts the call.
pub(super) async fn run_backend_call<T, F>(call: F) -> Result<T, AcpError>
where
    T: Send + 'static,
    F: Future<Output = Result<T, AcpError>> + Send + 'static,
{
    let mut calls = JoinSet::new();
    calls.spawn(call);
    match calls.join_next().await {
        Some(Ok(outcome)) => outcome,
        // The panic message can hold request data, so it stays on stderr.
        Some(Err(_)) | None => Err(AcpError::Rpc {
            code: ERR_INTERNAL,
            message: "the agent stopped working on this request because of an internal error"
                .to_owned(),
        }),
    }
}

pub(super) fn parse_params<T: DeserializeOwned>(params: Value) -> Result<T, JsonRpcError> {
    serde_json::from_value(params).map_err(|error| JsonRpcError {
        code: ERR_INVALID_PARAMS,
        message: format!("invalid params: {error}"),
        data: None,
    })
}

pub(super) fn parse_optional_params<T: DeserializeOwned + Default>(
    params: Value,
) -> Result<T, JsonRpcError> {
    if params.is_null() {
        Ok(T::default())
    } else {
        parse_params(params)
    }
}

pub(super) fn to_outcome<T: Serialize>(result: Result<T, AcpError>) -> Result<Value, JsonRpcError> {
    result
        .and_then(|value| {
            serde_json::to_value(value)
                .map_err(|error| AcpError::Io(format!("serialization error: {error}")))
        })
        .map_err(|error| error.to_json_rpc_error())
}
