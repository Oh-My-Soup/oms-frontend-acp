//! One `session/prompt` turn: slash-command dispatch, event streaming, per-prompt usage
//! telemetry, and cancellation handling.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use oms_contracts::EngineEvent;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::{
    AcpSessionBackend,
    line_io::send_json_line,
    rpc::{run_backend_call, to_outcome},
};
use crate::{
    commands::{AcpSlashCommandOutcome, parse_slash_command},
    images::{AcpImageLimits, AcpImageUriResolver, decode_prompt_images},
    protocol::{
        AcpError, AcpPromptContent, AcpPromptUsage, AcpTextChunk, CancelParams, ERR_INTERNAL,
        JsonRpcError, JsonRpcNotification, PromptParams, SessionUpdate, SessionUpdateNotification,
        map_engine_event_to_acp,
    },
};

/// What the server knows of a turn. The reader of requests and the turn share it.
#[derive(Default)]
pub(super) struct TurnState(Mutex<Progress>);

/// RAII guard ensuring [`TurnState::end`] ALWAYS runs even if a turn task panics or is aborted.
pub(super) struct TurnEndGuard {
    turn: Arc<TurnState>,
}

impl TurnEndGuard {
    pub(super) const fn new(turn: Arc<TurnState>) -> Self {
        Self { turn }
    }
}

impl Drop for TurnEndGuard {
    fn drop(&mut self) {
        self.turn.end();
    }
}

#[derive(Default)]
struct Progress {
    has_events: bool,
    has_ended: bool,
    /// A request that came before the turn had events. The backend may not have known the turn yet.
    early_cancel: Option<CancelParams>,
}

impl TurnState {
    fn progress(&self) -> MutexGuard<'_, Progress> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn has_ended(&self) -> bool {
        self.progress().has_ended
    }

    pub(super) fn end(&self) {
        self.progress().has_ended = true;
    }

    /// Keep `request` if the turn has no events yet, and repeat it once there is one. Returns
    /// whether it was kept.
    ///
    /// A request for a certain run is not kept: the client learns the run from the first event.
    pub(super) fn keep_early_cancel(&self, request: &CancelParams) -> bool {
        let mut progress = self.progress();
        let is_early = !progress.has_events && !progress.has_ended && request.run_id.is_none();
        if is_early {
            progress.early_cancel = Some(request.clone());
        }
        is_early
    }

    /// The backend has cancelled the turn, so nothing has to be repeated.
    pub(super) fn forget_early_cancel(&self) {
        self.progress().early_cancel = None;
    }

    fn note_event(&self) -> Option<CancelParams> {
        let mut progress = self.progress();
        progress.has_events = true;
        progress.early_cancel.take()
    }
}

/// Emit a single `session/update` notification over `out_tx`.
pub(super) async fn send_session_update(
    out_tx: &mpsc::Sender<String>,
    session_id: &str,
    update: SessionUpdate,
) -> Result<(), AcpError> {
    let notif = SessionUpdateNotification {
        session_id: session_id.to_owned(),
        update,
    };
    let params = serde_json::to_value(&notif).unwrap_or(Value::Null);
    let frame = JsonRpcNotification::new("session/update", params);
    send_json_line(out_tx, &frame).await
}

/// Run the prompt (decoding any image blocks off the reader loop, dispatching ACP slash commands
/// first when applicable) and send its events and usage telemetry before returning the JSON-RPC
/// result.
pub(super) async fn run_turn<B: AcpSessionBackend + 'static>(
    backend: Arc<B>,
    mut params: PromptParams,
    state: Arc<TurnState>,
    out_tx: mpsc::Sender<String>,
    image_limits: AcpImageLimits,
    image_uri_resolver: Option<Arc<dyn AcpImageUriResolver>>,
) -> Result<Value, JsonRpcError> {
    let session_id = params.session_id.clone();

    let has_images = params.has_image_blocks();
    let decoded_images = if has_images {
        let decode_params = params.clone();
        let decode_outcome = tokio::task::spawn_blocking(move || {
            decode_prompt_images(&decode_params, &image_limits, image_uri_resolver.as_deref())
        })
        .await;
        match decode_outcome {
            Ok(Ok(images)) => images,
            Ok(Err(error)) => return Err(error.to_json_rpc_error()),
            Err(_) => {
                return Err(AcpError::Rpc {
                    code: ERR_INTERNAL,
                    message:
                        "the agent stopped working on this request because of an internal error"
                            .to_owned(),
                }
                .to_json_rpc_error());
            }
        }
    } else {
        Vec::new()
    };

    // Check ACP slash-command dispatch ONLY for pure user text prompts (excluding prompts carrying
    // Image, Resource, or ResourceLink blocks so untrusted attachments cannot trigger built-in
    // slash commands; R16).
    if let Some(pure_text) = params.pure_user_text() {
        debug_assert!(!has_images);
        if let Some(parsed) = parse_slash_command(&pure_text) {
            let dispatch_backend = Arc::clone(&backend);
            let dispatch_sid = session_id.clone();
            let outcome = run_backend_call(async move {
                dispatch_backend
                    .dispatch_slash_command(&dispatch_sid, &parsed.name, &parsed.args)
                    .await
            })
            .await
            .map_err(|error| error.to_json_rpc_error())?;

            match outcome {
                AcpSlashCommandOutcome::NotHandled => {}
                AcpSlashCommandOutcome::Consumed {
                    output,
                    updates,
                    usage,
                } => {
                    for update in updates {
                        #[expect(
                            clippy::let_underscore_must_use,
                            reason = "a closed writer means the client disconnected; the response handles teardown"
                        )]
                        let _ = send_session_update(&out_tx, &session_id, update).await;
                    }
                    if let Some(text) = output.filter(|val| !val.is_empty()) {
                        #[expect(
                            clippy::let_underscore_must_use,
                            reason = "a closed writer means the client disconnected"
                        )]
                        let _ = send_session_update(
                            &out_tx,
                            &session_id,
                            SessionUpdate::AgentMessageChunk {
                                content: AcpTextChunk {
                                    kind: "text".to_owned(),
                                    text,
                                },
                            },
                        )
                        .await;
                    }
                    let mut payload = json!({
                        "stopReason": "end_turn",
                        "runId": 0,
                        "turnId": 0,
                    });
                    if let Some(usage) = usage {
                        emit_usage_notification_if_sized(&out_tx, &session_id, &usage).await;
                        attach_usage(&mut payload, &usage);
                    }
                    return Ok(payload);
                }
                AcpSlashCommandOutcome::ResidualPrompt {
                    prompt_text,
                    updates,
                } => {
                    for update in updates {
                        #[expect(
                            clippy::let_underscore_must_use,
                            reason = "a closed writer means the client disconnected"
                        )]
                        let _ = send_session_update(&out_tx, &session_id, update).await;
                    }
                    params.prompt = vec![AcpPromptContent::Text { text: prompt_text }];
                    params.text = None;
                }
            }
        }
    }

    let (event_tx, event_rx) = mpsc::channel::<EngineEvent>(64);
    let forwarder = tokio::spawn(forward_events(
        Arc::clone(&backend),
        session_id.clone(),
        state,
        event_rx,
        out_tx.clone(),
    ));
    let prompt_backend = Arc::clone(&backend);
    let result = run_backend_call(async move {
        prompt_backend
            .prompt_with_images(params, decoded_images, event_tx)
            .await
    })
    .await;
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the forwarder only relays updates; the prompt result is reported regardless"
    )]
    let _ = forwarder.await;

    let prompt_result = match result {
        Ok(res) => res,
        Err(error) => return Err(error.to_json_rpc_error()),
    };

    let mut wire_value = to_outcome(Ok(prompt_result.clone()))?;
    let usage_backend = Arc::clone(&backend);
    let usage_sid = session_id.clone();
    let usage_run = prompt_result.run_id;
    let usage_turn = prompt_result.turn_id;
    let usage = run_backend_call(async move {
        Ok(usage_backend
            .take_prompt_usage(&usage_sid, usage_run, usage_turn)
            .await)
    })
    .await
    .map_err(|error| error.to_json_rpc_error())?;
    if let Some(usage) = usage {
        emit_usage_notification_if_sized(&out_tx, &session_id, &usage).await;
        attach_usage(&mut wire_value, &usage);
    }
    Ok(wire_value)
}

async fn emit_usage_notification_if_sized(
    out_tx: &mpsc::Sender<String>,
    session_id: &str,
    usage: &AcpPromptUsage,
) {
    if let Some(size) = usage.context_window_size {
        let used = usage.context_window_used.unwrap_or(usage.total_tokens);
        #[expect(
            clippy::let_underscore_must_use,
            reason = "a closed writer means the client disconnected"
        )]
        let _ = send_session_update(
            out_tx,
            session_id,
            SessionUpdate::UsageUpdate {
                size,
                used,
                cost: usage.cost.clone(),
            },
        )
        .await;
    }
}

fn attach_usage(payload: &mut Value, usage: &AcpPromptUsage) {
    if let (Some(obj), Ok(usage_val)) = (payload.as_object_mut(), serde_json::to_value(usage)) {
        obj.insert("usage".to_owned(), usage_val);
    }
}

async fn forward_events<B: AcpSessionBackend + 'static>(
    backend: Arc<B>,
    session_id: String,
    state: Arc<TurnState>,
    mut event_rx: mpsc::Receiver<EngineEvent>,
    out_tx: mpsc::Sender<String>,
) {
    loop {
        // Returning closes the event channel, which tells the backend that the client is gone.
        let event = tokio::select! {
            () = out_tx.closed() => return,
            event = event_rx.recv() => match event {
                Some(event) => event,
                None => return,
            },
        };
        if let Some(request) = state.note_event() {
            let cancel_backend = Arc::clone(&backend);
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the client has its answer, and the turn goes on as if it had come too late"
            )]
            let _ = run_backend_call(async move { cancel_backend.cancel(request).await }).await;
        }
        let update = map_engine_event_to_acp(&session_id, &event);
        let params = serde_json::to_value(&update).unwrap_or(Value::Null);
        let notification = JsonRpcNotification::new("session/update", params);
        if send_json_line(&out_tx, &notification).await.is_err() {
            return;
        }
    }
}
