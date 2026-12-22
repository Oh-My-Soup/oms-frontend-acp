//! One `session/prompt` turn: its updates, its result and requests to cancel it.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use oms_contracts::EngineEvent;
use serde_json::Value;
use tokio::sync::mpsc;

use super::{AcpSessionBackend, line_io::send_json_line, run_backend_call, to_outcome};
use crate::protocol::{
    CancelParams, JsonRpcError, JsonRpcNotification, PromptParams, map_engine_event_to_acp,
};

/// What the server knows of a turn. The reader of requests and the turn share it.
#[derive(Default)]
pub(super) struct TurnState(Mutex<Progress>);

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

/// Run the prompt and send its events as `session/update` notifications. All of them are sent
/// before this returns the result.
pub(super) async fn run_turn<B: AcpSessionBackend + 'static>(
    backend: Arc<B>,
    params: PromptParams,
    state: Arc<TurnState>,
    out_tx: mpsc::Sender<String>,
) -> Result<Value, JsonRpcError> {
    let (event_tx, event_rx) = mpsc::channel::<EngineEvent>(64);
    let forwarder = tokio::spawn(forward_events(
        Arc::clone(&backend),
        params.session_id.clone(),
        state,
        event_rx,
        out_tx,
    ));
    let result = run_backend_call(async move { backend.prompt(params, event_tx).await }).await;
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the forwarder only relays updates; the prompt result is reported regardless"
    )]
    let _ = forwarder.await;
    to_outcome(result)
}

async fn forward_events<B: AcpSessionBackend>(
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
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the client has its answer, and the turn goes on as if it had come too late"
            )]
            let _ = backend.cancel(request).await;
        }
        let update = map_engine_event_to_acp(&session_id, &event);
        let params = serde_json::to_value(&update).unwrap_or(Value::Null);
        let notification = JsonRpcNotification::new("session/update", params);
        if send_json_line(&out_tx, &notification).await.is_err() {
            return;
        }
    }
}
