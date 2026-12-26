//! Bidirectional server-to-client JSON-RPC 2.0 channel (`AcpClientChannel`).
//!
//! Enables live backends, [`crate::bridge::AcpPermissionGate`], [`crate::bridge::AcpClientBridge`],
//! and [`crate::bridge::AcpFormElicitor`] to send correlated JSON-RPC requests
//! (`session/request_permission`, `fs/*`, `terminal/*`, `elicitation/create`) and
//! `session/update` notifications to the connected IDE client without deadlocking the inbound
//! reader loop.

use std::{
    collections::BTreeMap,
    future::Future,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use super::line_io::send_json_line;
use crate::protocol::{
    AcpClientProfile, AcpError, JSONRPC_VERSION, JsonRpcError, JsonRpcId, JsonRpcNotification,
    JsonRpcRequest, JsonRpcResponse, SessionUpdate, SessionUpdateNotification,
};

/// Hard upper bound on concurrent in-flight server-to-client JSON-RPC requests (`CS-37`).
pub const MAX_PENDING_CLIENT_REQUESTS: usize = 256;

/// Default timeout applied to server-to-client JSON-RPC requests (`CS-37`).
pub const DEFAULT_CLIENT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Await `answer`, at most for `limit` if there is one. Returns `None` if the time ran out.
pub(crate) async fn within_limit<F: Future>(
    limit: Option<Duration>,
    answer: F,
) -> Option<F::Output> {
    match limit {
        Some(limit) => tokio::time::timeout(limit, answer).await.ok(),
        None => Some(answer.await),
    }
}

type PendingResponder = oneshot::Sender<Result<Value, JsonRpcError>>;

/// RAII cleanup guard ensuring a cancelled or dropped `send_request` future never leaks an entry
/// in `pending` and emits a best-effort `$/cancel_request` notification.
struct PendingRequestGuard<'channel> {
    channel: &'channel AcpClientChannel,
    req_id: JsonRpcId,
    armed: bool,
}

impl PendingRequestGuard<'_> {
    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingRequestGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let removed = self.channel.lock_pending().remove(&self.req_id).is_some();
        if removed {
            let cancel =
                JsonRpcNotification::new("$/cancel_request", json!({ "requestId": self.req_id }));
            if let Ok(mut payload) = serde_json::to_string(&cancel) {
                payload.push('\n');
                drop(self.channel.out_tx.try_send(payload));
            }
        }
    }
}

/// Bidirectional JSON-RPC 2.0 client wire channel owned by [`crate::server::AcpServer`] and
/// shared with live backends.
pub struct AcpClientChannel {
    out_tx: mpsc::Sender<String>,
    next_request_id: AtomicU64,
    closed: AtomicBool,
    pending: Mutex<BTreeMap<JsonRpcId, PendingResponder>>,
    client_profile: Mutex<AcpClientProfile>,
}

impl AcpClientChannel {
    /// Create a new live client channel writing newline-delimited JSON-RPC frames to `out_tx`.
    pub(crate) fn new(out_tx: mpsc::Sender<String>) -> Self {
        Self {
            out_tx,
            next_request_id: AtomicU64::new(1),
            closed: AtomicBool::new(false),
            pending: Mutex::new(BTreeMap::new()),
            client_profile: Mutex::new(AcpClientProfile::default()),
        }
    }

    fn lock_pending(&self) -> MutexGuard<'_, BTreeMap<JsonRpcId, PendingResponder>> {
        self.pending.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_profile(&self) -> MutexGuard<'_, AcpClientProfile> {
        self.client_profile
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Record the negotiated client capability profile after `initialize`.
    pub(crate) fn set_client_profile(&self, profile: AcpClientProfile) {
        *self.lock_profile() = profile;
    }

    /// Return the negotiated client capability profile (capabilities, auth, elicitation).
    pub fn client_profile(&self) -> AcpClientProfile {
        self.lock_profile().clone()
    }

    /// Returns `true` after the underlying client stream has closed.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire) || self.out_tx.is_closed()
    }

    /// Send an outbound `session/update` notification to the IDE client.
    pub async fn send_session_update(
        &self,
        session_id: &str,
        update: SessionUpdate,
    ) -> Result<(), AcpError> {
        let payload = SessionUpdateNotification {
            session_id: session_id.to_owned(),
            update,
        };
        let params = serde_json::to_value(&payload)
            .map_err(|error| AcpError::Io(format!("failed serializing session/update: {error}")))?;
        self.send_notification("session/update", params).await
    }

    /// Send an arbitrary JSON-RPC 2.0 notification (no `id`) to the IDE client.
    pub async fn send_notification(&self, method: &str, params: Value) -> Result<(), AcpError> {
        if self.is_closed() {
            return Err(AcpError::Io("ACP client connection is closed".to_owned()));
        }
        let notification = JsonRpcNotification::new(method, params);
        send_json_line(&self.out_tx, &notification).await
    }

    /// Send a correlated server-to-client JSON-RPC 2.0 request and await the IDE response,
    /// bounded by `timeout`. `None` waits until the client answers or disconnects.
    ///
    /// On timeout, removes the pending waiter and emits a best-effort `$/cancel_request`
    /// notification so the IDE can dismiss any open dialog cleanly.
    pub async fn send_request(
        &self,
        method: &str,
        params: Value,
        timeout: impl Into<Option<Duration>> + Send,
    ) -> Result<Value, AcpError> {
        let timeout = timeout.into();
        if self.is_closed() {
            return Err(AcpError::Io("ACP client connection is closed".to_owned()));
        }

        let seq = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let req_id = JsonRpcId::String(format!("srv-{seq}"));
        let (tx, rx) = oneshot::channel();

        {
            let mut guard = self.lock_pending();
            if self.closed.load(Ordering::Acquire) {
                return Err(AcpError::Io("ACP client connection is closed".to_owned()));
            }
            if guard.len() >= MAX_PENDING_CLIENT_REQUESTS {
                return Err(AcpError::Io(format!(
                    "in-flight server-to-client request limit ({MAX_PENDING_CLIENT_REQUESTS}) exceeded"
                )));
            }
            guard.insert(req_id.clone(), tx);
        }

        let mut guard = PendingRequestGuard {
            channel: self,
            req_id: req_id.clone(),
            armed: true,
        };

        let request = JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(req_id.clone()),
            method: method.to_owned(),
            params,
        };
        if let Err(error) = send_json_line(&self.out_tx, &request).await {
            self.lock_pending().remove(&req_id);
            guard.disarm();
            return Err(error);
        }

        match within_limit(timeout, rx).await {
            Some(Ok(Ok(value))) => {
                guard.disarm();
                Ok(value)
            }
            Some(Ok(Err(rpc_error))) => {
                guard.disarm();
                Err(AcpError::Rpc {
                    code: rpc_error.code,
                    message: rpc_error.message,
                })
            }
            Some(Err(_)) => {
                guard.disarm();
                Err(AcpError::Io(
                    "ACP client closed before answering request".to_owned(),
                ))
            }
            None => {
                self.lock_pending().remove(&req_id);
                guard.disarm();
                let cancel =
                    JsonRpcNotification::new("$/cancel_request", json!({ "requestId": req_id }));
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "best-effort cancel notification on timeout; write failure means connection is already closed"
                )]
                let _ = send_json_line(&self.out_tx, &cancel).await;
                Err(AcpError::Io(format!(
                    "ACP client request `{method}` timed out"
                )))
            }
        }
    }

    /// Route an inbound JSON-RPC response from the IDE client to its matching pending request.
    ///
    /// Unmatched responses are silently ignored per JSON-RPC 2.0 response-correlation guarantees.
    pub(crate) fn resolve_response(&self, response: JsonRpcResponse) -> bool {
        let sender = self.lock_pending().remove(&response.id);
        let Some(tx) = sender else {
            return false;
        };
        let outcome = if let Some(error) = response.error {
            Err(error)
        } else {
            Ok(response.result.unwrap_or(Value::Null))
        };
        #[expect(
            clippy::let_underscore_must_use,
            reason = "waiter may have already timed out or been cancelled"
        )]
        let _ = tx.send(outcome);
        true
    }

    /// Close the channel and fail all pending server-to-client requests immediately so no caller
    /// can hang after client disconnect or EOF.
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let drained: BTreeMap<JsonRpcId, PendingResponder> = {
            let mut guard = self.lock_pending();
            std::mem::take(&mut *guard)
        };
        drop(drained);
    }
}
