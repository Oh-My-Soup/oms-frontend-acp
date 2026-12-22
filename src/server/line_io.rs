//! Newline-delimited JSON-RPC framing with a size limit.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt},
    sync::mpsc,
};

use crate::protocol::{
    AcpError, ERR_INVALID_REQUEST, ERR_PARSE, JsonRpcError, JsonRpcId, JsonRpcRequest,
    JsonRpcResponse,
};

pub(super) async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    out: &mut String,
    max_bytes: usize,
) -> Result<usize, AcpError> {
    let mut buf = Vec::new();
    let mut total = 0usize;
    loop {
        let available = reader
            .fill_buf()
            .await
            .map_err(|error| AcpError::Io(error.to_string()))?;
        if available.is_empty() {
            break;
        }
        let newline_pos = available.iter().position(|&byte| byte == b'\n');
        let take = match newline_pos {
            Some(pos) => pos + 1,
            None => available.len(),
        };
        total = total.saturating_add(take);
        if total > max_bytes {
            reader.consume(take);
            return Err(AcpError::FrameTooLarge {
                size: total,
                max: max_bytes,
            });
        }
        #[expect(clippy::indexing_slicing, reason = "take is at most available.len()")]
        buf.extend_from_slice(&available[..take]);
        reader.consume(take);
        if newline_pos.is_some() {
            break;
        }
    }
    if buf.is_empty() {
        return Ok(0);
    }
    let text = String::from_utf8(buf)
        .map_err(|error| AcpError::InvalidParams(format!("non-UTF-8 JSON-RPC input: {error}")))?;
    let n = text.len();
    out.push_str(&text);
    Ok(n)
}

/// Parse one message. The error is the answer to it, or `None` if it must not be answered.
pub(super) fn parse_request(text: &str) -> Result<JsonRpcRequest, Option<Box<JsonRpcResponse>>> {
    let invalid = match serde_json::from_str(text) {
        Ok(request) => return Ok(request),
        Err(error) => error,
    };
    let refusal = |id, code, message| {
        Box::new(JsonRpcResponse::err(
            id,
            JsonRpcError {
                code,
                message,
                data: None,
            },
        ))
    };
    let message: Value = serde_json::from_str(text).map_err(|error| {
        refusal(
            JsonRpcId::Null,
            ERR_PARSE,
            format!("invalid JSON-RPC frame: {error}"),
        )
    })?;
    let has = |member| message.get(member).is_some();
    if !has("method") && (has("result") || has("error")) {
        // A response. This server sends no requests, and an answer with the same ID would look
        // like the answer to a request of the client.
        return Err(None);
    }
    let id = message
        .get("id")
        .and_then(|id| JsonRpcId::deserialize(id).ok())
        .unwrap_or(JsonRpcId::Null);
    let reason = if message.is_array() {
        "batches are not supported".to_owned()
    } else {
        invalid.to_string()
    };
    Err(Some(refusal(
        id,
        ERR_INVALID_REQUEST,
        format!("invalid JSON-RPC request: {reason}"),
    )))
}

pub(super) async fn send_json_line<T: Serialize>(
    tx: &mpsc::Sender<String>,
    msg: &T,
) -> Result<(), AcpError> {
    let mut payload = serde_json::to_string(msg)
        .map_err(|error| AcpError::Io(format!("serialize failed: {error}")))?;
    payload.push('\n');
    tx.send(payload)
        .await
        .map_err(|_| AcpError::Io("ACP outbound writer channel closed".to_owned()))
}
