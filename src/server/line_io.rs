//! Newline-delimited JSON-RPC framing: reads, parses, queues and writes single messages.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt},
    sync::{mpsc, oneshot},
};

use crate::protocol::{
    AcpError, ERR_INVALID_REQUEST, ERR_PARSE, JsonRpcError, JsonRpcId, JsonRpcRequest,
    JsonRpcResponse,
};

/// What [`read_message`] found on the wire.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Inbound {
    Message(String),
    /// A line that cannot be a message. The next line can be read.
    Unreadable(AcpError),
    EndOfInput,
}

/// Read the next line. Of a line above `max_bytes`, no more than that is kept in memory.
pub(super) async fn read_message<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Inbound, AcpError> {
    let mut line = Vec::new();
    let mut size = 0usize;
    loop {
        let available = reader
            .fill_buf()
            .await
            .map_err(|error| AcpError::Io(error.to_string()))?;
        if available.is_empty() {
            break;
        }
        let newline_pos = available.iter().position(|&byte| byte == b'\n');
        let take = newline_pos.map_or(available.len(), |pos| pos + 1);
        size = size.saturating_add(take);
        if size > max_bytes {
            line = Vec::new();
        } else {
            #[expect(clippy::indexing_slicing, reason = "take is at most available.len()")]
            line.extend_from_slice(&available[..take]);
        }
        reader.consume(take);
        if newline_pos.is_some() {
            break;
        }
    }
    Ok(if size == 0 {
        Inbound::EndOfInput
    } else if size > max_bytes {
        Inbound::Unreadable(AcpError::FrameTooLarge {
            size,
            max: max_bytes,
        })
    } else {
        String::from_utf8(line).map_or_else(
            |error| {
                Inbound::Unreadable(AcpError::Rpc {
                    code: ERR_PARSE,
                    message: format!("non-UTF-8 JSON-RPC input: {error}"),
                })
            },
            Inbound::Message,
        )
    })
}

/// Parsed JSON-RPC 2.0 frame received from the client peer.
#[derive(Debug, PartialEq)]
pub(super) enum InboundFrame {
    Request(JsonRpcRequest),
    Response(JsonRpcResponse),
}

/// Parse one inbound message (either a client request/notification or a client response to a
/// server-to-client request). The error is the answer to send, or `None` if it must not be answered.
pub(super) fn parse_inbound(text: &str) -> Result<InboundFrame, Option<Box<JsonRpcResponse>>> {
    let invalid = match serde_json::from_str::<JsonRpcRequest>(text) {
        Ok(request) => return Ok(InboundFrame::Request(request)),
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
        // A response from the client to an outbound server->client request.
        // If malformed, drop silently rather than replying to a response.
        return serde_json::from_value::<JsonRpcResponse>(message)
            .map(InboundFrame::Response)
            .map_err(|_| None);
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

/// Write the messages of `queue` until all senders are gone. Once the sender of `client_gone` is
/// dropped, the queue takes no new messages and only the waiting ones are written.
pub(super) async fn write_messages<W: AsyncWrite + Unpin>(
    mut writer: W,
    mut queue: mpsc::Receiver<String>,
    mut client_gone: oneshot::Receiver<()>,
) -> Result<(), AcpError> {
    let mut is_open = true;
    loop {
        let message = tokio::select! {
            biased;
            _ = &mut client_gone, if is_open => {
                is_open = false;
                queue.close();
                continue;
            }
            message = queue.recv() => message,
        };
        let Some(message) = message else {
            return Ok(());
        };
        writer
            .write_all(message.as_bytes())
            .await
            .map_err(|error| AcpError::Io(error.to_string()))?;
        writer
            .flush()
            .await
            .map_err(|error| AcpError::Io(error.to_string()))?;
    }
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

#[cfg(test)]
mod tests {
    use tokio::io::BufReader;

    use super::*;

    #[tokio::test]
    async fn an_unreadable_line_does_not_end_the_input() {
        let input = b"12345678\n123456789\n\xff\nlast".as_slice();
        // Buffers of every size, so that lines end at, before and after the end of a buffer.
        for capacity in 1..=input.len() {
            let mut reader = BufReader::with_capacity(capacity, input);
            let mut read = Vec::new();
            loop {
                match read_message(&mut reader, 9).await.unwrap() {
                    Inbound::EndOfInput => break,
                    found => read.push(found),
                }
            }
            let [first, long, no_text, last] = read.as_slice() else {
                panic!("{read:?}");
            };
            assert_eq!(*first, Inbound::Message("12345678\n".to_owned()));
            let too_large = AcpError::FrameTooLarge { size: 10, max: 9 };
            assert_eq!(*long, Inbound::Unreadable(too_large));
            assert!(matches!(no_text, Inbound::Unreadable(_)), "{no_text:?}");
            assert_eq!(*last, Inbound::Message("last".to_owned()));
        }
    }
}
