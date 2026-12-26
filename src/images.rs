//! Bounded decoding of ACP `PromptCapabilities.image` blocks (`base64`, `data:` URIs,
//! `blob:sha256:` references, and optionally confined workspace URIs) into canonical
//! [`oms_contracts::ContentBlock::ImageRef`] entries (`CS-34`, `CS-37`, `R13`).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use oms_contracts::{BlobRef, ContentBlock, ContentDigest};
use oms_platform_fs_safe::{ConfinedRoot, WorkspaceBoundary, check_path_text, slash_text};

use crate::protocol::{AcpError, AcpPromptContent, PromptParams};

/// Default maximum decoded byte size of a single ACP prompt image (1 MiB, fits within
/// [`crate::protocol::MAX_ACP_LINE_BYTES`] even after 4/3 base64 expansion).
pub const DEFAULT_MAX_ACP_IMAGE_BYTES: usize = 1024 * 1024;

/// Default maximum number of image blocks permitted in a single `session/prompt` (`CS-37`).
pub const DEFAULT_MAX_ACP_IMAGES_PER_PROMPT: usize = 8;

/// Maximum allowed byte length of an image URI string (`CS-37`).
pub const MAX_ACP_IMAGE_URI_LEN: usize = 4096;

/// Maximum allowed byte length of a `data:` URI media-type header before `,` (`CS-37`).
const MAX_DATA_URI_HEADER_LEN: usize = 256;

/// Allowed image MIME types accepted fail-closed by [`decode_prompt_images`].
pub const ALLOWED_IMAGE_MIME_TYPES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "image/bmp",
    "image/avif",
];

/// Bounds governing ACP prompt image decoding (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcpImageLimits {
    /// Maximum decoded byte count permitted per image.
    pub max_decoded_bytes: usize,
    /// Maximum number of image blocks allowed in one prompt.
    pub max_images_per_prompt: usize,
}

impl Default for AcpImageLimits {
    fn default() -> Self {
        Self {
            max_decoded_bytes: DEFAULT_MAX_ACP_IMAGE_BYTES,
            max_images_per_prompt: DEFAULT_MAX_ACP_IMAGES_PER_PROMPT,
        }
    }
}

/// Optional host-supplied resolver for workspace-confined image URIs (e.g. `file://` inside a
/// specific workspace root). Default ACP decoding fails closed on raw `file://` and `http(s)://`
/// URIs unless an explicit confined resolver is supplied (`R13`).
pub trait AcpImageUriResolver: Send + Sync {
    fn resolve_image_uri(&self, uri: &str, max_bytes: usize)
    -> Result<(String, Vec<u8>), AcpError>;
}

/// Workspace-confined `file://` image URI resolver enforcing strict lexical containment BEFORE
/// any filesystem I/O and race-resistant, bounded descriptor reads via [`ConfinedRoot`]
/// (`R13`, `CS-19`, `CS-34`, `CS-37`, `CS-48`, RFC-0002 §3.3.4).
#[derive(Debug, Clone)]
pub struct ConfinedWorkspaceImageResolver {
    boundary: WorkspaceBoundary,
    confined_root: Arc<ConfinedRoot>,
}

impl ConfinedWorkspaceImageResolver {
    /// Create a confined image URI resolver rooted at `workspace_root`.
    pub fn new(workspace_root: impl Into<PathBuf>) -> Result<Self, AcpError> {
        let root = workspace_root.into();
        let canonical = oms_platform_user::canonicalize(&root).map_err(|error| {
            AcpError::InvalidParams(format!(
                "invalid image workspace root `{}`: {error}",
                root.display()
            ))
        })?;
        let boundary = if root.is_absolute() {
            WorkspaceBoundary::new(&root).or_else(|_| WorkspaceBoundary::new(&canonical))
        } else {
            WorkspaceBoundary::new(&canonical)
        }
        .map_err(|error| {
            AcpError::InvalidParams(format!(
                "invalid image workspace root `{}`: {error}",
                root.display()
            ))
        })?;
        let confined_root = ConfinedRoot::open(&canonical).map_err(|error| {
            AcpError::InvalidParams(format!(
                "invalid image workspace root `{}`: {error}",
                canonical.display()
            ))
        })?;
        Ok(Self {
            boundary,
            confined_root: Arc::new(confined_root),
        })
    }

    /// Lexically verify `uri` stays inside the workspace root with zero filesystem I/O,
    /// returning a forward-slash relative path for [`ConfinedRoot::read_file_bounded`].
    fn resolve_confined_relative_path(&self, uri: &str) -> Result<String, AcpError> {
        let after_scheme = uri.strip_prefix("file://").ok_or_else(|| {
            AcpError::InvalidParams(format!("unsupported image URI scheme: `{uri}`"))
        })?;
        if after_scheme.is_empty()
            || after_scheme
                .bytes()
                .any(|byte| byte < 0x20 || byte == 0x7F || matches!(byte, b'?' | b'#'))
        {
            return Err(AcpError::InvalidParams(
                "image file URI must not be empty or contain control, query, or fragment bytes"
                    .to_owned(),
            ));
        }

        // Enforce RFC 8089 `file://` authority rules strictly: only an empty authority
        // (`file:///...`) or `localhost` (`file://localhost/...`) is permitted; reject any
        // non-local host authority or bare relative form before path confinement checks.
        let raw_path = if after_scheme.starts_with('/') {
            after_scheme
        } else if after_scheme.starts_with("\\\\") {
            return Err(AcpError::InvalidParams(
                "UNC and network-share image file URIs are forbidden".to_owned(),
            ));
        } else {
            let Some((authority, _)) = after_scheme.split_once('/') else {
                return Err(AcpError::InvalidParams(
                    "image file URI must use an empty or `localhost` authority with an absolute path"
                        .to_owned(),
                ));
            };
            if !authority.eq_ignore_ascii_case("localhost") {
                return Err(AcpError::InvalidParams(
                    "image file URI must use an empty or `localhost` authority".to_owned(),
                ));
            }
            after_scheme
                .get(authority.len()..)
                .ok_or_else(|| AcpError::InvalidParams("invalid image file URI path".to_owned()))?
        };

        // Reject UNC / network-share paths (`file:////host/share`, `file://localhost//host/share`,
        // or backslash-prefixed paths) purely lexically on every platform before any path or OS call.
        if raw_path.starts_with("//") || raw_path.starts_with("/\\") || raw_path.starts_with("\\\\")
        {
            return Err(AcpError::InvalidParams(
                "UNC and network-share image file URIs are forbidden".to_owned(),
            ));
        }

        // RFC 8089 encodes Windows drive paths as `file:///C:/...` (or `file://localhost/C:/...`);
        // strip the single leading `/` before `<drive>:` on Windows so lexical containment
        // compares canonical drive roots.
        #[cfg(windows)]
        let raw_path = match raw_path.as_bytes() {
            [b'/', drive, b':', ..] if drive.is_ascii_alphabetic() => {
                raw_path.strip_prefix('/').unwrap_or(raw_path)
            }
            _ => raw_path,
        };

        let checked = check_path_text(raw_path)
            .map_err(|error| AcpError::InvalidParams(format!("invalid image path: {error}")))?;
        let relative = self
            .boundary
            .relative_without_io(Path::new(checked))
            .map_err(|error| {
                AcpError::InvalidParams(format!(
                    "image URI escapes confined workspace root: {error}"
                ))
            })?;
        let rel_text = slash_text(&relative).ok_or_else(|| {
            AcpError::InvalidParams("image URI path must be valid UTF-8".to_owned())
        })?;
        if rel_text.is_empty() {
            return Err(AcpError::InvalidParams(
                "image URI must reference a regular file".to_owned(),
            ));
        }
        Ok(rel_text)
    }
}

impl AcpImageUriResolver for ConfinedWorkspaceImageResolver {
    fn resolve_image_uri(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> Result<(String, Vec<u8>), AcpError> {
        let rel_path = self.resolve_confined_relative_path(uri)?;
        let media_type = infer_mime_from_extension(Path::new(&rel_path))
            .ok_or_else(|| {
                AcpError::InvalidParams(
                    "unable to infer allowed image media type from file extension".to_owned(),
                )
            })?
            .to_owned();
        let bounded = self
            .confined_root
            .read_file_bounded(&rel_path, max_bytes)
            .map_err(|error| {
                AcpError::InvalidParams(format!("failed reading confined image URI: {error}"))
            })?;
        if bounded.truncated {
            return Err(AcpError::InvalidParams(format!(
                "image exceeds maximum decoded size (> {max_bytes} bytes)"
            )));
        }
        if bounded.bytes.is_empty() {
            return Err(AcpError::InvalidParams(
                "image URI references an empty file".to_owned(),
            ));
        }
        Ok((media_type, bounded.bytes))
    }
}

/// Decoded and verified ACP prompt image ready to map into [`ContentBlock::ImageRef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPromptImage {
    pub media_type: String,
    /// Decoded raw image bytes (empty when constructed directly from an already-stored `blob:sha256:` ref).
    pub bytes: Vec<u8>,
    /// Verified content digest when bytes or a `blob:sha256:` reference were provided.
    pub digest: ContentDigest,
    /// Content-addressed [`BlobRef`] (`blob:sha256:<hex>`).
    pub blob_ref: BlobRef,
    /// Original source URI, if the block carried one.
    pub source_uri: Option<String>,
}

impl DecodedPromptImage {
    /// Convert this decoded image into a canonical [`ContentBlock::ImageRef`].
    pub fn to_content_block(&self) -> ContentBlock {
        ContentBlock::ImageRef {
            blob_ref: self.blob_ref.clone(),
            media_type: self.media_type.clone(),
        }
    }
}

/// Normalize and validate an image MIME type against [`ALLOWED_IMAGE_MIME_TYPES`] fail-closed.
pub fn normalize_image_mime_type(raw: &str) -> Result<String, AcpError> {
    let base = raw
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let normalized = if base == "image/jpg" {
        "image/jpeg".to_owned()
    } else {
        base
    };
    if ALLOWED_IMAGE_MIME_TYPES.contains(&normalized.as_str()) {
        Ok(normalized)
    } else {
        Err(AcpError::InvalidParams(format!(
            "unsupported or disallowed image mimeType `{raw}`"
        )))
    }
}

/// Strictly decode RFC 4648 standard base64 with explicit pre-allocation size enforcement (`CS-37`).
///
/// Validates non-whitespace length and decoded byte bounds in a zero-allocation pass before
/// allocating the bounded output buffer.
pub fn decode_bounded_base64(input: &str, max_decoded_bytes: usize) -> Result<Vec<u8>, AcpError> {
    let max_encoded_chars = max_decoded_bytes.div_ceil(3).saturating_mul(4);
    let mut non_ws_len = 0usize;
    let mut second_last = None;
    let mut last = None;

    for byte in input.bytes() {
        if matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        non_ws_len = non_ws_len
            .checked_add(1)
            .ok_or_else(|| AcpError::InvalidParams("base64 input length overflow".to_owned()))?;
        if non_ws_len > max_encoded_chars {
            return Err(AcpError::InvalidParams(format!(
                "image exceeds maximum decoded size (> {max_decoded_bytes} bytes)"
            )));
        }
        second_last = last;
        last = Some(byte);
    }

    if non_ws_len == 0 {
        return Err(AcpError::InvalidParams(
            "image base64 payload must not be empty".to_owned(),
        ));
    }
    if !non_ws_len.is_multiple_of(4) {
        return Err(AcpError::InvalidParams(
            "invalid base64 length: must be a multiple of 4".to_owned(),
        ));
    }

    let padding = match (second_last, last) {
        (Some(b'='), Some(b'=')) => 2,
        (_, Some(b'=')) => 1,
        _ => 0,
    };
    let decoded_len = (non_ws_len / 4)
        .checked_mul(3)
        .and_then(|value| value.checked_sub(padding))
        .ok_or_else(|| AcpError::InvalidParams("base64 decoded length overflow".to_owned()))?;
    if decoded_len == 0 {
        return Err(AcpError::InvalidParams(
            "image base64 payload decoded to 0 bytes".to_owned(),
        ));
    }
    if decoded_len > max_decoded_bytes {
        return Err(AcpError::InvalidParams(format!(
            "image exceeds maximum decoded size ({decoded_len} > {max_decoded_bytes} bytes)"
        )));
    }

    let mut output = Vec::with_capacity(decoded_len);
    let total_chunks = non_ws_len / 4;
    let mut chunk_idx = 0usize;
    let mut quartet = [0u8; 4];
    let mut quartet_len = 0usize;

    for byte in input.bytes() {
        if matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        if let Some(slot) = quartet.get_mut(quartet_len) {
            *slot = byte;
        }
        quartet_len += 1;
        if quartet_len < 4 {
            continue;
        }
        quartet_len = 0;

        let [b0, b1, b2, b3] = quartet;
        let is_last = chunk_idx + 1 == total_chunks;
        chunk_idx += 1;
        let v0 = decode_b64_digit(b0)?;
        let v1 = decode_b64_digit(b1)?;

        if b2 == b'=' {
            if !is_last || b3 != b'=' {
                return Err(AcpError::InvalidParams(
                    "malformed base64 padding".to_owned(),
                ));
            }
            if (v1 & 0x0F) != 0 {
                return Err(AcpError::InvalidParams(
                    "non-canonical trailing base64 bits".to_owned(),
                ));
            }
            output.push((v0 << 2) | (v1 >> 4));
        } else if b3 == b'=' {
            if !is_last {
                return Err(AcpError::InvalidParams(
                    "malformed base64 padding".to_owned(),
                ));
            }
            let v2 = decode_b64_digit(b2)?;
            if (v2 & 0x03) != 0 {
                return Err(AcpError::InvalidParams(
                    "non-canonical trailing base64 bits".to_owned(),
                ));
            }
            output.push((v0 << 2) | (v1 >> 4));
            output.push((v1 << 4) | (v2 >> 2));
        } else {
            let v2 = decode_b64_digit(b2)?;
            let v3 = decode_b64_digit(b3)?;
            output.push((v0 << 2) | (v1 >> 4));
            output.push((v1 << 4) | (v2 >> 2));
            output.push((v2 << 6) | v3);
        }
    }

    debug_assert_eq!(output.len(), decoded_len);
    Ok(output)
}

fn decode_b64_digit(byte: u8) -> Result<u8, AcpError> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(AcpError::InvalidParams(
            "invalid character in base64 image payload".to_owned(),
        )),
    }
}

/// Decode all image blocks (`type: "image"` and image-typed `type: "resource"` blobs) from
/// [`PromptParams`] into verified [`DecodedPromptImage`]s, enforcing [`AcpImageLimits`].
pub fn decode_prompt_images(
    params: &PromptParams,
    limits: &AcpImageLimits,
    uri_resolver: Option<&dyn AcpImageUriResolver>,
) -> Result<Vec<DecodedPromptImage>, AcpError> {
    let mut decoded = Vec::new();
    for block in &params.prompt {
        match block {
            AcpPromptContent::Image {
                data,
                mime_type,
                uri,
            } => {
                if decoded.len() >= limits.max_images_per_prompt {
                    return Err(AcpError::InvalidParams(format!(
                        "prompt exceeds maximum image count ({})",
                        limits.max_images_per_prompt
                    )));
                }
                let img = decode_image_fields(
                    data.as_deref(),
                    mime_type.as_deref(),
                    uri.as_deref(),
                    limits.max_decoded_bytes,
                    uri_resolver,
                )?;
                decoded.push(img);
            }
            AcpPromptContent::Resource {
                resource: Some(embedded),
                ..
            } if embedded.is_image_blob() => {
                if decoded.len() >= limits.max_images_per_prompt {
                    return Err(AcpError::InvalidParams(format!(
                        "prompt exceeds maximum image count ({})",
                        limits.max_images_per_prompt
                    )));
                }
                let img = decode_image_fields(
                    embedded.blob.as_deref(),
                    embedded.mime_type.as_deref(),
                    Some(embedded.uri.as_str()),
                    limits.max_decoded_bytes,
                    uri_resolver,
                )?;
                decoded.push(img);
            }
            AcpPromptContent::Text { .. }
            | AcpPromptContent::Resource { .. }
            | AcpPromptContent::ResourceLink { .. } => {}
        }
    }
    Ok(decoded)
}

/// Convert [`PromptParams`] into canonical [`oms_contracts::ContentBlock`]s (`Text` + `ImageRef`)
/// alongside the decoded image payloads.
pub fn prompt_to_content_blocks(
    params: &PromptParams,
    limits: &AcpImageLimits,
    uri_resolver: Option<&dyn AcpImageUriResolver>,
) -> Result<(Vec<ContentBlock>, Vec<DecodedPromptImage>), AcpError> {
    let images = decode_prompt_images(params, limits, uri_resolver)?;
    let mut blocks = Vec::new();
    let text = params.combined_text();
    if !text.is_empty() {
        blocks.push(ContentBlock::Text { text });
    }
    for image in &images {
        blocks.push(image.to_content_block());
    }
    Ok((blocks, images))
}

fn decode_image_fields(
    data: Option<&str>,
    mime_type: Option<&str>,
    uri: Option<&str>,
    max_decoded_bytes: usize,
    uri_resolver: Option<&dyn AcpImageUriResolver>,
) -> Result<DecodedPromptImage, AcpError> {
    if let Some(raw_data) = data {
        if let Some(raw_uri) = uri {
            if raw_uri.len() > MAX_ACP_IMAGE_URI_LEN {
                return Err(AcpError::InvalidParams(format!(
                    "image URI exceeds max length {MAX_ACP_IMAGE_URI_LEN}"
                )));
            }
        }
        let trimmed = raw_data.trim();
        if trimmed.starts_with("data:") {
            return decode_data_uri(trimmed, mime_type, uri, max_decoded_bytes);
        }
        let declared_mime = mime_type.ok_or_else(|| {
            AcpError::InvalidParams("base64 image block requires `mimeType`".to_owned())
        })?;
        let media_type = normalize_image_mime_type(declared_mime)?;
        let bytes = decode_bounded_base64(trimmed, max_decoded_bytes)?;
        let digest = ContentDigest::sha256_of(&bytes);
        let blob_ref = BlobRef::from_sha256_digest(&digest);
        return Ok(DecodedPromptImage {
            media_type,
            bytes,
            digest,
            blob_ref,
            source_uri: uri.map(str::to_owned),
        });
    }

    let raw_uri = uri.ok_or_else(|| {
        AcpError::InvalidParams("image block requires either `data` or `uri`".to_owned())
    })?;
    let trimmed_uri = raw_uri.trim();

    // `data:` URIs carry inline base64 payloads bounded by `max_decoded_bytes` (not the 4 KiB
    // reference URI cap) so multi-kilobyte up to 1 MiB images decode cleanly.
    if trimmed_uri.starts_with("data:") {
        return decode_data_uri(trimmed_uri, mime_type, None, max_decoded_bytes);
    }

    if raw_uri.len() > MAX_ACP_IMAGE_URI_LEN {
        return Err(AcpError::InvalidParams(format!(
            "image URI exceeds max length {MAX_ACP_IMAGE_URI_LEN}"
        )));
    }

    if trimmed_uri.starts_with(BlobRef::SHA256_PREFIX) {
        let declared_mime = mime_type.ok_or_else(|| {
            AcpError::InvalidParams("blob image reference requires `mimeType`".to_owned())
        })?;
        let media_type = normalize_image_mime_type(declared_mime)?;
        let blob_ref = BlobRef::new(trimmed_uri)
            .map_err(|error| AcpError::InvalidParams(format!("invalid blob ref: {error}")))?;
        let digest = blob_ref
            .sha256_digest()
            .map_err(|error| AcpError::InvalidParams(format!("invalid blob digest: {error}")))?
            .ok_or_else(|| {
                AcpError::InvalidParams("image blob reference missing sha256 digest".to_owned())
            })?;
        return Ok(DecodedPromptImage {
            media_type,
            bytes: Vec::new(),
            digest,
            blob_ref,
            source_uri: Some(trimmed_uri.to_owned()),
        });
    }

    if let Some(resolver) = uri_resolver {
        let (inferred_mime, bytes) = resolver.resolve_image_uri(trimmed_uri, max_decoded_bytes)?;
        if bytes.is_empty() {
            return Err(AcpError::InvalidParams(
                "resolved image URI produced 0 bytes".to_owned(),
            ));
        }
        if bytes.len() > max_decoded_bytes {
            return Err(AcpError::InvalidParams(format!(
                "image exceeds maximum decoded size ({} > {max_decoded_bytes} bytes)",
                bytes.len()
            )));
        }
        let media_type = match mime_type {
            Some(declared) => normalize_image_mime_type(declared)?,
            None => normalize_image_mime_type(&inferred_mime)?,
        };
        let digest = ContentDigest::sha256_of(&bytes);
        let blob_ref = BlobRef::from_sha256_digest(&digest);
        return Ok(DecodedPromptImage {
            media_type,
            bytes,
            digest,
            blob_ref,
            source_uri: Some(trimmed_uri.to_owned()),
        });
    }

    Err(AcpError::InvalidParams(format!(
        "unsupported or unconfined image URI `{trimmed_uri}` (only base64, `data:` URI, or `blob:sha256:` references are permitted without a confined resolver)"
    )))
}

fn decode_data_uri(
    raw: &str,
    declared_mime: Option<&str>,
    source_uri: Option<&str>,
    max_decoded_bytes: usize,
) -> Result<DecodedPromptImage, AcpError> {
    let body = raw
        .strip_prefix("data:")
        .ok_or_else(|| AcpError::InvalidParams("expected `data:` URI".to_owned()))?;
    let (header, payload) = body
        .split_once(',')
        .ok_or_else(|| AcpError::InvalidParams("malformed `data:` URI missing `,`".to_owned()))?;
    if header.len() > MAX_DATA_URI_HEADER_LEN {
        return Err(AcpError::InvalidParams(format!(
            "`data:` URI header exceeds max length {MAX_DATA_URI_HEADER_LEN}"
        )));
    }
    let mime_part = header.strip_suffix(";base64").ok_or_else(|| {
        AcpError::InvalidParams("only `;base64` image `data:` URIs are supported".to_owned())
    })?;
    let uri_mime = normalize_image_mime_type(mime_part)?;
    if let Some(declared) = declared_mime {
        let normalized_declared = normalize_image_mime_type(declared)?;
        if normalized_declared != uri_mime {
            return Err(AcpError::InvalidParams(format!(
                "image mimeType `{normalized_declared}` does not match data URI `{uri_mime}`"
            )));
        }
    }
    let bytes = decode_bounded_base64(payload, max_decoded_bytes)?;
    let digest = ContentDigest::sha256_of(&bytes);
    let blob_ref = BlobRef::from_sha256_digest(&digest);
    Ok(DecodedPromptImage {
        media_type: uri_mime,
        bytes,
        digest,
        blob_ref,
        source_uri: source_uri.map(str::to_owned),
    })
}

fn infer_mime_from_extension(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        "bmp" => Some("image/bmp"),
        "avif" => Some("image/avif"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_base64_decodes_valid_payloads_and_rejects_oversized_or_corrupt() {
        // "hello" -> "aGVsbG8="
        assert_eq!(decode_bounded_base64("aGVsbG8=", 16).unwrap(), b"hello");
        // "hi" -> "aGk="
        assert_eq!(decode_bounded_base64("aGk=", 16).unwrap(), b"hi");
        // "cat" -> "Y2F0"
        assert_eq!(decode_bounded_base64("Y2F0", 16).unwrap(), b"cat");
        // Rejects oversized BEFORE allocating full output
        assert!(decode_bounded_base64("aGVsbG8=", 4).is_err());
        // Rejects malformed padding and invalid characters
        assert!(decode_bounded_base64("aGVsbG8", 16).is_err());
        assert!(decode_bounded_base64("@@@@", 16).is_err());
        assert!(decode_bounded_base64("aGVs=G8=", 16).is_err());
        assert!(decode_bounded_base64("", 16).is_err());
    }
}
