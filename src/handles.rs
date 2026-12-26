//! Durable persistence for ACP session & workspace handle remaps across `session/resume`
//! and `session/load` restarts (`acp-session-handles.json`, `CS-34`, `CS-37`).
//!
//! When an extension or runtime replaces the durable session or remaps a workspace handle behind
//! a stable ACP protocol session handle, [`AcpSessionHandleStore`] records the remap atomically
//! on disk so subsequent `session/resume` or `session/load` requests using the original protocol
//! handle transparently resolve the latest durable session and workspace handle.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use oms_contracts::ResourceHandleId;
use oms_platform_fs_safe::{ConfinedRoot, FsSafeError};
use oms_platform_user::private;
use oms_sdk::{Clock, SystemClock};
use serde::{Deserialize, Serialize};

use crate::protocol::AcpError;

/// Default filename used for persisted ACP session handle remaps.
pub const ACP_SESSION_HANDLES_FILENAME: &str = "acp-session-handles.json";

/// Hard upper bound on persisted handle entries (`CS-37`).
pub const MAX_PERSISTED_SESSION_HANDLES: usize = 4_096;

/// Hard upper bound on the on-disk handle store JSON file size (1 MiB, `CS-37`).
pub const MAX_HANDLE_STORE_FILE_BYTES: u64 = 1024 * 1024;

/// Maximum hops allowed while following chained handle remaps before failing closed on a cycle.
const MAX_REMAP_HOPS: usize = 8;

/// Persisted schema version supported by [`AcpSessionHandleStore`].
const HANDLE_STORE_SCHEMA_VERSION: u32 = 1;

/// Maximum byte length of a persisted workspace `cwd` string (`CS-37`).
const MAX_REMAP_CWD_BYTES: usize = 4096;

/// Persisted remap record bound to an ACP protocol session handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpSessionHandleEntry {
    /// Current durable session ID behind the stable ACP handle.
    pub target_session_id: String,
    /// Optional opaque workspace [`ResourceHandleId`] bound to the resumed session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_handle: Option<ResourceHandleId>,
    /// Optional remapped workspace working directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Timestamp (Unix ms) when this remap entry was last updated.
    pub updated_at_unix_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedHandleMap {
    version: u32,
    #[serde(default)]
    handles: BTreeMap<String, AcpSessionHandleEntry>,
}

/// Thread-safe, optionally file-backed store for ACP session & workspace handle remaps.
pub struct AcpSessionHandleStore {
    path: Option<PathBuf>,
    entries: Mutex<BTreeMap<String, AcpSessionHandleEntry>>,
    clock: Option<Arc<dyn Clock>>,
}

impl fmt::Debug for AcpSessionHandleStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AcpSessionHandleStore")
            .field("path", &self.path)
            .field("entry_count", &self.len())
            .finish_non_exhaustive()
    }
}

impl Default for AcpSessionHandleStore {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl AcpSessionHandleStore {
    /// Create an in-memory-only handle remap store (useful for ephemeral sessions/tests).
    pub const fn in_memory() -> Self {
        Self {
            path: None,
            entries: Mutex::new(BTreeMap::new()),
            clock: None,
        }
    }

    /// Open (or create on first write) a file-backed handle remap store at `path`.
    ///
    /// Existing valid JSON entries are loaded immediately via a confined bounded read; corrupted,
    /// symlinked, wrong-version, or oversized files fail closed (`CS-34`, `CS-37`).
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, AcpError> {
        let path = path.into();
        let _ = split_store_path(&path)?;
        let entries = read_handle_file(&path)?;
        Ok(Self {
            path: Some(path),
            entries: Mutex::new(entries),
            clock: None,
        })
    }

    /// Override the [`Clock`] used for `updated_at_unix_ms` timestamps (`CS-20`).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<String, AcpSessionHandleEntry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Persist a handle remap (`protocol_handle -> target_session_id` + optional workspace handle/cwd).
    pub fn record_remap(
        &self,
        protocol_handle: impl Into<String>,
        target_session_id: impl Into<String>,
        workspace_handle: Option<ResourceHandleId>,
        cwd: Option<String>,
    ) -> Result<AcpSessionHandleEntry, AcpError> {
        let handle = protocol_handle.into();
        let target = target_session_id.into();
        validate_handle_id("protocol_handle", &handle)?;
        validate_handle_id("target_session_id", &target)?;
        validate_optional_cwd(cwd.as_deref())?;

        let updated_at_unix_ms = self
            .clock
            .as_deref()
            .map_or_else(|| SystemClock.now_unix_ms(), Clock::now_unix_ms);
        let entry = AcpSessionHandleEntry {
            target_session_id: target,
            workspace_handle,
            cwd,
            updated_at_unix_ms,
        };

        let mut guard = self.lock();
        if !guard.contains_key(&handle) && guard.len() >= MAX_PERSISTED_SESSION_HANDLES {
            return Err(AcpError::InvalidParams(format!(
                "persisted session handle limit ({MAX_PERSISTED_SESSION_HANDLES}) exceeded"
            )));
        }
        let previous = guard.insert(handle.clone(), entry.clone());
        if let Some(path) = &self.path {
            if let Err(error) = write_handle_file(path, &guard) {
                match previous {
                    Some(prior) => {
                        guard.insert(handle, prior);
                    }
                    None => {
                        guard.remove(&handle);
                    }
                }
                return Err(error);
            }
        }
        Ok(entry)
    }

    /// Remove a handle remap entry, persisting the deletion when file-backed.
    pub fn remove(&self, protocol_handle: &str) -> Result<bool, AcpError> {
        let mut guard = self.lock();
        let Some(removed) = guard.remove(protocol_handle) else {
            return Ok(false);
        };
        if let Some(path) = &self.path {
            if let Err(error) = write_handle_file(path, &guard) {
                guard.insert(protocol_handle.to_owned(), removed);
                return Err(error);
            }
        }
        Ok(true)
    }

    /// Look up the direct entry for `protocol_handle`, if recorded.
    pub fn get(&self, protocol_handle: &str) -> Option<AcpSessionHandleEntry> {
        self.lock().get(protocol_handle).cloned()
    }

    /// Follow chained handle remaps starting at `protocol_handle` with strict cycle detection.
    ///
    /// Returns `Ok(None)` when no remap exists for `protocol_handle`, `Ok(Some(resolved))` with
    /// the final target session and most recent workspace handle/cwd, or `Err(AcpError::InvalidParams)`
    /// if a remap cycle or excessive chain depth is detected (`CS-34`).
    pub fn resolve(
        &self,
        protocol_handle: &str,
    ) -> Result<Option<AcpSessionHandleEntry>, AcpError> {
        let guard = self.lock();
        let Some(first) = guard.get(protocol_handle) else {
            return Ok(None);
        };

        let mut current = first.clone();
        // A direct self-mapping stores workspace handle / cwd metadata for `protocol_handle`
        // without aliasing to a different session ID.
        if current.target_session_id == protocol_handle {
            return Ok(Some(current));
        }

        let mut visited = BTreeSet::new();
        visited.insert(protocol_handle.to_owned());

        for _ in 0..MAX_REMAP_HOPS {
            if !visited.insert(current.target_session_id.clone()) {
                return Err(AcpError::InvalidParams(format!(
                    "cycle detected in persisted ACP session handle remap for `{protocol_handle}`"
                )));
            }
            let Some(next) = guard.get(&current.target_session_id) else {
                return Ok(Some(current));
            };
            // Stop cleanly if the target itself only stores self-metadata (target == itself).
            let merged_workspace = next
                .workspace_handle
                .clone()
                .or_else(|| current.workspace_handle.clone());
            let merged_cwd = next.cwd.clone().or_else(|| current.cwd.clone());
            let next_target = next.target_session_id.clone();
            let same_target = next_target == current.target_session_id;
            current = AcpSessionHandleEntry {
                target_session_id: next_target,
                workspace_handle: merged_workspace,
                cwd: merged_cwd,
                updated_at_unix_ms: next.updated_at_unix_ms.max(current.updated_at_unix_ms),
            };
            if same_target {
                return Ok(Some(current));
            }
        }

        Err(AcpError::InvalidParams(format!(
            "ACP session handle remap chain exceeded max hops ({MAX_REMAP_HOPS}) for `{protocol_handle}`"
        )))
    }

    /// Return the number of persisted handle entries.
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Returns `true` when no remaps are stored.
    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }
}

fn validate_handle_id(field: &str, value: &str) -> Result<(), AcpError> {
    if value.is_empty() || value.len() > 256 {
        return Err(AcpError::InvalidParams(format!(
            "{field} length must be 1..=256 bytes"
        )));
    }
    if value.trim() != value || value.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(AcpError::InvalidParams(format!(
            "{field} must not contain control characters or surrounding whitespace"
        )));
    }
    Ok(())
}

fn validate_optional_cwd(cwd: Option<&str>) -> Result<(), AcpError> {
    if let Some(dir) = cwd {
        if dir.is_empty() || dir.len() > MAX_REMAP_CWD_BYTES || dir.bytes().any(|byte| byte == 0) {
            return Err(AcpError::InvalidParams(format!(
                "workspace remap cwd must be 1..={MAX_REMAP_CWD_BYTES} non-NUL bytes"
            )));
        }
    }
    Ok(())
}

fn split_store_path(path: &Path) -> Result<(&Path, &str), AcpError> {
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            AcpError::InvalidParams(format!(
                "handle store path `{}` must end with a valid UTF-8 file name",
                path.display()
            ))
        })?;
    Ok((parent, file_name))
}

fn read_handle_file(path: &Path) -> Result<BTreeMap<String, AcpSessionHandleEntry>, AcpError> {
    let (parent, file_name) = split_store_path(path)?;
    let root = match ConfinedRoot::open(parent) {
        Ok(root) => root,
        Err(FsSafeError::NotFound { .. }) => return Ok(BTreeMap::new()),
        Err(error) => {
            return Err(AcpError::Io(format!(
                "failed opening handle store directory `{}`: {error}",
                parent.display()
            )));
        }
    };
    let max_bytes = usize::try_from(MAX_HANDLE_STORE_FILE_BYTES).unwrap_or(1024 * 1024);
    let bounded = match root.read_file_bounded(file_name, max_bytes) {
        Ok(read) => read,
        Err(FsSafeError::NotFound { .. }) => return Ok(BTreeMap::new()),
        Err(error) => {
            return Err(AcpError::Io(format!(
                "failed reading handle store `{}`: {error}",
                path.display()
            )));
        }
    };
    if bounded.truncated {
        return Err(AcpError::InvalidParams(format!(
            "handle store exceeds maximum file size (> {MAX_HANDLE_STORE_FILE_BYTES} bytes)"
        )));
    }
    let parsed: PersistedHandleMap = serde_json::from_slice(&bounded.bytes).map_err(|error| {
        AcpError::InvalidParams(format!("corrupted ACP handle store JSON: {error}"))
    })?;
    if parsed.version != HANDLE_STORE_SCHEMA_VERSION {
        return Err(AcpError::InvalidParams(format!(
            "unsupported ACP handle store version {} (expected {HANDLE_STORE_SCHEMA_VERSION})",
            parsed.version
        )));
    }
    if parsed.handles.len() > MAX_PERSISTED_SESSION_HANDLES {
        return Err(AcpError::InvalidParams(format!(
            "handle store entry count {} exceeds limit {MAX_PERSISTED_SESSION_HANDLES}",
            parsed.handles.len()
        )));
    }
    for (key, entry) in &parsed.handles {
        validate_handle_id("protocol_handle", key)?;
        validate_handle_id("target_session_id", &entry.target_session_id)?;
        validate_optional_cwd(entry.cwd.as_deref())?;
    }
    Ok(parsed.handles)
}

fn write_handle_file(
    path: &Path,
    entries: &BTreeMap<String, AcpSessionHandleEntry>,
) -> Result<(), AcpError> {
    let payload = PersistedHandleMap {
        version: HANDLE_STORE_SCHEMA_VERSION,
        handles: entries.clone(),
    };
    let encoded = serde_json::to_vec_pretty(&payload)
        .map_err(|error| AcpError::Io(format!("failed serializing handle store: {error}")))?;
    let encoded_len = u64::try_from(encoded.len()).unwrap_or(u64::MAX);
    if encoded_len > MAX_HANDLE_STORE_FILE_BYTES {
        return Err(AcpError::InvalidParams(format!(
            "handle store serialized size ({encoded_len} bytes) exceeds maximum file size ({MAX_HANDLE_STORE_FILE_BYTES} bytes)"
        )));
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            private::create_dir_all(parent).map_err(|error| {
                AcpError::Io(format!(
                    "failed creating private handle store parent dir `{}`: {error}",
                    parent.display()
                ))
            })?;
        }
    }
    private::replace_file(path, &encoded).map_err(|error| {
        AcpError::Io(format!(
            "failed atomically committing handle store `{}`: {error}",
            path.display()
        ))
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn handle_store_persists_remaps_and_detects_cycles() {
        let unique = format!(
            "oms-acp-handles-test-{}-{}",
            std::process::id(),
            SystemClock.now_unix_ms()
        );
        let dir = std::env::temp_dir().join(unique);
        let path = dir.join(ACP_SESSION_HANDLES_FILENAME);

        let store = AcpSessionHandleStore::open(&path).unwrap();
        let ws = ResourceHandleId::new("ws-remapped-42").unwrap();
        store
            .record_remap(
                "session:1",
                "session:9",
                Some(ws.clone()),
                Some("/workspace/new".to_owned()),
            )
            .unwrap();
        drop(store);

        let reloaded = AcpSessionHandleStore::open(&path).unwrap();
        let resolved = reloaded.resolve("session:1").unwrap().unwrap();
        assert_eq!(resolved.target_session_id, "session:9");
        assert_eq!(resolved.workspace_handle, Some(ws));
        assert_eq!(resolved.cwd.as_deref(), Some("/workspace/new"));

        // Introduce a cycle: session:9 -> session:1
        reloaded
            .record_remap("session:9", "session:1", None, None)
            .unwrap();
        assert!(reloaded.resolve("session:1").is_err());

        drop(reloaded);
        fs::remove_dir_all(&dir).unwrap();
    }
}
