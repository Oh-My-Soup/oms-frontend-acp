//! Per-session attenuated ACP `mcpServers` launch configuration (`R13`, `R16`, `R19`, `CS-34`,
//! `CS-37`).
//!
//! Enforces:
//! - Kernel non-amplification via [`oms_kernel::delegate_capabilities`] (`G_mcp ⊆ G_session`).
//! - Hard ban on delegating `secret_use` or transitive `delegate` rights to MCP launches.
//! - Secret redaction in `Debug` output for all environment variables and HTTP headers (`R19`).
//! - Stripping of dangerous loader/injection environment variables on stdio launches.
//! - Fail-closed rejection of unsupported transports (such as experimental `type: "acp"`) and
//!   malformed or credential-bearing URLs.

use std::{collections::BTreeSet, fmt};

use oms_kernel::{CapFlags, CapabilitySet, ResourceScope, delegate_capabilities};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::protocol::AcpError;

/// Hard maximum MCP servers accepted per ACP session launch (`CS-37`).
pub const MAX_MCP_SERVERS_PER_SESSION: usize = 32;

/// Hard maximum env/header entries per MCP server specification (`CS-37`).
pub const MAX_MCP_ENTRIES_PER_SERVER: usize = 64;

/// Hard maximum arguments per stdio MCP server (`CS-37`).
pub const MAX_MCP_ARGS_PER_SERVER: usize = 64;

/// Hard maximum byte length of an MCP server name (`CS-37`).
pub const MAX_MCP_SERVER_NAME_LEN: usize = 128;

/// Hard maximum byte length of an MCP command, argument, or URL (`CS-37`).
pub const MAX_MCP_VALUE_LEN: usize = 4096;

/// Dangerous process-injection environment variable names stripped from stdio MCP launches
/// unless explicitly allow-listed.
const BLOCKED_STDIO_ENV_VARS: &[&str] = &[
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
    "NODE_OPTIONS",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "RUBYOPT",
    "PERL5OPT",
    "BASH_ENV",
    "ENV",
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
];

/// Single environment variable or HTTP header entry whose value is ALWAYS redacted in `Debug`
/// (`CS-54`, `CS-56`, `R19`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcpNameValue {
    pub name: String,
    pub value: String,
}

impl fmt::Debug for AcpNameValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AcpNameValue")
            .field("name", &self.name)
            .field("value", &"[REDACTED]")
            .finish()
    }
}

/// Parsed ACP `mcpServers` entry matching the ACP protocol specification.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AcpMcpServerSpec {
    Stdio {
        name: String,
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: Vec<AcpNameValue>,
    },
    Http {
        name: String,
        url: String,
        #[serde(default)]
        headers: Vec<AcpNameValue>,
    },
    Sse {
        name: String,
        url: String,
        #[serde(default)]
        headers: Vec<AcpNameValue>,
    },
}

impl AcpMcpServerSpec {
    /// Return the server name.
    pub fn name(&self) -> &str {
        match self {
            Self::Stdio { name, .. } | Self::Http { name, .. } | Self::Sse { name, .. } => name,
        }
    }

    /// Return the transport tag (`"stdio"`, `"http"`, or `"sse"`).
    pub const fn transport(&self) -> &'static str {
        match self {
            Self::Stdio { .. } => "stdio",
            Self::Http { .. } => "http",
            Self::Sse { .. } => "sse",
        }
    }

    /// Parse a raw JSON value from `session/new|load|resume|fork.mcpServers`, supporting the ACP
    /// convention where a stdio server may omit `"type": "stdio"` when `"command"` is present.
    pub fn from_wire_value(raw: &Value) -> Result<Self, AcpError> {
        let Some(obj) = raw.as_object() else {
            return Err(AcpError::InvalidParams(
                "each mcpServers entry must be a JSON object".to_owned(),
            ));
        };
        if let Some(kind) = obj.get("type").and_then(Value::as_str) {
            if !matches!(kind, "stdio" | "http" | "sse") {
                return Err(AcpError::InvalidParams(format!(
                    "unsupported MCP server transport `{kind}`"
                )));
            }
            return serde_json::from_value(raw.clone()).map_err(|error| {
                AcpError::InvalidParams(format!("invalid MCP server config: {error}"))
            });
        }
        if obj.contains_key("command") {
            let mut normalized = obj.clone();
            normalized.insert("type".to_owned(), Value::String("stdio".to_owned()));
            return serde_json::from_value(Value::Object(normalized)).map_err(|error| {
                AcpError::InvalidParams(format!("invalid stdio MCP server config: {error}"))
            });
        }
        Err(AcpError::InvalidParams(
            "MCP server entry requires `type` (`stdio`|`http`|`sse`) or `command`".to_owned(),
        ))
    }
}

impl fmt::Debug for AcpMcpServerSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stdio {
                name,
                command,
                args,
                env,
            } => formatter
                .debug_struct("AcpMcpServerSpec::Stdio")
                .field("name", name)
                .field("command", command)
                .field("args_count", &args.len())
                .field("env", env)
                .finish(),
            Self::Http { name, url, headers } => formatter
                .debug_struct("AcpMcpServerSpec::Http")
                .field("name", name)
                .field("url", url)
                .field("headers", headers)
                .finish(),
            Self::Sse { name, url, headers } => formatter
                .debug_struct("AcpMcpServerSpec::Sse")
                .field("name", name)
                .field("url", url)
                .field("headers", headers)
                .finish(),
        }
    }
}

/// Transport allow flags for per-session MCP launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcpMcpTransportPolicy {
    pub stdio: bool,
    pub http: bool,
    pub sse: bool,
}

impl Default for AcpMcpTransportPolicy {
    fn default() -> Self {
        Self {
            stdio: true,
            http: true,
            sse: true,
        }
    }
}

/// Filesystem delegation mode granted to stdio MCP servers (bounded by session authority).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AcpMcpFsDelegation {
    /// No filesystem capabilities delegated.
    None,
    /// Delegate read-only workspace access when the session holds `fs_read`.
    #[default]
    ReadOnly,
    /// Delegate read+write workspace access when the session holds both `fs_read` and `fs_write`.
    ReadWrite,
}

/// Security policy governing per-session MCP server attenuation (`R13`, `R16`, `CS-34`).
#[derive(Debug, Clone)]
pub struct AcpMcpAttenuationPolicy {
    pub max_servers: usize,
    pub transports: AcpMcpTransportPolicy,
    /// Allow `http://localhost` / `http://127.0.0.1` / `http://[::1]` for local development.
    pub allow_loopback_http: bool,
    /// Optional allow-list of MCP server names (`None` allows any valid name).
    pub allowed_server_names: Option<BTreeSet<String>>,
    /// Optional allow-list of stdio executable names (`None` allows any valid command).
    pub allowed_stdio_commands: Option<BTreeSet<String>>,
    /// Optional allow-list of URL prefixes/origins for HTTP/SSE servers.
    pub allowed_origins: Option<BTreeSet<String>>,
    /// Filesystem delegation policy for stdio MCP servers (defaults to [`AcpMcpFsDelegation::ReadOnly`]).
    pub fs_delegation: AcpMcpFsDelegation,
}

impl Default for AcpMcpAttenuationPolicy {
    fn default() -> Self {
        Self {
            max_servers: MAX_MCP_SERVERS_PER_SESSION,
            transports: AcpMcpTransportPolicy::default(),
            allow_loopback_http: true,
            allowed_server_names: None,
            allowed_stdio_commands: None,
            allowed_origins: None,
            fs_delegation: AcpMcpFsDelegation::ReadOnly,
        }
    }
}

/// Verified, attenuated per-session MCP server launch entry strictly satisfying `G_mcp ⊆ G_session`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttenuatedMcpServer {
    pub spec: AcpMcpServerSpec,
    /// Attenuated kernel capability set (`G_mcp ⊆ G_session`, never holds `secret_use` or `delegate`).
    pub effective_capabilities: CapabilitySet,
    /// Environment variable names stripped as dangerous loader/injection variables.
    pub stripped_env_vars: Vec<String>,
}

/// Sanitized reason a requested MCP server was rejected during per-session attenuation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RejectedMcpServer {
    pub name: String,
    pub reason: String,
}

/// Outcome of attenuating a session's `mcpServers` list against session authority and policy.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AcpMcpAttenuationReport {
    pub accepted: Vec<AttenuatedMcpServer>,
    pub rejected: Vec<RejectedMcpServer>,
}

/// Parse, validate, and attenuate a session's `mcpServers` launch list against `session_authority`
/// (`G_session`) via [`oms_kernel::delegate_capabilities`] (`G_mcp ⊆ G_session`).
///
/// Structural/schema violations (non-object entries, unsupported transport, duplicate names,
/// exceeding server bounds) return `Err(AcpError::InvalidParams)`.
/// Authority or policy denials are recorded in [`AcpMcpAttenuationReport::rejected`] without ever
/// leaking raw env/header secret values.
pub fn attenuate_mcp_servers(
    raw_servers: &[Value],
    session_authority: &CapabilitySet,
    policy: &AcpMcpAttenuationPolicy,
) -> Result<AcpMcpAttenuationReport, AcpError> {
    let limit = policy.max_servers.min(MAX_MCP_SERVERS_PER_SESSION);
    if raw_servers.len() > limit {
        return Err(AcpError::InvalidParams(format!(
            "mcpServers count {} exceeds per-session limit {limit}",
            raw_servers.len()
        )));
    }

    let mut seen_names = BTreeSet::new();
    let mut report = AcpMcpAttenuationReport::default();

    for raw in raw_servers {
        let spec = AcpMcpServerSpec::from_wire_value(raw)?;
        validate_server_name(spec.name())?;
        if !seen_names.insert(spec.name().to_owned()) {
            return Err(AcpError::InvalidParams(format!(
                "duplicate MCP server name `{}`",
                spec.name()
            )));
        }

        if let Some(allowed) = &policy.allowed_server_names {
            if !allowed.contains(spec.name()) {
                report.rejected.push(RejectedMcpServer {
                    name: spec.name().to_owned(),
                    reason: "server name is not in the session MCP allow-list".to_owned(),
                });
                continue;
            }
        }

        match attenuate_single_server(spec, session_authority, policy)? {
            Ok(attenuated) => report.accepted.push(attenuated),
            Err(rejected) => report.rejected.push(rejected),
        }
    }

    Ok(report)
}

fn attenuate_single_server(
    spec: AcpMcpServerSpec,
    session_authority: &CapabilitySet,
    policy: &AcpMcpAttenuationPolicy,
) -> Result<Result<AttenuatedMcpServer, RejectedMcpServer>, AcpError> {
    let server_name = spec.name().to_owned();
    let mut stripped_env_vars = Vec::new();
    let (sanitized_spec, requested_flags) = match spec {
        AcpMcpServerSpec::Stdio {
            name,
            command,
            args,
            env,
        } => {
            validate_bounded_text("command", &command)?;
            if args.len() > MAX_MCP_ARGS_PER_SERVER {
                return Err(AcpError::InvalidParams(format!(
                    "MCP server `{name}` exceeds max args ({MAX_MCP_ARGS_PER_SERVER})"
                )));
            }
            for arg in &args {
                validate_bounded_text("arg", arg)?;
            }
            validate_name_values(&name, &env)?;

            if !policy.transports.stdio {
                return Ok(Err(RejectedMcpServer {
                    name,
                    reason: "stdio MCP transport disabled by session policy".to_owned(),
                }));
            }
            if let Some(allowed_cmds) = &policy.allowed_stdio_commands {
                if !allowed_cmds.contains(&command) {
                    return Ok(Err(RejectedMcpServer {
                        name,
                        reason: format!(
                            "stdio command `{command}` is not permitted by session allow-list"
                        ),
                    }));
                }
            }

            let mut safe_env = Vec::with_capacity(env.len());
            for entry in env {
                let upper = entry.name.to_ascii_uppercase();
                if BLOCKED_STDIO_ENV_VARS.contains(&upper.as_str()) {
                    stripped_env_vars.push(entry.name);
                } else {
                    safe_env.push(entry);
                }
            }

            let delegate_fs_read = matches!(
                policy.fs_delegation,
                AcpMcpFsDelegation::ReadOnly | AcpMcpFsDelegation::ReadWrite
            );
            let delegate_fs_write = matches!(policy.fs_delegation, AcpMcpFsDelegation::ReadWrite);
            let flags = CapFlags {
                process_spawn: true,
                fs_read: delegate_fs_read && session_authority.flags.fs_read,
                fs_write: delegate_fs_write && session_authority.flags.fs_write,
                ..CapFlags::empty()
            };
            (
                AcpMcpServerSpec::Stdio {
                    name,
                    command,
                    args,
                    env: safe_env,
                },
                flags,
            )
        }
        AcpMcpServerSpec::Http { name, url, headers } => {
            validate_name_values(&name, &headers)?;
            if !policy.transports.http {
                return Ok(Err(RejectedMcpServer {
                    name,
                    reason: "http MCP transport disabled by session policy".to_owned(),
                }));
            }
            if let Err(reason) = validate_mcp_url(&url, policy) {
                return Ok(Err(RejectedMcpServer { name, reason }));
            }
            let flags = CapFlags {
                network_connect: true,
                ..CapFlags::empty()
            };
            (AcpMcpServerSpec::Http { name, url, headers }, flags)
        }
        AcpMcpServerSpec::Sse { name, url, headers } => {
            validate_name_values(&name, &headers)?;
            if !policy.transports.sse {
                return Ok(Err(RejectedMcpServer {
                    name,
                    reason: "sse MCP transport disabled by session policy".to_owned(),
                }));
            }
            if let Err(reason) = validate_mcp_url(&url, policy) {
                return Ok(Err(RejectedMcpServer { name, reason }));
            }
            let flags = CapFlags {
                network_connect: true,
                ..CapFlags::empty()
            };
            (AcpMcpServerSpec::Sse { name, url, headers }, flags)
        }
    };

    // Never delegate secret_use or transitive delegate to MCP servers; narrow scope strictly to session.
    let requested = CapabilitySet {
        flags: requested_flags,
        resource_scope: session_authority.resource_scope,
        secret_scope: ResourceScope::Empty,
    };

    let effective_capabilities = match delegate_capabilities(session_authority, &requested) {
        Ok(delegated) => delegated,
        Err(error) => {
            return Ok(Err(RejectedMcpServer {
                name: server_name,
                reason: format!("session authority denied MCP delegation ({error:?})"),
            }));
        }
    };
    debug_assert!(effective_capabilities.subset_of(session_authority));
    debug_assert!(!effective_capabilities.flags.secret_use);
    debug_assert!(!effective_capabilities.flags.delegate);

    Ok(Ok(AttenuatedMcpServer {
        spec: sanitized_spec,
        effective_capabilities,
        stripped_env_vars,
    }))
}

fn validate_server_name(name: &str) -> Result<(), AcpError> {
    if name.is_empty() || name.len() > MAX_MCP_SERVER_NAME_LEN {
        return Err(AcpError::InvalidParams(format!(
            "MCP server name length must be 1..={MAX_MCP_SERVER_NAME_LEN}"
        )));
    }
    if name.trim() != name || name.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(AcpError::InvalidParams(
            "MCP server name must not contain control characters or surrounding whitespace"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_bounded_text(field: &str, value: &str) -> Result<(), AcpError> {
    if value.is_empty() || value.len() > MAX_MCP_VALUE_LEN {
        return Err(AcpError::InvalidParams(format!(
            "MCP {field} length must be 1..={MAX_MCP_VALUE_LEN}"
        )));
    }
    if value.bytes().any(|byte| byte == 0) {
        return Err(AcpError::InvalidParams(format!(
            "MCP {field} must not contain NUL bytes"
        )));
    }
    Ok(())
}

fn validate_name_values(server_name: &str, entries: &[AcpNameValue]) -> Result<(), AcpError> {
    if entries.len() > MAX_MCP_ENTRIES_PER_SERVER {
        return Err(AcpError::InvalidParams(format!(
            "MCP server `{server_name}` exceeds max env/header entries ({MAX_MCP_ENTRIES_PER_SERVER})"
        )));
    }
    for entry in entries {
        if entry.name.is_empty()
            || entry.name.len() > 256
            || entry
                .name
                .bytes()
                .any(|byte| byte < 0x20 || byte == 0x7F || byte == b'=')
        {
            return Err(AcpError::InvalidParams(format!(
                "invalid env/header name on MCP server `{server_name}`"
            )));
        }
        if entry.value.len() > MAX_MCP_VALUE_LEN || entry.value.bytes().any(|byte| byte == 0) {
            return Err(AcpError::InvalidParams(format!(
                "invalid env/header value length or NUL byte on MCP server `{server_name}`"
            )));
        }
    }
    Ok(())
}

fn validate_mcp_url(url: &str, policy: &AcpMcpAttenuationPolicy) -> Result<(), String> {
    if url.is_empty() || url.len() > MAX_MCP_VALUE_LEN {
        return Err(format!("URL length must be 1..={MAX_MCP_VALUE_LEN}"));
    }
    if url.bytes().any(|byte| byte <= 0x20 || byte == 0x7F) {
        return Err("URL must not contain whitespace or control characters".to_owned());
    }
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| "URL must include an explicit scheme".to_owned())?;
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return Err("URL is missing a host authority".to_owned());
    }
    if authority.contains('@') {
        return Err("URL must not embed inline credentials (`user:pass@host`)".to_owned());
    }

    let scheme_lower = scheme.to_ascii_lowercase();
    match scheme_lower.as_str() {
        "https" => {}
        "http" => {
            if !policy.allow_loopback_http || !is_loopback_authority(authority) {
                return Err(
                    "plaintext `http://` MCP servers are restricted to loopback origins".to_owned(),
                );
            }
        }
        other => {
            return Err(format!(
                "unsupported URL scheme `{other}` for MCP server (expected https)"
            ));
        }
    }

    if let Some(allowed_origins) = &policy.allowed_origins {
        let origin = format!("{scheme_lower}://{authority}");
        if !allowed_origins
            .iter()
            .any(|allowed| origin.eq_ignore_ascii_case(allowed))
        {
            return Err(format!("origin `{origin}` is not in the MCP allow-list"));
        }
    }
    Ok(())
}

fn is_loopback_authority(authority: &str) -> bool {
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn debug_representation_redacts_env_and_header_secrets() {
        let secret = "sk-super-secret-mcp-token-9999";
        let spec = AcpMcpServerSpec::Http {
            name: "docs".to_owned(),
            url: "https://mcp.example.com/rpc".to_owned(),
            headers: vec![AcpNameValue {
                name: "Authorization".to_owned(),
                value: format!("Bearer {secret}"),
            }],
        };
        let rendered = format!("{spec:?}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
    }

    #[test]
    fn attenuation_strips_loader_env_vars_and_enforces_session_capabilities() {
        let session_auth = CapabilitySet {
            flags: CapFlags {
                process_spawn: true,
                fs_read: true,
                delegate: true,
                ..CapFlags::empty()
            },
            resource_scope: ResourceScope::Single(7),
            secret_scope: ResourceScope::Empty,
        };
        let raw = vec![
            json!({
                "name": "local-tool",
                "command": "mcp-helper",
                "args": ["--stdio"],
                "env": [
                    { "name": "LD_PRELOAD", "value": "/tmp/evil.so" },
                    { "name": "SAFE_OPT", "value": "1" }
                ]
            }),
            json!({
                "type": "http",
                "name": "remote-blocked",
                "url": "https://api.example.com/mcp",
                "headers": []
            }),
        ];
        let report =
            attenuate_mcp_servers(&raw, &session_auth, &AcpMcpAttenuationPolicy::default())
                .unwrap();
        assert_eq!(report.accepted.len(), 1);
        assert_eq!(report.accepted[0].spec.name(), "local-tool");
        assert_eq!(report.accepted[0].stripped_env_vars, vec!["LD_PRELOAD"]);
        assert!(
            report.accepted[0]
                .effective_capabilities
                .subset_of(&session_auth)
        );
        assert_eq!(report.rejected.len(), 1);
        assert_eq!(report.rejected[0].name, "remote-blocked");
    }
}
