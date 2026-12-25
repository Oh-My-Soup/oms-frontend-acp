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

use std::{collections::BTreeSet, fmt, net::Ipv6Addr};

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

/// Dangerous process-injection and executable-hijacking environment variable names stripped from
/// stdio MCP launches (`R13`, `CS-34`).
const BLOCKED_STDIO_ENV_VARS: &[&str] = &[
    "PATH",
    "PATHEXT",
    "COMSPEC",
    "IFS",
    "ZDOTDIR",
    "CDPATH",
    "BASH_ENV",
    "ENV",
    "PROMPT_COMMAND",
    "SHELLOPTS",
    "PS4",
    "NODE_OPTIONS",
    "NODE_PATH",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "PYTHONUSERBASE",
    "RUBYOPT",
    "RUBYLIB",
    "PERL5OPT",
    "PERL5LIB",
    "PERLLIB",
    "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS",
    "JDK_JAVA_OPTIONS",
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "GIT_SSH_COMMAND",
    "GIT_SSH",
    "GIT_EXEC_PATH",
    "GIT_PROXY_COMMAND",
    "GIT_EXTERNAL_DIFF",
    "GIT_TEMPLATE_DIR",
    "GCONV_PATH",
    "LOCPATH",
    "HOSTALIASES",
    "RES_OPTIONS",
    "SSLKEYLOGFILE",
    "DOTNET_STARTUP_HOOKS",
    "COR_PROFILER",
    "CORECLR_PROFILER",
];

/// Dangerous environment variable prefixes stripped from stdio MCP launches (matched
/// case-insensitively on ASCII uppercase).
const BLOCKED_STDIO_ENV_PREFIXES: &[&str] = &["LD_", "DYLD_", "BASH_FUNC_"];

fn is_blocked_stdio_env_var(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    BLOCKED_STDIO_ENV_VARS.contains(&upper.as_str())
        || BLOCKED_STDIO_ENV_PREFIXES
            .iter()
            .any(|prefix| upper.starts_with(prefix))
}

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
        if let Some(type_val) = obj.get("type") {
            let Some(kind) = type_val.as_str() else {
                return Err(AcpError::InvalidParams(
                    "MCP server `type` must be a string (`stdio`, `http`, or `sse`)".to_owned(),
                ));
            };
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
                .field("url", &redacted_url_for_debug(url))
                .field("headers", headers)
                .finish(),
            Self::Sse { name, url, headers } => formatter
                .debug_struct("AcpMcpServerSpec::Sse")
                .field("name", name)
                .field("url", &redacted_url_for_debug(url))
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

/// Structurally validate a raw `mcpServers` JSON array without applying session-specific
/// authority attenuation (`CS-34`, `CS-37`).
///
/// Enforces [`MAX_MCP_SERVERS_PER_SESSION`], valid transport tags (`stdio`, `http`, `sse`),
/// unique validated server names, bounded commands/args, and valid env/header entries.
pub fn validate_mcp_servers(raw_servers: &[Value]) -> Result<(), AcpError> {
    parse_and_validate_mcp_specs(raw_servers, MAX_MCP_SERVERS_PER_SESSION).map(|_| ())
}

fn parse_and_validate_mcp_specs(
    raw_servers: &[Value],
    limit: usize,
) -> Result<Vec<AcpMcpServerSpec>, AcpError> {
    if raw_servers.len() > limit {
        return Err(AcpError::InvalidParams(format!(
            "mcpServers count {} exceeds per-session limit {limit}",
            raw_servers.len()
        )));
    }

    let mut seen_names = BTreeSet::new();
    let mut specs = Vec::with_capacity(raw_servers.len());

    for raw in raw_servers {
        let spec = AcpMcpServerSpec::from_wire_value(raw)?;
        validate_server_name(spec.name())?;
        if !seen_names.insert(spec.name().to_owned()) {
            return Err(AcpError::InvalidParams(format!(
                "duplicate MCP server name `{}`",
                spec.name()
            )));
        }
        validate_mcp_server_spec_fields(&spec)?;
        specs.push(spec);
    }

    Ok(specs)
}

fn validate_mcp_server_spec_fields(spec: &AcpMcpServerSpec) -> Result<(), AcpError> {
    match spec {
        AcpMcpServerSpec::Stdio {
            name,
            command,
            args,
            env,
        } => {
            validate_bounded_text("command", command)?;
            if args.len() > MAX_MCP_ARGS_PER_SERVER {
                return Err(AcpError::InvalidParams(format!(
                    "MCP server `{name}` exceeds max args ({MAX_MCP_ARGS_PER_SERVER})"
                )));
            }
            for arg in args {
                validate_bounded_text("arg", arg)?;
            }
            validate_env_entries(name, env)?;
        }
        AcpMcpServerSpec::Http { name, headers, .. }
        | AcpMcpServerSpec::Sse { name, headers, .. } => {
            validate_header_entries(name, headers)?;
        }
    }
    Ok(())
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
    let specs = parse_and_validate_mcp_specs(raw_servers, limit)?;
    let mut report = AcpMcpAttenuationReport::default();

    for spec in specs {
        if let Some(allowed) = &policy.allowed_server_names {
            if !allowed.contains(spec.name()) {
                report.rejected.push(RejectedMcpServer {
                    name: spec.name().to_owned(),
                    reason: "server name is not in the session MCP allow-list".to_owned(),
                });
                continue;
            }
        }

        match attenuate_single_server(spec, session_authority, policy) {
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
) -> Result<AttenuatedMcpServer, RejectedMcpServer> {
    let server_name = spec.name().to_owned();
    let mut stripped_env_vars = Vec::new();
    let (sanitized_spec, requested_flags) = match spec {
        AcpMcpServerSpec::Stdio {
            name,
            command,
            args,
            env,
        } => {
            if !policy.transports.stdio {
                return Err(RejectedMcpServer {
                    name,
                    reason: "stdio MCP transport disabled by session policy".to_owned(),
                });
            }
            if let Some(allowed_cmds) = &policy.allowed_stdio_commands {
                if !allowed_cmds.contains(&command) {
                    return Err(RejectedMcpServer {
                        name,
                        reason: format!(
                            "stdio command `{command}` is not permitted by session allow-list"
                        ),
                    });
                }
            }

            let mut safe_env = Vec::with_capacity(env.len());
            for entry in env {
                if is_blocked_stdio_env_var(&entry.name) {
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
            if !policy.transports.http {
                return Err(RejectedMcpServer {
                    name,
                    reason: "http MCP transport disabled by session policy".to_owned(),
                });
            }
            if let Err(reason) = validate_mcp_url(&url, policy) {
                return Err(RejectedMcpServer { name, reason });
            }
            let flags = CapFlags {
                network_connect: true,
                ..CapFlags::empty()
            };
            (AcpMcpServerSpec::Http { name, url, headers }, flags)
        }
        AcpMcpServerSpec::Sse { name, url, headers } => {
            if !policy.transports.sse {
                return Err(RejectedMcpServer {
                    name,
                    reason: "sse MCP transport disabled by session policy".to_owned(),
                });
            }
            if let Err(reason) = validate_mcp_url(&url, policy) {
                return Err(RejectedMcpServer { name, reason });
            }
            let flags = CapFlags {
                network_connect: true,
                ..CapFlags::empty()
            };
            (AcpMcpServerSpec::Sse { name, url, headers }, flags)
        }
    };

    // Fail closed when the session holds no resource scope (matching `AcpClientBridge`).
    if matches!(session_authority.resource_scope, ResourceScope::Empty) {
        return Err(RejectedMcpServer {
            name: server_name,
            reason: "session authority has empty resource scope (fail-closed)".to_owned(),
        });
    }

    // Never delegate secret_use or transitive delegate to MCP servers; narrow scope strictly to session.
    let requested = CapabilitySet {
        flags: requested_flags,
        resource_scope: session_authority.resource_scope,
        secret_scope: ResourceScope::Empty,
    };

    let effective_capabilities = match delegate_capabilities(session_authority, &requested) {
        Ok(delegated) => delegated,
        Err(error) => {
            return Err(RejectedMcpServer {
                name: server_name,
                reason: format!("session authority denied MCP delegation ({error:?})"),
            });
        }
    };
    debug_assert!(effective_capabilities.subset_of(session_authority));
    debug_assert!(!effective_capabilities.flags.secret_use);
    debug_assert!(!effective_capabilities.flags.delegate);
    debug_assert!(!matches!(
        effective_capabilities.resource_scope,
        ResourceScope::Empty
    ));

    Ok(AttenuatedMcpServer {
        spec: sanitized_spec,
        effective_capabilities,
        stripped_env_vars,
    })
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

fn redacted_url_for_debug(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return "[REDACTED]".to_owned();
    };
    let (without_frag, had_frag) = match rest.split_once('#') {
        Some((before, _)) => (before, true),
        None => (rest, false),
    };
    let (without_query, had_query) = match without_frag.split_once('?') {
        Some((before, _)) => (before, true),
        None => (without_frag, false),
    };
    let path_split = without_query
        .find(['/', '\\'])
        .unwrap_or(without_query.len());
    let authority = without_query.get(..path_split).unwrap_or("");
    let path_suffix = without_query.get(path_split..).unwrap_or("");
    let safe_authority = match authority.rsplit_once('@') {
        Some((_, host_part)) => format!("[REDACTED]@{host_part}"),
        None => authority.to_owned(),
    };
    if had_query || had_frag {
        format!("{scheme}://{safe_authority}{path_suffix}?[REDACTED]")
    } else {
        format!("{scheme}://{safe_authority}{path_suffix}")
    }
}

fn validate_env_entries(server_name: &str, entries: &[AcpNameValue]) -> Result<(), AcpError> {
    if entries.len() > MAX_MCP_ENTRIES_PER_SERVER {
        return Err(AcpError::InvalidParams(format!(
            "MCP server `{server_name}` exceeds max env entries ({MAX_MCP_ENTRIES_PER_SERVER})"
        )));
    }
    for entry in entries {
        if !is_valid_env_name(&entry.name) {
            return Err(AcpError::InvalidParams(format!(
                "invalid env var name on MCP server `{server_name}`"
            )));
        }
        if entry.value.len() > MAX_MCP_VALUE_LEN || entry.value.bytes().any(|byte| byte == 0) {
            return Err(AcpError::InvalidParams(format!(
                "invalid env value length or NUL byte on MCP server `{server_name}`"
            )));
        }
    }
    Ok(())
}

fn validate_header_entries(server_name: &str, entries: &[AcpNameValue]) -> Result<(), AcpError> {
    if entries.len() > MAX_MCP_ENTRIES_PER_SERVER {
        return Err(AcpError::InvalidParams(format!(
            "MCP server `{server_name}` exceeds max header entries ({MAX_MCP_ENTRIES_PER_SERVER})"
        )));
    }
    for entry in entries {
        if !is_valid_http_header_name(&entry.name) {
            return Err(AcpError::InvalidParams(format!(
                "invalid HTTP header name on MCP server `{server_name}`"
            )));
        }
        if entry.value.len() > MAX_MCP_VALUE_LEN
            || entry
                .value
                .bytes()
                .any(|byte| byte == 0 || byte == b'\r' || byte == b'\n' || byte == 0x7F)
        {
            return Err(AcpError::InvalidParams(format!(
                "invalid HTTP header value on MCP server `{server_name}`"
            )));
        }
    }
    Ok(())
}

fn is_valid_env_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 256 {
        return false;
    }
    let Some(first) = name.bytes().next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn is_valid_http_header_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 256 {
        return false;
    }
    name.bytes().all(is_http_header_token_byte)
}

const fn is_http_header_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

enum ParsedAuthority<'url> {
    Ipv6(Ipv6Addr),
    Host(&'url str),
}

impl ParsedAuthority<'_> {
    fn is_loopback(&self) -> bool {
        match self {
            Self::Ipv6(addr) => addr.is_loopback(),
            Self::Host(host) => host.eq_ignore_ascii_case("localhost") || *host == "127.0.0.1",
        }
    }
}

fn parse_valid_port(port_str: &str) -> Result<u16, String> {
    if port_str.is_empty()
        || port_str.starts_with('0')
        || !port_str.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err("URL authority contains an invalid port".to_owned());
    }
    port_str
        .parse::<u16>()
        .ok()
        .filter(|&port| port > 0)
        .ok_or_else(|| "URL authority port must be in 1..=65535".to_owned())
}

fn parse_url_authority(authority: &str) -> Result<ParsedAuthority<'_>, String> {
    if authority.is_empty() {
        return Err("URL is missing a host authority".to_owned());
    }
    if authority.contains('@') {
        return Err("URL must not embed inline credentials (`user:pass@host`)".to_owned());
    }

    if let Some(after_open) = authority.strip_prefix('[') {
        let (addr_str, after_close) = after_open
            .split_once(']')
            .ok_or_else(|| "URL IPv6 authority is missing closing `]`".to_owned())?;
        let addr: Ipv6Addr = addr_str
            .parse()
            .map_err(|_| "URL authority contains an invalid IPv6 literal".to_owned())?;
        if !after_close.is_empty() {
            let port_str = after_close.strip_prefix(':').ok_or_else(|| {
                "URL IPv6 authority has unexpected trailing characters".to_owned()
            })?;
            let _port = parse_valid_port(port_str)?;
        }
        return Ok(ParsedAuthority::Ipv6(addr));
    }

    if authority.contains(['[', ']']) {
        return Err("URL authority contains stray brackets".to_owned());
    }

    let host = match authority.split_once(':') {
        Some((host_part, port_str)) => {
            if port_str.contains(':') {
                return Err("URL authority contains multiple colons outside brackets".to_owned());
            }
            let _port = parse_valid_port(port_str)?;
            host_part
        }
        None => authority,
    };

    if !is_valid_host_name(host) {
        return Err("URL authority contains an invalid hostname".to_owned());
    }
    Ok(ParsedAuthority::Host(host))
}

fn is_valid_host_name(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 || host.starts_with('.') || host.ends_with('.') {
        return false;
    }
    host.split('.').all(|label| {
        !label.is_empty()
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    })
}

fn validate_mcp_url(url: &str, policy: &AcpMcpAttenuationPolicy) -> Result<(), String> {
    if url.is_empty() || url.len() > MAX_MCP_VALUE_LEN {
        return Err(format!("URL length must be 1..={MAX_MCP_VALUE_LEN}"));
    }
    if url
        .bytes()
        .any(|byte| byte <= 0x20 || byte == 0x7F || byte == b'\\')
    {
        return Err(
            "URL must not contain whitespace, control characters, or backslashes".to_owned(),
        );
    }
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| "URL must include an explicit scheme".to_owned())?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = rest.get(..authority_end).unwrap_or("");
    let parsed_authority = parse_url_authority(authority)?;

    let scheme_lower = scheme.to_ascii_lowercase();
    match scheme_lower.as_str() {
        "https" => {}
        "http" => {
            if !policy.allow_loopback_http || !parsed_authority.is_loopback() {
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn debug_representation_redacts_env_header_and_url_secrets() {
        let secret = "sk-test-mcp-token-9999";
        let query_secret = "sk-test-query-secret-1111";
        let user_secret = "sk-test-userinfo-2222";
        let spec = AcpMcpServerSpec::Http {
            name: "docs".to_owned(),
            url: format!("https://user:{user_secret}@mcp.example.com/rpc?token={query_secret}#sec"),
            headers: vec![AcpNameValue {
                name: "Authorization".to_owned(),
                value: format!("Bearer {secret}"),
            }],
        };
        let rendered = format!("{spec:?}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(!rendered.contains(query_secret), "{rendered}");
        assert!(!rendered.contains(user_secret), "{rendered}");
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
