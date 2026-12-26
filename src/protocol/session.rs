//! ACP session and capability DTOs: authentication, extended client/agent capabilities,
//! session management (`list`, `resume`, `close`, `set_mode`, `set_config_option`),
//! slash-command advertisements, and per-prompt token/cost usage telemetry.

use oms_contracts::{EffortPolicy, MAX_MODEL_ID_LEN, ThinkingEffort, TokenUsage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{AcpClientCapabilities, AcpError};

/// CLI flag advertised by terminal auth methods so ACP clients can launch interactive login.
pub const ACP_TERMINAL_AUTH_FLAG: &str = "--acp-terminal-auth";

/// Default page size for `session/list`.
pub const DEFAULT_SESSION_LIST_PAGE_SIZE: usize = 50;

/// Hard upper bound on `session/list` page size (`CS-37`).
pub const MAX_SESSION_LIST_PAGE_SIZE: usize = 250;

/// Hard upper bound on auth methods advertised in `initialize` (`CS-37`).
pub const MAX_AUTH_METHODS: usize = 32;

/// Hard upper bound on environment variable identifier length (`CS-37`).
pub const MAX_ENV_VAR_NAME_LEN: usize = 128;

/// Hard upper bound on available slash commands advertised per session (`CS-37`).
pub const MAX_AVAILABLE_COMMANDS: usize = 256;

/// Default ACP mode identifier for normal editing/execution.
pub const ACP_DEFAULT_MODE_ID: &str = "default";

/// Built-in ACP mode identifier for read-only planning mode.
pub const ACP_PLAN_MODE_ID: &str = "plan";

/// Standard config option ID for session mode.
pub const ACP_CONFIG_MODE_ID: &str = "mode";

/// Standard config option ID for active model selector.
pub const ACP_CONFIG_MODEL_ID: &str = "model";

/// Standard config option ID for reasoning/thinking effort.
pub const ACP_CONFIG_THINKING_ID: &str = "thinking";

/// Result of parsing CLI arguments for `--acp-terminal-auth`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcpTerminalAuthArgs {
    pub args: Vec<String>,
    pub terminal_auth: bool,
}

/// Strip [`ACP_TERMINAL_AUTH_FLAG`] (and any `--mode` flag when terminal auth is requested)
/// from raw CLI arguments so an ACP launcher can hand off cleanly to interactive terminal login.
pub fn prepare_terminal_auth_args(raw_args: &[String]) -> AcpTerminalAuthArgs {
    let mut without_flag = Vec::with_capacity(raw_args.len());
    let mut terminal_auth = false;
    for arg in raw_args {
        if arg == ACP_TERMINAL_AUTH_FLAG {
            terminal_auth = true;
            continue;
        }
        without_flag.push(arg.clone());
    }
    if !terminal_auth {
        return AcpTerminalAuthArgs {
            args: without_flag,
            terminal_auth: false,
        };
    }

    let mut cleaned = Vec::with_capacity(without_flag.len());
    let mut skip_next = false;
    for arg in without_flag {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--mode" {
            skip_next = true;
            continue;
        }
        if arg.starts_with("--mode=") {
            continue;
        }
        cleaned.push(arg);
    }
    AcpTerminalAuthArgs {
        args: cleaned,
        terminal_auth: true,
    }
}

/// Validate that `name` is strictly an ASCII environment variable identifier (`[A-Za-z_][A-Za-z0-9_]*`)
/// and therefore cannot carry a `KEY=secret` pair or raw credential value (`R19`, `CS-34`).
pub fn validate_env_var_name(name: &str) -> Result<(), AcpError> {
    if name.is_empty() || name.len() > MAX_ENV_VAR_NAME_LEN {
        return Err(AcpError::InvalidParams(format!(
            "env var name length must be 1..={MAX_ENV_VAR_NAME_LEN}"
        )));
    }
    let Some(first) = name.bytes().next() else {
        return Err(AcpError::InvalidParams(
            "env var name must not be empty".to_owned(),
        ));
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return Err(AcpError::InvalidParams(
            "env var name must start with an ASCII letter or `_`".to_owned(),
        ));
    }
    if !name
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return Err(AcpError::InvalidParams(
            "env var name must contain only ASCII letters, digits, or `_`".to_owned(),
        ));
    }
    Ok(())
}

/// Authentication method advertised during `initialize` without ever exposing raw credentials (`R19`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AcpAuthMethod {
    /// Authenticate via credentials already stored locally by the OMS runtime.
    Agent {
        id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    /// Launch interactive terminal login (advertised only when the client supports `auth.terminal`).
    Terminal {
        id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        command: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        args: Vec<String>,
    },
    /// Environment-variable based authentication naming ONLY the variable key, never its value.
    EnvVar {
        id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        variable: String,
    },
    /// OAuth browser / device-code flow naming ONLY provider metadata, never tokens or secrets.
    Oauth {
        id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider: Option<String>,
    },
}

impl AcpAuthMethod {
    /// Return the wire identifier of this auth method.
    pub fn id(&self) -> &str {
        match self {
            Self::Agent { id, .. }
            | Self::Terminal { id, .. }
            | Self::EnvVar { id, .. }
            | Self::Oauth { id, .. } => id,
        }
    }

    /// Canonical wire type tag (`"agent"`, `"terminal"`, `"env_var"`, `"oauth"`).
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::Agent { .. } => "agent",
            Self::Terminal { .. } => "terminal",
            Self::EnvVar { .. } => "env_var",
            Self::Oauth { .. } => "oauth",
        }
    }

    /// Validate that this auth method descriptor is well-formed and cannot carry raw secret values.
    pub fn validate(&self) -> Result<(), AcpError> {
        let id = self.id();
        if id.is_empty() || id.len() > 64 || id.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
            return Err(AcpError::InvalidParams(
                "auth method id must be 1..=64 printable bytes".to_owned(),
            ));
        }
        if let Self::EnvVar { variable, .. } = self {
            validate_env_var_name(variable)?;
        }
        Ok(())
    }

    /// Default non-secret auth methods advertised by OMS ACP servers.
    pub fn defaults(include_terminal: bool) -> Vec<Self> {
        let mut methods = vec![
            Self::Agent {
                id: "agent".to_owned(),
                name: "Use existing local credentials".to_owned(),
                description: Some(
                    "Authenticate via provider credentials already configured in OMS local storage."
                        .to_owned(),
                ),
            },
            Self::Oauth {
                id: "oauth".to_owned(),
                name: "Sign in with OAuth".to_owned(),
                description: Some(
                    "Authenticate via the OMS host credential broker OAuth flow.".to_owned(),
                ),
                provider: None,
            },
            Self::EnvVar {
                id: "env".to_owned(),
                name: "Use environment API key".to_owned(),
                description: Some(
                    "Authenticate using the host-configured API key environment variable."
                        .to_owned(),
                ),
                variable: "OMS_API_KEY".to_owned(),
            },
        ];
        if include_terminal {
            methods.push(Self::Terminal {
                id: "terminal".to_owned(),
                name: "Set up OMS in terminal".to_owned(),
                description: Some(
                    "Launch interactive terminal login to configure provider credentials."
                        .to_owned(),
                ),
                command: None,
                args: vec![ACP_TERMINAL_AUTH_FLAG.to_owned()],
            });
        }
        methods
    }
}

/// Parameters for ACP `authenticate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthenticateParams {
    pub method_id: String,
}

/// Result for ACP `authenticate` (never carries raw credentials or tokens).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthenticateResult {
    pub authenticated: bool,
    pub method_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method_type: Option<String>,
}

/// Client authentication capabilities parsed from `initialize.params.clientCapabilities.auth`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpAuthCapabilities {
    #[serde(default)]
    pub terminal: bool,
}

/// Client elicitation capabilities parsed from `initialize.params.clientCapabilities.elicitation`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpElicitationCapabilities {
    #[serde(default)]
    pub form: bool,
    #[serde(default)]
    pub url: bool,
}

/// Full negotiated client capability profile combining base [`AcpClientCapabilities`]
/// with `auth` and `elicitation` capabilities.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AcpClientProfile {
    pub capabilities: AcpClientCapabilities,
    pub auth: AcpAuthCapabilities,
    pub elicitation: AcpElicitationCapabilities,
}

impl AcpClientProfile {
    /// Extract extended `auth` and `elicitation` capabilities from raw `initialize` params JSON
    /// while preserving base [`AcpClientCapabilities`].
    pub fn from_initialize_json(capabilities: AcpClientCapabilities, raw_params: &Value) -> Self {
        let client_caps = raw_params
            .get("clientCapabilities")
            .or_else(|| raw_params.get("client_capabilities"));
        let terminal_auth = client_caps
            .and_then(|caps| caps.get("auth"))
            .and_then(|auth| auth.get("terminal"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let elicitation_obj = client_caps.and_then(|caps| caps.get("elicitation"));
        let is_enabled_capability = |val: &Value| val.is_object() || val.as_bool() == Some(true);
        let form = elicitation_obj
            .and_then(|elicit| elicit.get("form"))
            .is_some_and(is_enabled_capability);
        let url = elicitation_obj
            .and_then(|elicit| elicit.get("url"))
            .is_some_and(is_enabled_capability);
        Self {
            capabilities,
            auth: AcpAuthCapabilities {
                terminal: terminal_auth,
            },
            elicitation: AcpElicitationCapabilities { form, url },
        }
    }
}

/// Empty marker object used by ACP capability blocks (`{}`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcpCapabilityFlag {}

/// Session lifecycle capabilities advertised inside `agentCapabilities.sessionCapabilities`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpSessionCapabilities {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list: Option<AcpCapabilityFlag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork: Option<AcpCapabilityFlag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<AcpCapabilityFlag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub close: Option<AcpCapabilityFlag>,
}

impl Default for AcpSessionCapabilities {
    fn default() -> Self {
        Self {
            list: Some(AcpCapabilityFlag {}),
            fork: Some(AcpCapabilityFlag {}),
            resume: Some(AcpCapabilityFlag {}),
            close: Some(AcpCapabilityFlag {}),
        }
    }
}

/// MCP transport capabilities advertised inside `agentCapabilities.mcpCapabilities`. None by
/// default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpMcpCapabilities {
    #[serde(default)]
    pub stdio: bool,
    #[serde(default)]
    pub http: bool,
    #[serde(default)]
    pub sse: bool,
}

impl AcpMcpCapabilities {
    /// Whether any MCP transport is supported.
    pub const fn has_any(&self) -> bool {
        self.stdio || self.http || self.sse
    }
}

/// Parameters for ACP `session/list`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListSessionsParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

impl ListSessionsParams {
    /// Parse the pagination cursor as a non-negative offset, failing closed on invalid input.
    pub fn parsed_offset(&self) -> Result<usize, AcpError> {
        let Some(raw) = self.cursor.as_deref() else {
            return Ok(0);
        };
        if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(AcpError::InvalidParams(format!(
                "invalid session/list cursor `{raw}`"
            )));
        }
        raw.parse::<usize>()
            .map_err(|_| AcpError::InvalidParams(format!("invalid session/list cursor `{raw}`")))
    }

    /// Return the effective bounded page size in `1..=MAX_SESSION_LIST_PAGE_SIZE`.
    pub fn effective_limit(&self) -> usize {
        self.limit
            .unwrap_or(DEFAULT_SESSION_LIST_PAGE_SIZE)
            .clamp(1, MAX_SESSION_LIST_PAGE_SIZE)
    }
}

/// Summary metadata for a session returned by `session/list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpSessionInfo {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
    pub branch_id: u64,
    pub lease_epoch: u64,
    #[serde(default, rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

/// Result for ACP `session/list`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListSessionsResult {
    pub sessions: Vec<AcpSessionInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

/// Parameters for ACP `session/resume`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResumeSessionParams {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default)]
    pub mcp_servers: Vec<Value>,
}

/// Result for ACP `session/resume`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResumeSessionResult {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_handle: Option<String>,
    pub branch_id: u64,
    pub lease_epoch: u64,
    pub resumed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modes: Option<AcpSessionModeState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub config_options: Vec<AcpSessionConfigOption>,
}

/// Parameters for ACP `session/close`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CloseSessionParams {
    pub session_id: String,
}

/// Result for ACP `session/close`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CloseSessionResult {
    pub closed: bool,
    pub session_id: String,
}

/// Descriptor for a single ACP session mode (e.g. `default`, `plan`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpSessionMode {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Current and available modes for an ACP session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpSessionModeState {
    pub current_mode_id: String,
    pub available_modes: Vec<AcpSessionMode>,
}

impl AcpSessionModeState {
    /// Build the default `default` + `plan` mode state.
    pub fn default_modes(current_mode_id: impl Into<String>) -> Self {
        Self {
            current_mode_id: current_mode_id.into(),
            available_modes: vec![
                AcpSessionMode {
                    id: ACP_DEFAULT_MODE_ID.to_owned(),
                    name: "Default".to_owned(),
                    description: Some("Standard ACP coding mode".to_owned()),
                },
                AcpSessionMode {
                    id: ACP_PLAN_MODE_ID.to_owned(),
                    name: "Plan".to_owned(),
                    description: Some(
                        "Read-only planning mode that drafts a plan before code changes".to_owned(),
                    ),
                },
            ],
        }
    }
}

/// Parameters for ACP `session/set_mode`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetSessionModeParams {
    pub session_id: String,
    pub mode_id: String,
}

/// Result for ACP `session/set_mode`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetSessionModeResult {
    pub session_id: String,
    pub current_mode_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modes: Option<AcpSessionModeState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub config_options: Vec<AcpSessionConfigOption>,
}

/// Selectable choice within an [`AcpSessionConfigOption`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpConfigSelectOption {
    pub value: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Session configuration option advertised to ACP clients (`mode`, `model`, `thinking`, ...).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AcpSessionConfigOption {
    Select {
        id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        category: Option<String>,
        #[serde(rename = "currentValue")]
        current_value: String,
        options: Vec<AcpConfigSelectOption>,
    },
    Boolean {
        id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        category: Option<String>,
        #[serde(rename = "currentValue")]
        current_value: bool,
    },
}

/// Value carried in `session/set_config_option`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AcpConfigValue {
    String(String),
    Boolean(bool),
}

/// Parameters for ACP `session/set_config_option`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetSessionConfigOptionParams {
    pub session_id: String,
    pub config_id: String,
    pub value: AcpConfigValue,
}

/// Result for ACP `session/set_config_option`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetSessionConfigOptionResult {
    pub config_options: Vec<AcpSessionConfigOption>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_mode_id: Option<String>,
}

/// Parse an ACP thinking config value into an [`oms_contracts::EffortPolicy`].
///
/// Accepts `"auto"` plus all [`ThinkingEffort`] wire strings (`"off"`, `"minimal"`, `"low"`,
/// `"medium"`, `"high"`, `"xhigh"`, `"max"`). Fails closed on unknown values.
pub fn parse_thinking_config_value(raw: &str) -> Result<EffortPolicy, AcpError> {
    if raw == "auto" {
        return Ok(EffortPolicy::Auto);
    }
    raw.parse::<ThinkingEffort>()
        .map(EffortPolicy::Persistent)
        .map_err(|_| AcpError::InvalidParams(format!("unknown ACP thinking level `{raw}`")))
}

/// Format an [`EffortPolicy`] as its ACP config option value string.
pub fn format_thinking_config_value(policy: EffortPolicy) -> String {
    match policy {
        EffortPolicy::Auto | EffortPolicy::Inherit => "auto".to_owned(),
        EffortPolicy::Persistent(effort) => effort.as_str().to_owned(),
    }
}

/// Validate a model selector string against `oms_contracts::MAX_MODEL_ID_LEN` and control chars.
pub fn validate_model_selector(model: &str) -> Result<(), AcpError> {
    if model.is_empty() || model.len() > MAX_MODEL_ID_LEN {
        return Err(AcpError::InvalidParams(format!(
            "model selector length must be 1..={MAX_MODEL_ID_LEN}"
        )));
    }
    if model.trim() != model || model.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(AcpError::InvalidParams(
            "model selector must not contain leading/trailing whitespace or control characters"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Build the standard `mode`, `model`, and `thinking` ACP session config options.
pub fn build_standard_config_options(
    current_mode_id: &str,
    current_model: &str,
    available_models: &[String],
    effort: EffortPolicy,
) -> Vec<AcpSessionConfigOption> {
    let modes = AcpSessionModeState::default_modes(current_mode_id);
    let mut config_options = vec![AcpSessionConfigOption::Select {
        id: ACP_CONFIG_MODE_ID.to_owned(),
        name: "Mode".to_owned(),
        description: Some("Session execution mode".to_owned()),
        category: Some("mode".to_owned()),
        current_value: modes.current_mode_id,
        options: modes
            .available_modes
            .into_iter()
            .map(|mode| AcpConfigSelectOption {
                value: mode.id,
                name: mode.name,
                description: mode.description,
            })
            .collect(),
    }];

    let mut model_choices: Vec<AcpConfigSelectOption> = available_models
        .iter()
        .map(|model| AcpConfigSelectOption {
            value: model.clone(),
            name: model.clone(),
            description: None,
        })
        .collect();
    if !current_model.is_empty() && !model_choices.iter().any(|opt| opt.value == current_model) {
        model_choices.insert(
            0,
            AcpConfigSelectOption {
                value: current_model.to_owned(),
                name: current_model.to_owned(),
                description: None,
            },
        );
    }
    if !model_choices.is_empty() {
        config_options.push(AcpSessionConfigOption::Select {
            id: ACP_CONFIG_MODEL_ID.to_owned(),
            name: "Model".to_owned(),
            description: Some("Active model selector".to_owned()),
            category: Some("model".to_owned()),
            current_value: current_model.to_owned(),
            options: model_choices,
        });
    }

    let mut thinking_options = vec![AcpConfigSelectOption {
        value: "auto".to_owned(),
        name: "Auto".to_owned(),
        description: Some("Auto-detect effort per prompt".to_owned()),
    }];
    for level in ThinkingEffort::ALL {
        thinking_options.push(AcpConfigSelectOption {
            value: level.as_str().to_owned(),
            name: level.as_str().to_owned(),
            description: None,
        });
    }
    config_options.push(AcpSessionConfigOption::Select {
        id: ACP_CONFIG_THINKING_ID.to_owned(),
        name: "Thinking".to_owned(),
        description: Some("Reasoning effort depth".to_owned()),
        category: Some("thought_level".to_owned()),
        current_value: format_thinking_config_value(effort),
        options: thinking_options,
    });

    config_options
}

/// Optional argument hint for an advertised ACP slash command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpAvailableCommandInput {
    pub hint: String,
}

/// Slash command advertised via `available_commands_update` `session/update` notifications.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpAvailableCommand {
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<AcpAvailableCommandInput>,
}

/// Optional session state snapshot attached by backends to enrich `session/new`,
/// `session/load`, `session/resume`, and `session/fork` responses without altering core
/// session result structs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AcpSessionStateSnapshot {
    pub modes: Option<AcpSessionModeState>,
    pub config_options: Vec<AcpSessionConfigOption>,
    pub available_commands: Vec<AcpAvailableCommand>,
}

/// Validated monetary cost telemetry attached to prompt/session usage updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpCostTelemetry {
    pub amount: f64,
    pub currency: String,
}

impl AcpCostTelemetry {
    /// Construct a validated finite, non-negative cost entry.
    pub fn new(amount: f64, currency: impl Into<String>) -> Result<Self, AcpError> {
        let currency = currency.into();
        if !amount.is_finite() || amount < 0.0 {
            return Err(AcpError::InvalidParams(format!(
                "cost amount must be finite and non-negative, got {amount}"
            )));
        }
        if currency.is_empty() || currency.len() > 16 || !currency.is_ascii() {
            return Err(AcpError::InvalidParams(
                "cost currency must be 1..=16 ASCII characters".to_owned(),
            ));
        }
        Ok(Self {
            amount: if amount == 0.0 { 0.0 } else { amount },
            currency,
        })
    }

    /// Construct a USD cost entry, returning `None` if `amount` is not finite or negative.
    pub fn usd(amount: f64) -> Option<Self> {
        Self::new(amount, "USD").ok()
    }
}

/// Structured per-prompt token and cost usage telemetry emitted on prompt completion.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpPromptUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_read_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_write_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<AcpCostTelemetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window_used: Option<u64>,
}

impl AcpPromptUsage {
    /// Build per-prompt usage telemetry from [`oms_contracts::TokenUsage`] using saturating math.
    ///
    /// Across OMS providers and `oms-stats`, `TokenUsage::output_tokens` already includes
    /// `reasoning_tokens` (and `input_tokens` includes `cached_input_tokens`), so `total_tokens`
    /// is `input_tokens + output_tokens` without double-counting `reasoning_tokens`.
    pub fn from_token_usage(usage: TokenUsage, cost: Option<AcpCostTelemetry>) -> Self {
        let total_tokens = usage.input_tokens.saturating_add(usage.output_tokens);
        Self {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            total_tokens,
            cached_read_tokens: (usage.cached_input_tokens > 0)
                .then_some(usage.cached_input_tokens),
            cached_write_tokens: None,
            thought_tokens: (usage.reasoning_tokens > 0).then_some(usage.reasoning_tokens),
            cost,
            context_window_size: None,
            context_window_used: None,
        }
    }

    /// Attach context window occupancy metadata for emitting a `usage_update` notification.
    pub const fn with_context_window(mut self, size: u64, used: u64) -> Self {
        self.context_window_size = Some(size);
        self.context_window_used = Some(used);
        self
    }

    /// Compute the saturating per-turn delta between cumulative `baseline` and `current` usage.
    pub fn delta(baseline: &Self, current: &Self) -> Self {
        let input_tokens = current.input_tokens.saturating_sub(baseline.input_tokens);
        let output_tokens = current.output_tokens.saturating_sub(baseline.output_tokens);
        let total_tokens = current.total_tokens.saturating_sub(baseline.total_tokens);
        let cached_read = current
            .cached_read_tokens
            .unwrap_or(0)
            .saturating_sub(baseline.cached_read_tokens.unwrap_or(0));
        let cached_write = current
            .cached_write_tokens
            .unwrap_or(0)
            .saturating_sub(baseline.cached_write_tokens.unwrap_or(0));
        let thought = current
            .thought_tokens
            .unwrap_or(0)
            .saturating_sub(baseline.thought_tokens.unwrap_or(0));
        let cost = match (&baseline.cost, &current.cost) {
            (Some(prev), Some(curr)) if prev.currency == curr.currency => {
                let diff = (curr.amount - prev.amount).max(0.0);
                if diff > 0.0 {
                    AcpCostTelemetry::new(diff, curr.currency.clone()).ok()
                } else {
                    None
                }
            }
            (None, Some(curr)) if curr.amount > 0.0 => Some(curr.clone()),
            _ => None,
        };
        Self {
            input_tokens,
            output_tokens,
            total_tokens,
            cached_read_tokens: (cached_read > 0).then_some(cached_read),
            cached_write_tokens: (cached_write > 0).then_some(cached_write),
            thought_tokens: (thought > 0).then_some(thought),
            cost,
            context_window_size: current.context_window_size,
            context_window_used: current.context_window_used,
        }
    }
}
