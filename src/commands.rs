//! ACP slash-command parsing, built-in command catalog, reserved-name collision guard,
//! and dispatch outcomes (`available_commands_update` + `/command` execution).

use std::collections::BTreeSet;

use crate::protocol::{
    AcpAvailableCommand, AcpAvailableCommandInput, AcpPromptUsage, MAX_AVAILABLE_COMMANDS,
    SessionUpdate,
};

/// Hard maximum byte length of a slash command name (`CS-37`).
pub const MAX_SLASH_COMMAND_NAME_LEN: usize = 64;

/// Built-in ACP slash command specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinSlashCommandSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub description: &'static str,
    pub input_hint: Option<&'static str>,
}

/// Built-in ACP slash commands handled natively at the ACP frontend layer.
pub const BUILTIN_ACP_SLASH_COMMANDS: &[BuiltinSlashCommandSpec] = &[
    BuiltinSlashCommandSpec {
        name: "help",
        aliases: &["?"],
        description: "List available ACP slash commands for this session",
        input_hint: None,
    },
    BuiltinSlashCommandSpec {
        name: "mode",
        aliases: &[],
        description: "Switch session execution mode (default or plan)",
        input_hint: Some("default | plan"),
    },
    BuiltinSlashCommandSpec {
        name: "model",
        aliases: &["models"],
        description: "Inspect or switch the active model selector",
        input_hint: Some("provider/model"),
    },
    BuiltinSlashCommandSpec {
        name: "thinking",
        aliases: &["effort"],
        description: "Set reasoning effort (auto, off, minimal, low, medium, high, xhigh, max)",
        input_hint: Some("auto | off | minimal | low | medium | high | xhigh | max"),
    },
    BuiltinSlashCommandSpec {
        name: "commands",
        aliases: &[],
        description: "Refresh and advertise available ACP slash commands",
        input_hint: None,
    },
    BuiltinSlashCommandSpec {
        name: "usage",
        aliases: &[],
        description: "Show token and cost usage telemetry for this session",
        input_hint: None,
    },
    BuiltinSlashCommandSpec {
        name: "clear-approvals",
        aliases: &[],
        description: "Forget all remembered session-scoped tool approvals",
        input_hint: None,
    },
    BuiltinSlashCommandSpec {
        name: "compact",
        aliases: &[],
        description: "Request conversation context compaction with optional guidance",
        input_hint: Some("optional instructions"),
    },
];

/// Parsed ACP slash command invocation extracted from user prompt text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSlashCommand {
    /// Canonical lowercase command name (without the leading `/`).
    pub name: String,
    /// Trimmed argument tail following whitespace or `:`.
    pub args: String,
}

/// Outcome returned by [`crate::server::AcpSessionBackend::dispatch_slash_command`].
#[derive(Debug, Clone, PartialEq)]
pub enum AcpSlashCommandOutcome {
    /// No slash command matched; run the prompt normally as an agent turn.
    NotHandled,
    /// Slash command was handled entirely without invoking an LLM turn.
    Consumed {
        /// Optional human-readable output emitted as `agent_message_chunk`.
        output: Option<String>,
        /// Additional `session/update` payloads (e.g. `current_mode_update`, `config_option_update`,
        /// `available_commands_update`, `usage_update`) emitted in order.
        updates: Vec<SessionUpdate>,
        /// Optional usage telemetry reported on the prompt response.
        usage: Option<AcpPromptUsage>,
    },
    /// Slash command transformed or produced a residual prompt to forward to the LLM turn.
    ResidualPrompt {
        prompt_text: String,
        updates: Vec<SessionUpdate>,
    },
}

/// Parse a leading `/command [args]` or `/command:args` slash command from prompt text.
///
/// Returns `None` when the text does not start with a valid slash command (e.g. plain prose or
/// a filesystem path like `/usr/bin/env`).
pub fn parse_slash_command(raw_text: &str) -> Option<ParsedSlashCommand> {
    let trimmed = raw_text.trim();
    let rest = trimmed.strip_prefix('/')?;
    if rest.is_empty() {
        return None;
    }

    let split_idx = rest
        .char_indices()
        .find(|(_, ch)| ch.is_whitespace() || *ch == ':')
        .map_or(rest.len(), |(idx, _)| idx);
    let name_part = rest.get(..split_idx)?;
    if name_part.is_empty() || name_part.len() > MAX_SLASH_COMMAND_NAME_LEN {
        return None;
    }
    // Reject file paths such as `/tmp/foo` or `/src/lib.rs` (contains `/` or `.`).
    let valid_name = name_part == "?"
        || name_part
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    if !valid_name {
        return None;
    }

    let tail = rest.get(split_idx..).unwrap_or("");
    let args = tail.strip_prefix(':').unwrap_or(tail).trim().to_owned();
    Some(ParsedSlashCommand {
        name: name_part.to_ascii_lowercase(),
        args,
    })
}

/// Resolve a built-in slash command name or alias to its canonical [`BuiltinSlashCommandSpec`].
pub fn lookup_builtin_slash_command(name: &str) -> Option<&'static BuiltinSlashCommandSpec> {
    let lower = name.to_ascii_lowercase();
    BUILTIN_ACP_SLASH_COMMANDS
        .iter()
        .find(|spec| spec.name == lower || spec.aliases.iter().any(|alias| *alias == lower))
}

/// Returns `true` when `name` collides with a built-in ACP command, one of its aliases, or a
/// colon-prefixed name whose prefix would be captured by built-in dispatch (e.g. `model:foo`),
/// matching `isAcpBuiltinShadowedName` in `acp-builtins.ts`.
pub fn is_reserved_builtin_command(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lookup_builtin_slash_command(&lower).is_some() {
        return true;
    }
    lower
        .split_once(':')
        .is_some_and(|(prefix, _)| lookup_builtin_slash_command(prefix).is_some())
}

/// Build the default list of advertised built-in ACP slash commands.
pub fn default_builtin_commands() -> Vec<AcpAvailableCommand> {
    BUILTIN_ACP_SLASH_COMMANDS
        .iter()
        .map(|spec| AcpAvailableCommand {
            name: spec.name.to_owned(),
            description: spec.description.to_owned(),
            input: spec.input_hint.map(|hint| AcpAvailableCommandInput {
                hint: hint.to_owned(),
            }),
        })
        .collect()
}

/// Merge built-in commands with extension/custom commands, filtering out any command that shadows
/// a built-in name or alias and bounding the total list to [`MAX_AVAILABLE_COMMANDS`] (`CS-37`).
pub fn merge_available_commands(
    builtins: &[AcpAvailableCommand],
    extras: &[AcpAvailableCommand],
) -> Vec<AcpAvailableCommand> {
    let mut merged = Vec::new();
    let mut seen = BTreeSet::new();

    for cmd in builtins {
        if merged.len() >= MAX_AVAILABLE_COMMANDS {
            break;
        }
        let key = cmd.name.to_ascii_lowercase();
        if seen.insert(key) {
            merged.push(cmd.clone());
        }
    }

    for cmd in extras {
        if merged.len() >= MAX_AVAILABLE_COMMANDS {
            break;
        }
        if cmd.name.is_empty() || is_reserved_builtin_command(&cmd.name) {
            continue;
        }
        let key = cmd.name.to_ascii_lowercase();
        if seen.insert(key) {
            merged.push(cmd.clone());
        }
    }

    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slash_command_parser_handles_whitespace_colon_and_ignores_paths() {
        assert_eq!(
            parse_slash_command("/mode plan"),
            Some(ParsedSlashCommand {
                name: "mode".to_owned(),
                args: "plan".to_owned(),
            })
        );
        assert_eq!(
            parse_slash_command("/model:anthropic/claude-sonnet-4-5"),
            Some(ParsedSlashCommand {
                name: "model".to_owned(),
                args: "anthropic/claude-sonnet-4-5".to_owned(),
            })
        );
        assert_eq!(
            parse_slash_command("  /HELP  "),
            Some(ParsedSlashCommand {
                name: "help".to_owned(),
                args: String::new(),
            })
        );
        assert_eq!(parse_slash_command("/usr/bin/env bash"), None);
        assert_eq!(parse_slash_command("plain message"), None);
        assert_eq!(parse_slash_command("/"), None);
    }

    #[test]
    fn reserved_builtin_guard_blocks_aliases_and_colon_prefixes() {
        assert!(is_reserved_builtin_command("model"));
        assert!(is_reserved_builtin_command("models"));
        assert!(is_reserved_builtin_command("model:fast"));
        assert!(is_reserved_builtin_command("effort"));
        assert!(!is_reserved_builtin_command("review"));

        let extras = vec![
            AcpAvailableCommand {
                name: "models".to_owned(),
                description: "shadowing alias".to_owned(),
                input: None,
            },
            AcpAvailableCommand {
                name: "model:custom".to_owned(),
                description: "shadowing colon prefix".to_owned(),
                input: None,
            },
            AcpAvailableCommand {
                name: "review".to_owned(),
                description: "Run code review".to_owned(),
                input: Some(AcpAvailableCommandInput {
                    hint: "path".to_owned(),
                }),
            },
        ];
        let merged = merge_available_commands(&default_builtin_commands(), &extras);
        assert!(merged.iter().any(|cmd| cmd.name == "review"));
        assert!(!merged.iter().any(|cmd| cmd.name == "models"));
        assert!(!merged.iter().any(|cmd| cmd.name == "model:custom"));
    }
}
