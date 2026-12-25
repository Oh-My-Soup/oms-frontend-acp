//! Built-in ACP slash-command execution and per-prompt usage accounting helpers for
//! [`super::InMemoryAcpBackend`].

use oms_contracts::TokenUsage;

use super::{
    InMemoryAcpBackend,
    state::{DEFAULT_COST_PER_TOKEN_USD, SessionRecord, estimate_tokens},
};
use crate::{
    commands::{AcpSlashCommandOutcome, lookup_builtin_slash_command},
    protocol::{
        ACP_DEFAULT_MODE_ID, ACP_PLAN_MODE_ID, AcpCostTelemetry, AcpError, AcpPromptUsage,
        SessionUpdate, format_thinking_config_value, parse_thinking_config_value,
        validate_model_selector,
    },
};

impl InMemoryAcpBackend {
    pub(super) async fn execute_builtin_slash_command(
        &self,
        session_id: &str,
        command: &str,
        args: &str,
    ) -> Result<AcpSlashCommandOutcome, AcpError> {
        let Some(spec) = lookup_builtin_slash_command(command) else {
            return Ok(AcpSlashCommandOutcome::NotHandled);
        };
        if matches!(spec.name, "help" | "commands" | "usage" | "clear-approvals")
            && !args.is_empty()
        {
            return Err(AcpError::InvalidParams(format!(
                "ACP slash command `/{}` does not accept arguments",
                spec.name
            )));
        }
        let (target_key, _, _) = self.resolve_target_key(session_id)?;
        let mut guard = self.state.lock().await;
        let rec = guard
            .sessions
            .get_mut(&target_key)
            .ok_or_else(|| AcpError::SessionNotFound(session_id.to_owned()))?;

        match spec.name {
            "help" => {
                let listing = self
                    .effective_commands()
                    .iter()
                    .map(|cmd| format!("/{}: {}", cmd.name, cmd.description))
                    .collect::<Vec<_>>()
                    .join("\n");
                Ok(AcpSlashCommandOutcome::Consumed {
                    output: Some(listing),
                    updates: Vec::new(),
                    usage: None,
                })
            }
            "mode" => {
                if args.is_empty() {
                    return Ok(AcpSlashCommandOutcome::Consumed {
                        output: Some(format!("Current mode: {}", rec.mode_id)),
                        updates: Vec::new(),
                        usage: None,
                    });
                }
                if !matches!(args, ACP_DEFAULT_MODE_ID | ACP_PLAN_MODE_ID) {
                    return Err(AcpError::InvalidParams(format!(
                        "unsupported ACP mode `{args}`"
                    )));
                }
                args.clone_into(&mut rec.mode_id);
                let updates = vec![
                    SessionUpdate::CurrentModeUpdate {
                        current_mode_id: rec.mode_id.clone(),
                    },
                    SessionUpdate::ConfigOptionUpdate {
                        config_options: rec.config_options(&self.available_models),
                    },
                ];
                Ok(AcpSlashCommandOutcome::Consumed {
                    output: Some(format!("Switched mode to {}", rec.mode_id)),
                    updates,
                    usage: None,
                })
            }
            "model" => {
                if args.is_empty() {
                    return Ok(AcpSlashCommandOutcome::Consumed {
                        output: Some(format!("Active model: {}", rec.model)),
                        updates: Vec::new(),
                        usage: None,
                    });
                }
                validate_model_selector(args)?;
                args.clone_into(&mut rec.model);
                let updates = vec![SessionUpdate::ConfigOptionUpdate {
                    config_options: rec.config_options(&self.available_models),
                }];
                Ok(AcpSlashCommandOutcome::Consumed {
                    output: Some(format!("Switched model to {}", rec.model)),
                    updates,
                    usage: None,
                })
            }
            "thinking" => {
                if args.is_empty() {
                    return Ok(AcpSlashCommandOutcome::Consumed {
                        output: Some(format!(
                            "Thinking effort: {}",
                            format_thinking_config_value(rec.effort)
                        )),
                        updates: Vec::new(),
                        usage: None,
                    });
                }
                rec.effort = parse_thinking_config_value(args)?;
                let label = format_thinking_config_value(rec.effort);
                let updates = vec![SessionUpdate::ConfigOptionUpdate {
                    config_options: rec.config_options(&self.available_models),
                }];
                Ok(AcpSlashCommandOutcome::Consumed {
                    output: Some(format!("Set thinking effort to {label}")),
                    updates,
                    usage: None,
                })
            }
            "commands" => {
                let cmds = self.effective_commands();
                let count = cmds.len();
                Ok(AcpSlashCommandOutcome::Consumed {
                    output: Some(format!("Advertised {count} ACP slash commands.")),
                    updates: vec![SessionUpdate::AvailableCommandsUpdate {
                        available_commands: cmds,
                    }],
                    usage: None,
                })
            }
            "usage" => {
                let usage = rec.cumulative_usage.clone();
                let summary = format!(
                    "Usage: {} input / {} output / {} total tokens",
                    usage.input_tokens, usage.output_tokens, usage.total_tokens
                );
                Ok(AcpSlashCommandOutcome::Consumed {
                    output: Some(summary),
                    updates: Vec::new(),
                    usage: Some(usage),
                })
            }
            "clear-approvals" => {
                let cleared = self.wiring.approval_memory().forget_session(rec.session_id);
                Ok(AcpSlashCommandOutcome::Consumed {
                    output: Some(format!("Cleared {cleared} remembered session approvals.")),
                    updates: Vec::new(),
                    usage: None,
                })
            }
            "compact" => {
                let residual = if args.is_empty() {
                    "Compact conversation context.".to_owned()
                } else {
                    format!("Compact conversation context: {args}")
                };
                Ok(AcpSlashCommandOutcome::ResidualPrompt {
                    prompt_text: residual,
                    updates: Vec::new(),
                })
            }
            _ => Ok(AcpSlashCommandOutcome::NotHandled),
        }
    }
}

pub(super) fn record_turn_usage(
    rec: &mut SessionRecord,
    prompt_text: &str,
    image_bytes: u64,
    run_id: u64,
    turn_id: u64,
    context_window_size: Option<u64>,
) {
    let input_tokens = estimate_tokens(prompt_text)
        .saturating_add(image_bytes / 64)
        .max(1);
    let output_text = format!("Echo: {prompt_text}");
    let output_tokens = estimate_tokens(&output_text).max(1);
    let token_usage = TokenUsage {
        input_tokens,
        output_tokens,
        cached_input_tokens: 0,
        reasoning_tokens: 0,
    };
    let total_tokens = input_tokens.saturating_add(output_tokens);
    #[expect(
        clippy::cast_precision_loss,
        reason = "small deterministic token counts convert cleanly to USD cost estimate"
    )]
    let cost_usd = AcpCostTelemetry::usd((total_tokens as f64) * DEFAULT_COST_PER_TOKEN_USD);
    let mut turn_usage = AcpPromptUsage::from_token_usage(token_usage, cost_usd);

    rec.cumulative_usage.input_tokens = rec
        .cumulative_usage
        .input_tokens
        .saturating_add(turn_usage.input_tokens);
    rec.cumulative_usage.output_tokens = rec
        .cumulative_usage
        .output_tokens
        .saturating_add(turn_usage.output_tokens);
    rec.cumulative_usage.total_tokens = rec
        .cumulative_usage
        .total_tokens
        .saturating_add(turn_usage.total_tokens);
    if let Some(turn_cost) = &turn_usage.cost {
        let prev = rec
            .cumulative_usage
            .cost
            .as_ref()
            .map_or(0.0, |existing| existing.amount);
        rec.cumulative_usage.cost = AcpCostTelemetry::usd(prev + turn_cost.amount);
    }
    if let Some(window) = context_window_size {
        let used = rec.cumulative_usage.total_tokens;
        turn_usage = turn_usage.with_context_window(window, used);
        rec.cumulative_usage.context_window_size = Some(window);
        rec.cumulative_usage.context_window_used = Some(used);
    }
    rec.pending_usage.insert((run_id, turn_id), turn_usage);
}
