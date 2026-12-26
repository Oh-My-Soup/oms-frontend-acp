# oms-frontend-acp

Agent Client Protocol (ACP) server for [OMS](https://github.com/Oh-My-Soup/oms-next), so an editor or other ACP client can drive the agent with JSON-RPC 2.0 over stdio.

## Use

```bash
oms-next module enable acp --apply
```

Configure your ACP client to launch this command:

```bash
oms-next acp
```

- Needs a provider module and its credentials. The provider and model come from your `oms-next` config, or from `--provider` and `--model`.
- `--workspace` sets the default working directory. A client can override it with `cwd` when it creates or loads a session.
- A tool call that needs approval asks the client with `session/request_permission` and waits until the client answers, cancels the turn, or disconnects. Pass `--auto-approve` to approve all calls.
- `mcpServers` from the client are not connected. The session opens without them.
- Images in a prompt do not reach the model. `initialize` reports `image: false`.
- Messages are newline-delimited. Send `initialize` first.

Supported methods: `initialize`, `authenticate`, `session/new`, `session/load`, `session/list`, `session/resume`, `session/fork`, `session/close`, `session/set_mode`, `session/set_config_option`, `session/prompt`, `session/cancel`, and `_session/steering`. Bidirectional client requests (`session/request_permission`, `elicitation/create`, `fs/*`, `terminal/*`) and `session/update` notifications (`available_commands_update`, `current_mode_update`, `config_option_update`, `usage_update`, tool/message/thought streams) flow over the same newline-delimited JSON-RPC 2.0 channel.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine`, and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
