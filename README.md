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
- Tool calls that need approval are denied. Pass `--auto-approve` to approve them all instead.
- Messages are newline-delimited. Send `initialize` first.

Supported methods: `initialize`, `session/new`, `session/load`, `session/fork`, `session/prompt`, `session/cancel` and `_session/steering`. Progress arrives as `session/update` notifications.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` and `oms-engine` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
