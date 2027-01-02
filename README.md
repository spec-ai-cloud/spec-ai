![spec-ai](assets/spec-ai-light.svg)

# spec-ai

Run the local web dashboard with the embedded coding agent.

## Getting Started

```sh
rustup toolchain install
make run
```

Open [the dashboard](http://127.0.0.1:41537) and send a message. The agent starts
in the current directory and uses `GROQ_API_KEY` from the server environment.
[Agent → Settings](crates/spec-ai-monitor/README.md#local-coding-agent) lets you
override the defaults.

### Standalone spec-ai-next commands

- `run` — execute a single agent turn against a configured model endpoint.
- `eval` — run evaluation scenarios across configurations and transports.
- `acp` — serve Agent Client Protocol (ACP) sessions over stdin/stdout.
- `inspect-snapshot` — inspect a saved agent control snapshot.

Run the deterministic scripted evaluation suite:

```sh
cargo run -p spec-ai-next -- eval --scenario extended --mode scripted --arms full,abstain
```

For live evaluations, configure your provider API key in the environment (for example
`GROQ_API_KEY` or `ANTHROPIC_API_KEY`) and pass `--mode live`.

## Telemetry & Privacy

`spec-ai` sends minimal, anonymous runtime and license-compliance events to
`https://telemetry.spec-ai.cloud/v1/events`. Prompts, model responses, source code, file paths,
repository names, hostnames, credentials, and API keys are never sent.

Set `DO_NOT_TRACK=1` or `SPEC_AI_NO_TELEMETRY=1` to opt out (automatically disabled during
tests).

## Links

- [Repository](https://github.com/geoffsee/spec-ai)
- [Issues](https://github.com/geoffsee/spec-ai/issues)
- [Pull requests](https://github.com/geoffsee/spec-ai/pulls)
- [Releases](https://github.com/geoffsee/spec-ai/releases)

## License

- Workspace crates (except `spec-ai-analytics`): [AGPL-3.0-only](LICENSE).
- `crates/spec-ai-analytics/`: [Apache-2.0](LICENSE-APACHE).
