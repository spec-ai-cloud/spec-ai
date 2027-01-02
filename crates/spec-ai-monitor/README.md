# spec-ai-monitor

Server-rendered Rust + [Topcoat](https://github.com/tokio-rs/topcoat) live monitor for `spec-ai-otel-relay` signals (trace waterfalls, agent tool/policy decisions, metrics, logs) and neocortex `.behavior.json` experiment comparisons.

## Run

```bash
cargo run -p spec-ai-monitor
```

Open `http://127.0.0.1:41537`.

## Configuration

| Flag | Env var | Default | Description |
| --- | --- | --- | --- |
| `--host` | `HOST` | `127.0.0.1` | HTTP bind interface |
| `--port` | `PORT` | `41537` | HTTP listen port |
| `--endpoint` | `OTEL_RELAY_ENDPOINT` | `tcp://127.0.0.1:47111` | ZeroMQ PUB endpoint from `spec-ai-otel-relay` |
| `--capture-dir` | `BEHAVIOR_CAPTURE_DIR` | *(unset)* | Optional directory to watch for `.behavior.json` captures |

## Trace cards

Send a message, select a trace or load the sample. Memory, Neural Inspector, Waterfall,
Dataflow, State Machine and Settling Sequence appear together. Select a waterfall row
or span above the cards to highlight it across the diagrams.

## Memory

The Memory card follows the active turn
from history gating through recall and the final index update. Compare the estimated
history bytes before compaction with the full history window. Each selected exchange
shows its turn number, retrieval route and available match scores. The latest exchange
can be kept for continuity even without a match.

Use **View trace** on a saved turn to replay its recorded selection. The memory event
contains no message text or vectors. Relay traces show aggregate counts only. Older
traces without memory events have no breakdown.

## Neural Inspector

The Neural Inspector card follows
the local controller from intake through policy decisions, tool gates and episode reward.
Hover over heatmap cells for raw signed activations and policy bars for logits.
Masked actions were ineligible. Reward reflects execution completion. Answer accuracy is unmeasured.

Use the arrows or slider to revisit events while the agent continues running.
**Live** resumes following the turn. **Latest** returns to its final event.
Open **History → View trace** to replay a recorded turn. Older sessions without
controller events cannot show these values. The inspector does not access the
hosted language model's internal layers.

## Local coding agent

On localhost, send a prompt directly in the Agent panel. On first launch the agent
uses the working directory, the default Groq models and the server's `GROQ_API_KEY`.
No settings file or setup step is required. **Agent → Settings** lets you override
these defaults. Saved changes apply immediately and persist across launches.
Listeners outside loopback provide telemetry only.

- Give each workspace a stable ID, a display name and an existing absolute directory.
- Give each model a stable ID, a display name, primary and scout model IDs, and an
  OpenAI-compatible provider URL. Use HTTPS for remote providers. Loopback HTTP
  is supported for local providers.
- Enter the **name** of the server environment variable containing your API key
  (default `GROQ_API_KEY`). Keep the secret itself out of settings.
- Use the default Blink model or specify a local directory containing
  `tokenizer.json` and `model.safetensors`. The first use may download the model.

Use only on a trusted, single-user machine. **The agent can edit files and run shell
commands with the monitor process's OS permissions without further approval.** The
workspace sets the shell's working directory and provides no OS sandbox. Prompts
and tool results may be sent to the configured provider. Keep secrets out of prompts,
commands and project files. Agent mode requires a loopback listener. The page supplies
a fresh per-launch credential for same-origin agent requests. Any local process that
can load the page can obtain that credential.

Press Enter to send or Shift+Enter for a newline. Changing either selector starts a
new chat. One turn can run at a time. You can browse History during a turn and
return with Running. Stop cancels outstanding work and leaves completed edits in
place. Steps and tools update live, and the answer appears when the model finishes.
View trace opens the saved execution in the dashboard, even without a relay.

Settings, chats and compact traces are stored in `spec-ai-monitor/sessions` under the local
application data directory (on macOS, `~/Library/Application Support`). On Unix,
the directory and records use modes 0700 and 0600. History is local plaintext.
A restart marks unfinished turns interrupted. Removing a workspace or model from
the configuration leaves its chats readable. Delete an idle chat from History
to remove its record. Dashboard Clear only clears telemetry.

## Endpoints

- `GET /` — Server-rendered Topcoat live dashboard
- `GET /stream` — SSE stream of rendered Topcoat HTML dashboard updates (`event: dashboard`)
- `GET /events` — SSE stream of JSON `ViewerEvent` payloads
- `GET /health` — JSON relay connection & heartbeat status
- `POST /action/*` — Interactive controls (pause/resume, clear, service filter, trace selection, behavior capture upload/pin/tick selection)
- `GET /action/behavior/export?tick=<n>&expected=<c>` — Download `regression.fixture.json`
