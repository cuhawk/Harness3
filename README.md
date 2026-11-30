# Harness Agent (`Harness3`)

**What happens when `kill -9` hits your tool-calling agent right after `charge_card` commits and 2 milliseconds before the checkpoint flushes?**

Most agent frameworks silently double-charge, orphan `pending_writes`, or drop mid-stream turn state. Harness3 ships both a **SQLite WAL write-ahead durable execution engine** (`DurableEngine`) and **`agent-chaos`** — a 60-second deterministic `SIGKILL` fault-injection harness that spawns real child worker processes, kills them with `proc.kill()` at four exact crash boundaries, and audits every external side effect in an idempotency-counted SQLite ledger.

[![Architecture & Case Study](https://img.shields.io/badge/Case%20Study-sourald.com-0ea5e9?style=flat-square)](https://sourald.com/writing/deterministic-agent-evals-and-kv-routing/) [![Interactive Demos](https://img.shields.io/badge/Live%20Demos-sourald.com%2Fdemos-6366f1?style=flat-square)](https://sourald.com/demos/)

![agent-chaos deterministic SIGKILL terminal demo](assets/agent_chaos_demo.gif)

---

## Measured Crash-Boundary Matrix (`N = 20` real OS kills per cell, 240 total)

Every trial spawns a real child Python worker (`subprocess.Popen`), executes a 3-step external tool workflow (`charge_card` → `write_record` → `send_webhook`) against an independent SQLite side-effect ledger, fires a hard OS kill (`proc.kill()` = `SIGKILL` on POSIX / `TerminateProcess` on Windows) at the exact boundary, spawns a fresh replacement worker to resume, and audits the ledger and checkpoint store.

| Runtime | `pre_checkpoint` | `post_write_pre_ack` | `mid_stream` | `on_cancel` | Total Dups | Orphans / Corrupt | Median Recovery |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `naive_retry` | ✘ 0/20 (20 dups) | ✘ 0/20 (40 dups) | ✘ 0/20 (60 dups) | ✘ 0/20 (40 dups) | **160** | 20/80 | 94.6–106.1 ms |
| `uncoordinated_checkpoint` | ✘ 0/20 (20 dups) | ✘ 0/20 (20 dups) | ✘ 0/20 (20 dups) | ✘ 0/20 (20 dups) | **80** | 40/80 | 95.9–161.3 ms |
| **`harness3_wal_journal`** | **✔ 20/20 (0 dups)** | **✔ 20/20 (0 dups)** | **✔ 20/20 (0 dups)** | **✔ 20/20 (0 dups)** | **0** | **0/80** | **28.8–77.0 ms** |

![agent-chaos crash-boundary comparison chart](assets/agent_chaos_matrix.png)

- Full measured data: [`benchmarks/agent_chaos_matrix.csv`](benchmarks/agent_chaos_matrix.csv) · [`benchmarks/agent_chaos_matrix.json`](benchmarks/agent_chaos_matrix.json)
- Crash boundaries match documented production durability bugs (`langchain-ai/langgraph#7417`, `#8039`, `#5672`; `openai/codex#9203`):
  1. `pre_checkpoint` — external side effect commits before checkpoint persists.
  2. `post_write_pre_ack` — partial write (`put_writes`) persists before checkpoint pointer (`put`) advances and acknowledges.
  3. `mid_stream` — streaming turn emits partial deltas before final turn checkpoint flushes.
  4. `on_cancel` — abrupt process kill mid-in-flight tool call after side effect fires.

## Run in 60 Seconds

```bash
python -m pip install -e '.[test]'
agent-chaos run --trials 20 --workers 4 \
  --csv benchmarks/agent_chaos_matrix.csv \
  --json benchmarks/agent_chaos_matrix.json
```

Or invoke as a module without installing console scripts:

```bash
python -m harness_agent.agent_chaos run --trials 20 --workers 4
```

Claude Code / Codex agent skill wrapper: [`skills/agent-chaos/SKILL.md`](skills/agent-chaos/SKILL.md) · Machine index: [`llms.txt`](llms.txt).

## What I'd Distrust / Scope Boundaries

- **External provider idempotency is a contract, not magic.** `harness3_wal_journal` eliminates local checkpoint/write split-brain via SQLite WAL `BEGIN IMMEDIATE` transactions and supplies a cryptographic deterministic `operation` key (`fingerprint(["harness-step-v1", tenant, run_id, definition, index])`) to every tool invocation. If a downstream HTTP API ignores idempotency keys entirely, no client-side journal can prevent a duplicate commit in the window between the remote provider's commit and the local ACK.
- **Single-node SQLite serialization.** SQLite WAL serializes concurrent writers cleanly on a single host (`busy_timeout=30000`), which keeps local crash recovery deterministic and fast, but high-fanout multi-host clusters require porting the same `operation`-key + atomic checkpoint protocol onto PostgreSQL or a distributed transactional store.
- **Measured recovery latency includes WAL replay only, not LLM round-trips.** The `28.8–77.0 ms` median recovery times measure deterministic worker resume + SQLite WAL/ledger replay on local NVMe SSD (Windows 11, Python 3.12.10); real network tool latency and model inference time will dominate wall-clock end-to-end resume time.
- **Controlled fault boundaries vs. arbitrary kernel faults.** `agent-chaos` injects deterministic `proc.kill()` kills at four known architectural race windows; it does not simulate filesystem bit-rot, disabled `fsync`, or power-loss disk controller cache corruption.

---

## Architecture & Existing Runtime

![Harness3 verified terminal benchmark](assets/demo-terminal.svg)

Harness Agent is a local tool-calling runtime with saved workflows, delegation,
and an MCP bridge. Wave 5 adds an explicit durable execution path and tenant
authorization for host-configured tool calls.

```text
 Authenticated host ---- tenant policy <---- authenticated human
          |                  |                 signed approval
          |                  +------> JSON decision + OTel span
          v                  |
 Explicit plan ----> Durable Engine -----> Registered tool adapter
          ^                  |                     |
          |                  v                     v
          +---- resume --- SQLite            Provider deduplication
                          checkpoints        using operation key
                          retry state
                          dead letters

 Tenant-configured AgentRuntime ----> same tenant policy ----> tenant tools
```

## Durable workflows

Construct a `DurableEngine` with a persistent database path, a `TenantPolicy`,
and a mapping of trusted tool names to `Tool` adapters. Pass the host-authenticated
`Principal`, a tenant-unique run ID, and an ordered list of `Step` objects to
`run`. Pass a new definition version when changing adapter semantics.

`resume(principal, run_id)` reloads the persisted plan and continues at the
first uncommitted step. The status indicates completion, an authorization
block, a scheduled retry, or a dead letter. `queue(principal)` lists ready runs.
Use `dead_letters=True` to list terminal failures. Tool exceptions consume the
step's retry budget, with exponential delays capped by configuration. A process
exit rolls back the current transaction so a replacement worker can retry it.

For local effects, use the SQLite transaction supplied to the adapter and let
the engine commit it with the checkpoint. For remote effects, the provider
must record the supplied idempotency key atomically with the effect and return
the original result when the key is repeated. This covers the window between
a provider commit and the local checkpoint. SQLite serializes writes across
workers, so keep adapter calls bounded. Saved prompt workflows continue to run
through the existing `workflow_run` tool. Durable plans use the explicit engine
API and registered adapters.

## Tenant policy and approvals

The host supplies subject-to-role memberships and role-to-tool grants keyed by
tenant. The host also controls the signing key and tool registrations. In
tenant mode, pass `TenantToolAccess` to `AgentRuntime` with tool instances scoped
to that tenant's resources. Keep unrestricted delegation and generic tool
proxies outside the tenant tool mapping.

When a durable step returns `awaiting_approval`, its authorization object
identifies the requester, operation, tool, and argument hash. Show the original
arguments to an authenticated reviewer in the same tenant, sign the matching
`ToolCall` using `TenantPolicy.sign`, and pass the approval to `resume` keyed
by step ID. For live runtime calls, a host approval callback can confirm and
sign the same binding. The authorization event is emitted as JSON at INFO
level. Configure an OpenTelemetry SDK exporter to collect authorization spans
and correlate them with the event's trace and span IDs.

## Verification

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m benchmarks.run_bench
python -m harness_agent.agent_chaos run --trials 20
```

Observed locally in Codex Cloud on Linux with Python 3.12.14. Pytest passed
**300 tests and 13 subtests**. Replay recovered from **6 process exits with 0
duplicate side effects**. Across 200 samples per metric, checkpoint overhead
was **1.4042 ms p50 / 2.2433 ms p95** and HITL signing and authorization was
**0.0233 ms p50 / 0.0509 ms p95**.

The benchmark measures the interval from a no-op adapter to the committed
checkpoint and return. HITL timing covers signing and verification in-process,
without human response time or span exporter overhead. See
[benchmark results](benchmarks/RESULTS.md) and
[`agent-chaos` matrix](benchmarks/agent_chaos_matrix.csv).
