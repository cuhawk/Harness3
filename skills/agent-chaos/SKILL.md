---
name: agent-chaos
description: Run deterministic SIGKILL fault-injection benchmarks against durable agent runtimes using Harness3's SQLite side-effect ledger to verify zero duplicate side effects and clean crash recovery across four crash boundaries.
---

# agent-chaos

Use this skill whenever verifying crash-recovery guarantees, checkpoint atomicity, or side-effect idempotency for a tool-calling agent runtime.

## Quick Run (60 seconds)

```bash
pip install -e .
agent-chaos run --trials 20 --workers 4 \
  --csv benchmarks/agent_chaos_matrix.csv \
  --json benchmarks/agent_chaos_matrix.json
```

Or without console-script installation:

```bash
python -m harness_agent.agent_chaos run --trials 20 --workers 4
```

## Crash Boundaries Tested

Every trial spawns a real child OS worker via `subprocess.Popen`, waits for the exact boundary marker, kills the worker with hard `proc.kill()` (`SIGKILL` / `TerminateProcess`), spawns a fresh replacement worker to resume, and audits the SQLite `side_effect_log` and checkpoint database:

1. `pre_checkpoint` — external side effect (`charge_card`) commits, worker killed before checkpoint persists.
2. `post_write_pre_ack` — staged write (`write_record`) executes, worker killed before checkpoint commit/acknowledgment (reproduces split `put_writes` / `put` ordering races).
3. `mid_stream` — final step (`send_webhook`) emits partial stream chunks, worker killed before final turn state flushes.
4. `on_cancel` — worker abruptly hard-killed mid-in-flight tool call after side effect fires.

## Interpreting Output

- **PASS (`✔`)**: `N/N` clean recoveries, `0` duplicate applied side effects in `ledger.db`, `0` orphaned `pending_writes` or unfinalized stream attempts, and verified idempotent replays via deterministic operation keys.
- **FAIL (`✘`)**: Any duplicate applied side effect (`applied = 1` repeated for the same tool), orphaned uncommitted write, or truncated stream.

## Re-rendering Visual Artifacts

```bash
agent-chaos render --json benchmarks/agent_chaos_matrix.json \
  --gif assets/agent_chaos_demo.gif \
  --chart assets/agent_chaos_matrix.png
```
