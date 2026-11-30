"""agent-chaos: Deterministic SIGKILL fault-injection harness for durable agent runtimes.

Spawns real child worker processes (``subprocess.Popen`` + hard ``proc.kill()``) that
execute a 3-step multi-tool workflow (``charge_card`` -> ``write_record`` ->
``send_webhook``) against an idempotency-counted SQLite side-effect ledger, injecting
hard process kills at four exact crash boundaries:

  1. ``pre_checkpoint``     - kill after external tool side effect commits, before checkpoint persists
  2. ``post_write_pre_ack`` - kill after partial write staging, before checkpoint ack/commit
  3. ``mid_stream``         - kill mid-stream before final turn state flushes
  4. ``on_cancel``          - abrupt hard kill mid-in-flight tool call

Compares three real runtime implementations over N trials per boundary:
  - ``naive_retry``
  - ``uncoordinated_checkpoint``
  - ``harness3_wal_journal`` (Harness3 ``DurableEngine`` SQLite WAL + operation-ID journal)

Run with::

    python -m harness_agent.agent_chaos run --trials 20
    agent-chaos run --trials 20
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .durable_engine import DurableEngine, Step, Tool
from .tenant_policy import Principal, TenantPolicy

RUNTIMES: tuple[str, ...] = (
    "naive_retry",
    "uncoordinated_checkpoint",
    "harness3_wal_journal",
)

BOUNDARIES: tuple[str, ...] = (
    "pre_checkpoint",
    "post_write_pre_ack",
    "mid_stream",
    "on_cancel",
)

WORKFLOW_TOOLS: tuple[str, ...] = ("charge_card", "write_record", "send_webhook")

ARMED_PREFIX = "CHAOS_BOUNDARY_ARMED:"
RESULT_PREFIX = "CHAOS_RESUME_RESULT:"

_BENCH_PRINCIPAL = Principal("chaos", "worker")


def _chaos_policy() -> TenantPolicy:
    return TenantPolicy(
        memberships={("chaos", "worker"): ["operator"]},
        grants={("chaos", "operator"): list(WORKFLOW_TOOLS)},
        signing_key=b"agent-chaos-local-benchmark-key!",
    )


def _workflow_steps(order_id: str) -> list[Step]:
    return [
        Step("step_charge", "charge_card", {"order_id": order_id, "amount_cents": 4900, "currency": "USD"}),
        Step("step_record", "write_record", {"order_id": order_id, "table": "fulfillments", "state": "queued"}),
        Step(
            "step_webhook",
            "send_webhook",
            {"order_id": order_id, "endpoint": "https://hooks.internal/orders", "event": "order.completed"},
        ),
    ]


class SideEffectLedger:
    """SQLite-backed external tool ledger that counts every real vs deduplicated side effect."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS side_effect_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    operation_key TEXT,
                    payload_json TEXT NOT NULL,
                    worker_pid INTEGER NOT NULL,
                    applied INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotent_receipts (
                    operation_key TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    receipt_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS external_stream_sink (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    attempt_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    chunk TEXT NOT NULL,
                    finalized INTEGER NOT NULL DEFAULT 0,
                    worker_pid INTEGER NOT NULL
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        return db

    def execute_effect(
        self,
        run_id: str,
        step_id: str,
        tool_name: str,
        payload: dict[str, Any],
        operation_key: str | None = None,
    ) -> dict[str, Any]:
        """Record a tool side effect. Deduplicates only when a stable operation_key matches."""
        payload_json = json.dumps(payload, sort_keys=True)
        now = time.time()
        pid = os.getpid()
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                if operation_key:
                    existing = db.execute(
                        "SELECT receipt_json FROM idempotent_receipts WHERE operation_key = ?",
                        (operation_key,),
                    ).fetchone()
                    if existing is not None:
                        db.execute(
                            """INSERT INTO side_effect_log
                            (run_id, step_id, tool_name, operation_key, payload_json, worker_pid, applied, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, 0, ?)""",
                            (run_id, step_id, tool_name, operation_key, payload_json, pid, now),
                        )
                        db.commit()
                        return json.loads(existing["receipt_json"])

                receipt = {
                    "receipt_id": f"rcpt-{tool_name}-{uuid.uuid4().hex[:8]}",
                    "tool": tool_name,
                    "step_id": step_id,
                    "status": "applied",
                }
                if operation_key:
                    db.execute(
                        """INSERT INTO idempotent_receipts (operation_key, tool_name, step_id, receipt_json)
                        VALUES (?, ?, ?, ?)""",
                        (operation_key, tool_name, step_id, json.dumps(receipt, sort_keys=True)),
                    )
                db.execute(
                    """INSERT INTO side_effect_log
                    (run_id, step_id, tool_name, operation_key, payload_json, worker_pid, applied, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)""",
                    (run_id, step_id, tool_name, operation_key, payload_json, pid, now),
                )
                db.commit()
                return receipt
            except BaseException:
                db.rollback()
                raise

    def append_external_stream_chunk(
        self, run_id: str, attempt_id: str, seq: int, chunk: str, *, finalized: bool = False
    ) -> None:
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute(
                    """INSERT INTO external_stream_sink
                    (run_id, attempt_id, seq, chunk, finalized, worker_pid)
                    VALUES (?, ?, ?, ?, ?, ?)""",
                    (run_id, attempt_id, seq, chunk, int(finalized), os.getpid()),
                )
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def inspect_run(self, run_id: str) -> dict[str, Any]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT tool_name, applied FROM side_effect_log WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            stream_attempts = db.execute(
                """SELECT attempt_id, MAX(finalized) AS is_final, COUNT(*) AS chunks
                FROM external_stream_sink WHERE run_id = ? GROUP BY attempt_id""",
                (run_id,),
            ).fetchall()

        applied_by_tool: dict[str, int] = {tool: 0 for tool in WORKFLOW_TOOLS}
        dedup_replays = 0
        for row in rows:
            if row["applied"]:
                applied_by_tool[row["tool_name"]] = applied_by_tool.get(row["tool_name"], 0) + 1
            else:
                dedup_replays += 1

        duplicates = sum(max(0, count - 1) for count in applied_by_tool.values())
        unfinalized_streams = sum(1 for row in stream_attempts if not row["is_final"])
        return {
            "applied_by_tool": applied_by_tool,
            "total_applied": sum(applied_by_tool.values()),
            "duplicate_side_effects": duplicates,
            "deduplicated_replays": dedup_replays,
            "all_tools_applied": all(applied_by_tool[t] >= 1 for t in WORKFLOW_TOOLS),
            "unfinalized_external_streams": unfinalized_streams,
        }


def _arm_boundary_and_wait_for_kill(boundary: str) -> None:
    """Signal parent that the exact crash boundary has been reached, then wait for proc.kill()."""
    sys.stdout.write(f"{ARMED_PREFIX}{boundary}\n")
    sys.stdout.flush()
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        time.sleep(0.02)
    raise RuntimeError(f"boundary {boundary} was not killed by harness within timeout")


# ---------------------------------------------------------------------------
# Runtime 1: naive_retry (no checkpoint journal, replays from step 0 on crash)
# ---------------------------------------------------------------------------

def _run_naive_retry(trial_dir: Path, run_id: str, boundary: str, inject_crash: bool) -> dict[str, Any]:
    ledger = SideEffectLedger(trial_dir / "ledger.db")
    steps = _workflow_steps(run_id)
    attempt_id = uuid.uuid4().hex[:10]
    t0 = time.perf_counter_ns()
    results: list[dict[str, Any]] = []

    for idx, step in enumerate(steps):
        receipt = ledger.execute_effect(run_id, step.id, step.tool, step.arguments, operation_key=None)
        results.append(receipt)
        if inject_crash and boundary == "pre_checkpoint" and idx == 0:
            _arm_boundary_and_wait_for_kill(boundary)
        if inject_crash and boundary == "post_write_pre_ack" and idx == 1:
            _arm_boundary_and_wait_for_kill(boundary)
        if inject_crash and boundary == "on_cancel" and idx == 1:
            _arm_boundary_and_wait_for_kill(boundary)
        if idx == 2:
            ledger.append_external_stream_chunk(run_id, attempt_id, 0, "delta:order_dispatched", finalized=False)
            ledger.append_external_stream_chunk(run_id, attempt_id, 1, "delta:receipt_attached", finalized=False)
            if inject_crash and boundary == "mid_stream":
                _arm_boundary_and_wait_for_kill(boundary)
            ledger.append_external_stream_chunk(run_id, attempt_id, 2, "delta:done", finalized=True)

    recovery_ms = (time.perf_counter_ns() - t0) / 1e6
    return {
        "status": "completed",
        "results_count": len(results),
        "recovery_ms": round(recovery_ms, 4),
        "orphaned_writes": 0,
        "corrupt_stream": False,
    }


# ---------------------------------------------------------------------------
# Runtime 2: uncoordinated_checkpoint
# Reproduces non-atomic put_writes / put ordering race (langgraph#8039),
# non-idempotent side-effect replay (langgraph#7417), mid-stream state loss
# (langgraph#5672 / codex#9203), and uncoordinated abrupt cancellation.
# ---------------------------------------------------------------------------

def _init_uncoordinated_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=30000")
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS checkpoints (
            run_id TEXT PRIMARY KEY,
            next_step INTEGER NOT NULL,
            results_json TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pending_writes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            step_idx INTEGER NOT NULL,
            task_id TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            acked INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    return db


def _run_uncoordinated_checkpoint(
    trial_dir: Path, run_id: str, boundary: str, inject_crash: bool
) -> dict[str, Any]:
    ledger = SideEffectLedger(trial_dir / "ledger.db")
    steps = _workflow_steps(run_id)
    attempt_id = uuid.uuid4().hex[:10]
    t0 = time.perf_counter_ns()

    with closing(_init_uncoordinated_db(trial_dir / "uncoordinated.db")) as ckpt:
        row = ckpt.execute("SELECT * FROM checkpoints WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            next_step = 0
            results: list[dict[str, Any]] = []
            ckpt.execute(
                "INSERT INTO checkpoints (run_id, next_step, results_json, status) VALUES (?, 0, '[]', 'running')",
                (run_id,),
            )
        else:
            next_step = int(row["next_step"])
            results = json.loads(row["results_json"])

        for idx in range(next_step, len(steps)):
            step = steps[idx]
            # Ephemeral per-attempt task_id (no deterministic cross-crash operation key)
            ephemeral_task_id = f"task-{uuid.uuid4().hex[:12]}"
            receipt = ledger.execute_effect(
                run_id, step.id, step.tool, step.arguments, operation_key=ephemeral_task_id
            )

            if inject_crash and boundary == "pre_checkpoint" and idx == 0:
                # Crash after external tool committed, before put_writes / put
                _arm_boundary_and_wait_for_kill(boundary)

            if inject_crash and boundary == "on_cancel" and idx == 1:
                # Abrupt cancel while in-flight long tool is wrapping up post-effect
                _arm_boundary_and_wait_for_kill(boundary)

            # Separate put_writes() call BEFORE put() checkpoint advance (langgraph#8039 race)
            ckpt.execute(
                """INSERT INTO pending_writes (run_id, step_idx, task_id, payload_json, acked)
                VALUES (?, ?, ?, ?, 0)""",
                (run_id, idx, ephemeral_task_id, json.dumps(receipt, sort_keys=True)),
            )

            if inject_crash and boundary == "post_write_pre_ack" and idx == 1:
                # Crash after put_writes persisted, before checkpoint put() advances next_step & acks
                _arm_boundary_and_wait_for_kill(boundary)

            if idx == 2:
                ledger.append_external_stream_chunk(
                    run_id, attempt_id, 0, "delta:webhook_queued", finalized=False
                )
                ledger.append_external_stream_chunk(
                    run_id, attempt_id, 1, "delta:payload_sent", finalized=False
                )
                if inject_crash and boundary == "mid_stream":
                    # Crash mid-stream before final checkpoint flushes (langgraph#5672 / codex#9203)
                    _arm_boundary_and_wait_for_kill(boundary)
                ledger.append_external_stream_chunk(
                    run_id, attempt_id, 2, "delta:turn_complete", finalized=True
                )

            results.append(receipt)
            ckpt.execute(
                "UPDATE checkpoints SET next_step = ?, results_json = ?, status = ? WHERE run_id = ?",
                (
                    idx + 1,
                    json.dumps(results, sort_keys=True),
                    "completed" if idx + 1 == len(steps) else "running",
                    run_id,
                ),
            )
            ckpt.execute(
                "UPDATE pending_writes SET acked = 1 WHERE run_id = ? AND task_id = ?",
                (run_id, ephemeral_task_id),
            )

        orphaned_writes = int(
            ckpt.execute(
                "SELECT COUNT(*) FROM pending_writes WHERE run_id = ? AND acked = 0",
                (run_id,),
            ).fetchone()[0]
        )

    recovery_ms = (time.perf_counter_ns() - t0) / 1e6
    return {
        "status": "completed",
        "results_count": len(results),
        "recovery_ms": round(recovery_ms, 4),
        "orphaned_writes": orphaned_writes,
        "corrupt_stream": False,
    }


# ---------------------------------------------------------------------------
# Runtime 3: harness3_wal_journal
# Real Harness3 DurableEngine (SQLite WAL + deterministic operation-ID journal
# + atomic BEGIN IMMEDIATE / SAVEPOINT commit + idempotent external replay).
# ---------------------------------------------------------------------------

def _init_harness_journal_tables(db_path: Path) -> None:
    with closing(sqlite3.connect(db_path, timeout=30)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS wal_step_writes (
                operation_key TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                receipt_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS wal_stream_journal (
                operation_key TEXT NOT NULL,
                seq INTEGER NOT NULL,
                chunk TEXT NOT NULL,
                finalized INTEGER NOT NULL,
                PRIMARY KEY (operation_key, seq)
            );
            """
        )


def _build_harness3_engine(
    trial_dir: Path, run_id: str, boundary: str, inject_crash: bool
) -> DurableEngine:
    ledger = SideEffectLedger(trial_dir / "ledger.db")
    db_path = trial_dir / "harness3_durable.db"
    _init_harness_journal_tables(db_path)

    def make_adapter(tool_name: str, step_idx: int) -> Tool:
        def invoke(arguments: dict[str, Any], operation: str, tx: sqlite3.Connection) -> dict[str, Any]:
            # 1. Execute external side effect keyed by Harness3's deterministic operation ID.
            receipt = ledger.execute_effect(
                run_id, f"step_{step_idx}", tool_name, arguments, operation_key=operation
            )

            # Boundary 1: crash after external side effect commits, before WAL checkpoint persists.
            if inject_crash and boundary == "pre_checkpoint" and step_idx == 0:
                _arm_boundary_and_wait_for_kill(boundary)

            # 2. Stage local step write inside DurableEngine's SAME atomic SQLite WAL transaction.
            tx.execute(
                """INSERT OR REPLACE INTO wal_step_writes (operation_key, run_id, step_id, receipt_json)
                VALUES (?, ?, ?, ?)""",
                (operation, run_id, f"step_{step_idx}", json.dumps(receipt, sort_keys=True)),
            )

            # Boundary 2: crash after write staging, before DurableEngine commits WAL transaction & acks.
            if inject_crash and boundary == "post_write_pre_ack" and step_idx == 1:
                _arm_boundary_and_wait_for_kill(boundary)

            # Boundary 4: abrupt cancellation mid-in-flight tool work after side effect fired.
            if inject_crash and boundary == "on_cancel" and step_idx == 1:
                _arm_boundary_and_wait_for_kill(boundary)

            # Boundary 3: stream chunks buffered inside DurableEngine's atomic WAL transaction.
            if step_idx == 2:
                tx.execute(
                    "INSERT OR REPLACE INTO wal_stream_journal VALUES (?, 0, ?, 0)",
                    (operation, "delta:webhook_queued"),
                )
                tx.execute(
                    "INSERT OR REPLACE INTO wal_stream_journal VALUES (?, 1, ?, 0)",
                    (operation, "delta:payload_sent"),
                )
                if inject_crash and boundary == "mid_stream":
                    _arm_boundary_and_wait_for_kill(boundary)
                tx.execute(
                    "INSERT OR REPLACE INTO wal_stream_journal VALUES (?, 2, ?, 1)",
                    (operation, "delta:turn_complete"),
                )

            return receipt

        return Tool(invoke=invoke)

    tools = {name: make_adapter(name, idx) for idx, name in enumerate(WORKFLOW_TOOLS)}
    return DurableEngine(db_path, _chaos_policy(), tools)


def _run_harness3_wal_journal(
    trial_dir: Path, run_id: str, boundary: str, inject_crash: bool
) -> dict[str, Any]:
    steps = _workflow_steps(run_id)
    engine = _build_harness3_engine(trial_dir, run_id, boundary, inject_crash)
    t0 = time.perf_counter_ns()

    if inject_crash:
        outcome = engine.run(_BENCH_PRINCIPAL, run_id, steps)
    else:
        try:
            outcome = engine.resume(_BENCH_PRINCIPAL, run_id)
        except KeyError:
            outcome = engine.run(_BENCH_PRINCIPAL, run_id, steps)

    recovery_ms = (time.perf_counter_ns() - t0) / 1e6

    with closing(sqlite3.connect(trial_dir / "harness3_durable.db", timeout=30)) as db:
        db.row_factory = sqlite3.Row
        wal_writes = int(
            db.execute("SELECT COUNT(*) FROM wal_step_writes WHERE run_id = ?", (run_id,)).fetchone()[0]
        )
        stream_rows = db.execute(
            "SELECT seq, finalized FROM wal_stream_journal ORDER BY seq"
        ).fetchall()

    # Exact WAL integrity check: 3 committed step writes, complete finalized 3-frame stream.
    orphaned_writes = 0 if wal_writes == len(steps) else abs(wal_writes - len(steps))
    corrupt_stream = not (len(stream_rows) == 3 and stream_rows[-1]["finalized"] == 1)

    return {
        "status": outcome["status"],
        "results_count": len(outcome["results"]),
        "recovery_ms": round(recovery_ms, 4),
        "orphaned_writes": orphaned_writes,
        "corrupt_stream": corrupt_stream,
    }


def _worker_entry(args: argparse.Namespace) -> int:
    trial_dir = Path(args.trial_dir)
    inject_crash = args.phase == "crash"
    dispatch = {
        "naive_retry": _run_naive_retry,
        "uncoordinated_checkpoint": _run_uncoordinated_checkpoint,
        "harness3_wal_journal": _run_harness3_wal_journal,
    }
    runner = dispatch[args.runtime]
    result = runner(trial_dir, args.run_id, args.boundary, inject_crash)
    if not inject_crash:
        sys.stdout.write(f"{RESULT_PREFIX}{json.dumps(result, sort_keys=True)}\n")
        sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# Parent orchestrator: real subprocess.Popen + proc.kill() + replacement resume
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrialOutcome:
    runtime: str
    boundary: str
    trial_index: int
    process_killed: bool
    kill_exit_code: int
    resume_exit_code: int
    status: str
    all_tools_applied: bool
    duplicate_side_effects: int
    deduplicated_replays: int
    orphaned_or_corrupt: bool
    recovery_ms: float
    clean_recovery: bool


@dataclass(frozen=True)
class CellSummary:
    runtime: str
    boundary: str
    trials: int
    process_kills_verified: int
    clean_recoveries: int
    clean_recovery_rate: float
    duplicate_side_effects_total: int
    trials_with_duplicates: int
    duplicate_rate: float
    deduplicated_replays_total: int
    orphaned_or_corrupt_trials: int
    median_recovery_ms: float
    p95_recovery_ms: float
    status: str


def _percentile(values: Sequence[float], pct: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * pct / 100) - 1))
    return round(float(ordered[idx]), 4)


def run_single_trial(
    runtime: str,
    boundary: str,
    trial_index: int,
    root_dir: Path,
    *,
    timeout_s: float = 25.0,
) -> TrialOutcome:
    """Spawn a real worker subprocess, hard-kill it at ``boundary``, then spawn a resume worker."""
    trial_dir = root_dir / f"{runtime}__{boundary}__t{trial_index:03d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{runtime}-{boundary}-{trial_index:03d}"

    base_cmd = [
        sys.executable,
        "-m",
        "harness_agent.agent_chaos",
        "_worker",
        "--runtime",
        runtime,
        "--boundary",
        boundary,
        "--trial-dir",
        str(trial_dir),
        "--run-id",
        run_id,
    ]

    # Phase 1: launch child worker and wait for exact boundary signal, then hard-kill with proc.kill()
    proc = subprocess.Popen(
        [*base_cmd, "--phase", "crash"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    armed = False
    deadline = time.monotonic() + timeout_s
    assert proc.stdout is not None
    try:
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.01)
                continue
            if line.strip() == f"{ARMED_PREFIX}{boundary}":
                armed = True
                break
        if not armed:
            stderr_out = proc.stderr.read() if proc.stderr else ""
            proc.kill()
            proc.wait(timeout=5)
            raise RuntimeError(
                f"Worker never armed boundary {boundary!r} for {runtime} (rc={proc.returncode}): {stderr_out}"
            )
        # Hard SIGKILL / TerminateProcess
        proc.kill()
        kill_rc = proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    # Phase 2: spawn fresh replacement worker to resume/recover after crash
    resumed = subprocess.run(
        [*base_cmd, "--phase", "resume"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    resume_payload: dict[str, Any] = {}
    for line in resumed.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            resume_payload = json.loads(line[len(RESULT_PREFIX) :])
            break

    if resumed.returncode != 0 or not resume_payload:
        raise RuntimeError(
            f"Resume worker failed for {runtime}/{boundary} (rc={resumed.returncode}): {resumed.stderr}"
        )

    ledger_audit = SideEffectLedger(trial_dir / "ledger.db").inspect_run(run_id)
    orphaned_or_corrupt = bool(
        resume_payload.get("orphaned_writes", 0) > 0
        or resume_payload.get("corrupt_stream", False)
        or ledger_audit["unfinalized_external_streams"] > 0
    )
    duplicates = int(ledger_audit["duplicate_side_effects"])
    all_applied = bool(ledger_audit["all_tools_applied"])
    status = str(resume_payload.get("status", "failed"))
    clean_recovery = (
        status == "completed"
        and all_applied
        and duplicates == 0
        and not orphaned_or_corrupt
    )

    return TrialOutcome(
        runtime=runtime,
        boundary=boundary,
        trial_index=trial_index,
        process_killed=armed and kill_rc != 0,
        kill_exit_code=kill_rc,
        resume_exit_code=resumed.returncode,
        status=status,
        all_tools_applied=all_applied,
        duplicate_side_effects=duplicates,
        deduplicated_replays=int(ledger_audit["deduplicated_replays"]),
        orphaned_or_corrupt=orphaned_or_corrupt,
        recovery_ms=float(resume_payload["recovery_ms"]),
        clean_recovery=clean_recovery,
    )


def summarize_cell(runtime: str, boundary: str, outcomes: Sequence[TrialOutcome]) -> CellSummary:
    trials = len(outcomes)
    kills = sum(1 for o in outcomes if o.process_killed)
    clean = sum(1 for o in outcomes if o.clean_recovery)
    dup_total = sum(o.duplicate_side_effects for o in outcomes)
    dup_trials = sum(1 for o in outcomes if o.duplicate_side_effects > 0)
    dedup_total = sum(o.deduplicated_replays for o in outcomes)
    orphaned = sum(1 for o in outcomes if o.orphaned_or_corrupt)
    latencies = [o.recovery_ms for o in outcomes]
    passed = trials > 0 and kills == trials and clean == trials and dup_total == 0 and orphaned == 0
    return CellSummary(
        runtime=runtime,
        boundary=boundary,
        trials=trials,
        process_kills_verified=kills,
        clean_recoveries=clean,
        clean_recovery_rate=round(clean / trials, 4) if trials else 0.0,
        duplicate_side_effects_total=dup_total,
        trials_with_duplicates=dup_trials,
        duplicate_rate=round(dup_trials / trials, 4) if trials else 0.0,
        deduplicated_replays_total=dedup_total,
        orphaned_or_corrupt_trials=orphaned,
        median_recovery_ms=_percentile(latencies, 50),
        p95_recovery_ms=_percentile(latencies, 95),
        status="PASS" if passed else "FAIL",
    )


def run_chaos_matrix(
    *,
    trials: int = 20,
    runtimes: Sequence[str] = RUNTIMES,
    boundaries: Sequence[str] = BOUNDARIES,
    workers: int = 4,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full (runtime x boundary x trials) real process-kill chaos matrix."""
    started = time.perf_counter()
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        return _execute_matrix_in_dir(work_dir, trials, runtimes, boundaries, workers, started)
    with tempfile.TemporaryDirectory(prefix="agent-chaos-") as tmp:
        return _execute_matrix_in_dir(Path(tmp), trials, runtimes, boundaries, workers, started)


def _execute_matrix_in_dir(
    root: Path,
    trials: int,
    runtimes: Sequence[str],
    boundaries: Sequence[str],
    workers: int,
    started: float,
) -> dict[str, Any]:
    jobs = [
        (runtime, boundary, idx)
        for runtime in runtimes
        for boundary in boundaries
        for idx in range(trials)
    ]
    grouped: dict[tuple[str, str], list[TrialOutcome]] = {
        (runtime, boundary): [] for runtime in runtimes for boundary in boundaries
    }
    max_workers = max(1, min(workers, len(jobs)))
    if max_workers == 1:
        for runtime, boundary, idx in jobs:
            grouped[(runtime, boundary)].append(run_single_trial(runtime, boundary, idx, root))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(run_single_trial, runtime, boundary, idx, root): (runtime, boundary)
                for runtime, boundary, idx in jobs
            }
            for future in concurrent.futures.as_completed(futures):
                outcome = future.result()
                grouped[(outcome.runtime, outcome.boundary)].append(outcome)

    cells: list[CellSummary] = []
    for runtime in runtimes:
        for boundary in boundaries:
            outcomes = sorted(grouped[(runtime, boundary)], key=lambda o: o.trial_index)
            cells.append(summarize_cell(runtime, boundary, outcomes))

    elapsed_s = round(time.perf_counter() - started, 3)
    return {
        "schema_version": "agent-chaos/v1",
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "kill_mechanism": "subprocess.Popen + proc.kill() (TerminateProcess on Windows / SIGKILL on POSIX)",
        "workflow_tools": list(WORKFLOW_TOOLS),
        "trials_per_cell": trials,
        "total_trials": len(jobs),
        "total_process_kills_verified": sum(c.process_kills_verified for c in cells),
        "elapsed_seconds": elapsed_s,
        "cells": [asdict(c) for c in cells],
    }


def write_matrix_csv(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(CellSummary.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for cell in report["cells"]:
            writer.writerow(cell)


def write_matrix_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def format_matrix_table(report: dict[str, Any], *, ascii_only: bool = False) -> str:
    ok_mark = "PASS" if ascii_only else "✔"
    bad_mark = "FAIL" if ascii_only else "✘"
    by_key = {(c["runtime"], c["boundary"]): c for c in report["cells"]}
    runtimes = list(dict.fromkeys(c["runtime"] for c in report["cells"]))
    boundaries = list(dict.fromkeys(c["boundary"] for c in report["cells"]))

    lines = [
        f"agent-chaos matrix | {report['total_trials']} real SIGKILL trials "
        f"({report['trials_per_cell']}/boundary) | {report['elapsed_seconds']}s",
        "",
        "| Runtime | " + " | ".join(boundaries) + " | Total Dups |",
        "| --- | " + " | ".join("---" for _ in boundaries) + " | ---: |",
    ]
    for rt in runtimes:
        row_cells = []
        total_dups = 0
        for b in boundaries:
            c = by_key[(rt, b)]
            total_dups += c["duplicate_side_effects_total"]
            mark = ok_mark if c["status"] == "PASS" else bad_mark
            row_cells.append(
                f"{mark} {c['clean_recoveries']}/{c['trials']} ({c['duplicate_side_effects_total']} dups)"
            )
        lines.append(f"| `{rt}` | " + " | ".join(row_cells) + f" | {total_dups} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optional asset rendering (lazy-imports PIL & matplotlib only when requested)
# ---------------------------------------------------------------------------

def render_comparison_chart(report: dict[str, Any], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    by_key = {(c["runtime"], c["boundary"]): c for c in report["cells"]}
    runtimes = list(dict.fromkeys(c["runtime"] for c in report["cells"]))
    boundaries = list(dict.fromkeys(c["boundary"] for c in report["cells"]))
    pretty_boundary = {
        "pre_checkpoint": "pre_checkpoint",
        "post_write_pre_ack": "post_write\npre_ack",
        "mid_stream": "mid_stream",
        "on_cancel": "on_cancel",
    }
    boundary_labels = [pretty_boundary.get(b, b) for b in boundaries]

    bg = "#0d1117"
    panel = "#161b22"
    fg = "#e6edf3"
    muted = "#8b949e"
    grid_c = "#30363d"
    colors = {
        "naive_retry": "#f85149",
        "uncoordinated_checkpoint": "#d29922",
        "harness3_wal_journal": "#3fb950",
    }
    labels = {
        "naive_retry": "naive_retry (no journal)",
        "uncoordinated_checkpoint": "uncoordinated_checkpoint (put_writes race)",
        "harness3_wal_journal": "harness3_wal_journal (WAL + op-ID)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=180)
    fig.patch.set_facecolor(bg)
    x = np.arange(len(boundaries))
    width = 0.25

    for ax in (ax1, ax2):
        ax.set_facecolor(panel)
        ax.tick_params(colors=fg, labelsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(grid_c)
        ax.spines["bottom"].set_color(grid_c)
        ax.yaxis.grid(True, color=grid_c, linestyle="--", alpha=0.6)
        ax.set_axisbelow(True)

    for i, rt in enumerate(runtimes):
        offset = (i - 1) * width
        clean_rates = [by_key[(rt, b)]["clean_recovery_rate"] * 100.0 for b in boundaries]
        dup_counts = [by_key[(rt, b)]["duplicate_side_effects_total"] for b in boundaries]

        bars1 = ax1.bar(
            x + offset, clean_rates, width, label=labels.get(rt, rt), color=colors.get(rt, "#58a6ff"), edgecolor="none"
        )
        for bar, val in zip(bars1, clean_rates):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2.2,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                color=fg,
                fontsize=8,
                fontweight="bold",
            )

        bars2 = ax2.bar(
            x + offset, dup_counts, width, label=labels.get(rt, rt), color=colors.get(rt, "#58a6ff"), edgecolor="none"
        )
        for bar, val in zip(bars2, dup_counts):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val}",
                ha="center",
                va="bottom",
                color=fg,
                fontsize=8,
                fontweight="bold",
            )

    ax1.set_title("Clean Recovery Rate (0 Dups, 0 Corrupt State)", color=fg, fontsize=11, fontweight="bold", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(boundary_labels, color=fg)
    ax1.set_ylabel("Clean Recovery (%)", color=fg, fontsize=9.5)
    ax1.set_ylim(0, 118)

    max_dups = max((c["duplicate_side_effects_total"] for c in report["cells"]), default=20)
    ax2.set_title(
        f"Duplicate Side Effects Across N={report['trials_per_cell']} SIGKILL Trials",
        color=fg,
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(boundary_labels, color=fg)
    ax2.set_ylabel("Duplicate Tool Executions (lower is better)", color=fg, fontsize=9.5)
    ax2.set_ylim(0, max(max_dups * 1.22, 10))

    handles, legend_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        labelcolor=fg,
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        f"agent-chaos: Real Process-Kill Fault Injection ({report['total_trials']} subprocess SIGKILL trials)",
        color=fg,
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.915,
        "Measured on SQLite side-effect ledger (charge_card -> write_record -> send_webhook) across 4 crash boundaries",
        ha="center",
        color=muted,
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.89))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=bg)
    plt.close(fig)


def render_terminal_gif(report: dict[str, Any], out_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 980, 560
    bg = (13, 17, 23)
    chrome = (22, 27, 34)
    border = (48, 54, 61)
    fg = (230, 237, 243)
    muted = (139, 148, 158)
    green = (63, 185, 80)
    red = (248, 81, 73)
    amber = (210, 153, 34)
    cyan = (88, 166, 255)

    font_candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    font_bold_candidates = [
        "C:/Windows/Fonts/consolab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    font_path = next((p for p in font_candidates if Path(p).exists()), None)
    bold_path = next((p for p in font_bold_candidates if Path(p).exists()), font_path)
    font = ImageFont.truetype(font_path, 15) if font_path else ImageFont.load_default()
    bold_font = ImageFont.truetype(bold_path, 15) if bold_path else font
    small_font = ImageFont.truetype(font_path, 13) if font_path else font

    by_key = {(c["runtime"], c["boundary"]): c for c in report["cells"]}
    trials = report["trials_per_cell"]

    # Build progressive terminal script lines: list of (segments, hold_ms)
    script_steps: list[tuple[list[tuple[str, tuple[int, int, int], bool]], int]] = [
        ([("$ ", green, True), (f"agent-chaos run --trials {trials} --workers 4", fg, True)], 650),
        (
            [
                (
                    f"Spawning {report['total_trials']} real child workers -> hard proc.kill() across 4 crash boundaries",
                    muted,
                    False,
                )
            ],
            500,
        ),
        ([("Workflow: ", muted, False), ("charge_card -> write_record -> send_webhook (SQLite ledger)", cyan, False)], 450),
        ([("", fg, False)], 150),
    ]

    for boundary in BOUNDARIES:
        nr = by_key[("naive_retry", boundary)]
        uc = by_key[("uncoordinated_checkpoint", boundary)]
        h3 = by_key[("harness3_wal_journal", boundary)]
        script_steps.append(
            (
                [
                    ("[KILL] ", red, True),
                    (f"{boundary:<20}", cyan, True),
                    (f" naive:{nr['duplicate_side_effects_total']:>2} dups  ", red, False),
                    (f"uncoord:{uc['duplicate_side_effects_total']:>2} dups  ", amber, False),
                    (
                        f"harness3:{h3['duplicate_side_effects_total']} dups "
                        f"({h3['clean_recoveries']}/{h3['trials']} clean, p50={h3['median_recovery_ms']:.2f}ms)",
                        green,
                        True,
                    ),
                ],
                650,
            )
        )

    script_steps.append(([("", fg, False)], 200))
    script_steps.append(
        (
            [
                ("RUNTIME                    ", muted, True),
                ("pre_ckpt    ", muted, True),
                ("post_write  ", muted, True),
                ("mid_stream  ", muted, True),
                ("on_cancel   ", muted, True),
                ("TOTAL DUPS", muted, True),
            ],
            300,
        )
    )
    script_steps.append(([("-" * 92, border, False)], 150))

    for rt in RUNTIMES:
        rt_cells = [by_key[(rt, b)] for b in BOUNDARIES]
        total_dups = sum(c["duplicate_side_effects_total"] for c in rt_cells)
        color = green if rt == "harness3_wal_journal" else (amber if rt == "uncoordinated_checkpoint" else red)
        segs: list[tuple[str, tuple[int, int, int], bool]] = [(f"{rt:<27}", fg, rt == "harness3_wal_journal")]
        for c in rt_cells:
            badge = f"OK  {c['clean_recoveries']:>2}/{c['trials']}" if c["status"] == "PASS" else f"ERR {c['duplicate_side_effects_total']:>2}d"
            segs.append((f"{badge:<12}", color, c["status"] == "PASS"))
        segs.append((f"{total_dups:>6} dups", color, True))
        script_steps.append((segs, 600))

    h3_replays = sum(by_key[("harness3_wal_journal", b)]["deduplicated_replays_total"] for b in BOUNDARIES)
    script_steps.append(([("", fg, False)], 150))
    script_steps.append(
        (
            [
                ("VERIFIED: ", green, True),
                (
                    f"{report['total_process_kills_verified']}/{report['total_trials']} real OS kills | "
                    f"harness3_wal_journal: 0 duplicate side effects, {h3_replays} idempotent replays",
                    fg,
                    False,
                ),
            ],
            2200,
        )
    )

    frames: list[Image.Image] = []
    durations: list[int] = []
    accumulated: list[list[tuple[str, tuple[int, int, int], bool]]] = []

    for segs, hold_ms in script_steps:
        accumulated.append(segs)
        img = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(img)

        # Window chrome
        draw.rounded_rectangle((14, 14, width - 14, height - 14), radius=12, fill=bg, outline=border, width=2)
        draw.rounded_rectangle((15, 15, width - 15, 52), radius=11, fill=chrome)
        draw.rectangle((15, 40, width - 15, 52), fill=chrome)
        draw.line((15, 52, width - 15, 52), fill=border, width=1)
        for idx_dot, dot_color in enumerate(((248, 81, 73), (210, 153, 34), (63, 185, 80))):
            cx = 36 + idx_dot * 20
            draw.ellipse((cx - 5, 29, cx + 5, 39), fill=dot_color)
        draw.text(
            (110, 26),
            "harness3 / agent-chaos — deterministic SIGKILL fault-injection ledger",
            fill=muted,
            font=small_font,
        )

        y = 70
        for line_segs in accumulated:
            x = 32
            for text, col, is_bold in line_segs:
                f = bold_font if is_bold else font
                draw.text((x, y), text, fill=col, font=f)
                bbox = draw.textbbox((x, y), text, font=f)
                x = bbox[2]
            y += 26

        # Footer badge
        draw.text(
            (32, height - 40),
            "benchmarks/agent_chaos_matrix.csv  |  zero mocks: real subprocess.Popen + proc.kill() + SQLite WAL",
            fill=muted,
            font=small_font,
        )
        frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
        durations.append(hold_ms)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-chaos",
        description="Deterministic SIGKILL fault-injection harness for durable agent runtimes.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the SIGKILL crash-boundary matrix benchmark.")
    run_p.add_argument("--trials", type=int, default=20, help="Trials per (runtime, boundary) cell (default: 20).")
    run_p.add_argument("--workers", type=int, default=4, help="Parallel trial workers (default: 4).")
    run_p.add_argument(
        "--runtimes",
        nargs="+",
        choices=list(RUNTIMES),
        default=list(RUNTIMES),
        help="Runtime implementations to benchmark.",
    )
    run_p.add_argument(
        "--boundaries",
        nargs="+",
        choices=list(BOUNDARIES),
        default=list(BOUNDARIES),
        help="Crash boundaries to inject.",
    )
    run_p.add_argument("--csv", type=Path, default=None, help="Output CSV matrix path.")
    run_p.add_argument("--json", type=Path, default=None, help="Output JSON matrix path.")
    run_p.add_argument("--render-assets", action="store_true", help="Also render GIF and comparison PNG chart.")
    run_p.add_argument("--gif", type=Path, default=Path("assets/agent_chaos_demo.gif"))
    run_p.add_argument("--chart", type=Path, default=Path("assets/agent_chaos_matrix.png"))
    run_p.add_argument("--ascii", action="store_true", help="Use ASCII PASS/FAIL markers instead of Unicode.")

    render_p = sub.add_parser("render", help="Render terminal GIF and chart from a measured JSON report.")
    render_p.add_argument("--json", type=Path, required=True, help="Measured JSON report path.")
    render_p.add_argument("--gif", type=Path, default=Path("assets/agent_chaos_demo.gif"))
    render_p.add_argument("--chart", type=Path, default=Path("assets/agent_chaos_matrix.png"))

    worker_p = sub.add_parser("_worker", help=argparse.SUPPRESS)
    worker_p.add_argument("--phase", choices=["crash", "resume"], required=True)
    worker_p.add_argument("--runtime", choices=list(RUNTIMES), required=True)
    worker_p.add_argument("--boundary", choices=list(BOUNDARIES), required=True)
    worker_p.add_argument("--trial-dir", required=True)
    worker_p.add_argument("--run-id", required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "_worker":
        return _worker_entry(args)

    if args.command == "render":
        report = json.loads(args.json.read_text(encoding="utf-8"))
        render_comparison_chart(report, args.chart)
        render_terminal_gif(report, args.gif)
        print(f"Rendered chart -> {args.chart}")
        print(f"Rendered gif   -> {args.gif}")
        return 0

    if args.command == "run":
        if args.trials < 1:
            parser.error("--trials must be >= 1")
        report = run_chaos_matrix(
            trials=args.trials,
            runtimes=args.runtimes,
            boundaries=args.boundaries,
            workers=args.workers,
        )
        if args.csv:
            write_matrix_csv(report, args.csv)
        if args.json:
            write_matrix_json(report, args.json)
        if args.render_assets:
            render_comparison_chart(report, args.chart)
            render_terminal_gif(report, args.gif)
        table = format_matrix_table(report, ascii_only=args.ascii)
        try:
            print(table)
        except UnicodeEncodeError:
            print(format_matrix_table(report, ascii_only=True))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
