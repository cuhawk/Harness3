"""Tests for the agent-chaos deterministic SIGKILL fault-injection harness."""
from __future__ import annotations

import csv
import json

import pytest

from harness_agent.agent_chaos import (
    BOUNDARIES,
    RUNTIMES,
    SideEffectLedger,
    format_matrix_table,
    main,
    run_chaos_matrix,
    run_single_trial,
    write_matrix_csv,
    write_matrix_json,
)


def test_ledger_records_duplicates_when_operation_key_missing(tmp_path):
    ledger = SideEffectLedger(tmp_path / "ledger.db")
    ledger.execute_effect("run-1", "s0", "charge_card", {"amount": 4900}, operation_key=None)
    ledger.execute_effect("run-1", "s0", "charge_card", {"amount": 4900}, operation_key=None)
    ledger.execute_effect("run-1", "s1", "write_record", {"state": "queued"}, operation_key=None)
    ledger.execute_effect("run-1", "s2", "send_webhook", {"event": "done"}, operation_key=None)

    audit = ledger.inspect_run("run-1")
    assert audit["applied_by_tool"] == {"charge_card": 2, "write_record": 1, "send_webhook": 1}
    assert audit["duplicate_side_effects"] == 1
    assert audit["deduplicated_replays"] == 0
    assert audit["all_tools_applied"] is True


def test_ledger_deduplicates_when_operation_key_matches(tmp_path):
    ledger = SideEffectLedger(tmp_path / "ledger.db")
    r1 = ledger.execute_effect("run-2", "s0", "charge_card", {"amount": 4900}, operation_key="op-fixed-0")
    r2 = ledger.execute_effect("run-2", "s0", "charge_card", {"amount": 4900}, operation_key="op-fixed-0")
    ledger.execute_effect("run-2", "s1", "write_record", {"state": "queued"}, operation_key="op-fixed-1")
    ledger.execute_effect("run-2", "s2", "send_webhook", {"event": "done"}, operation_key="op-fixed-2")

    assert r1 == r2
    audit = ledger.inspect_run("run-2")
    assert audit["duplicate_side_effects"] == 0
    assert audit["deduplicated_replays"] == 1
    assert audit["total_applied"] == 3
    assert audit["all_tools_applied"] is True


def test_ledger_flags_unfinalized_external_stream_attempts(tmp_path):
    ledger = SideEffectLedger(tmp_path / "ledger.db")
    ledger.append_external_stream_chunk("run-3", "att-crashed", 0, "delta:0", finalized=False)
    ledger.append_external_stream_chunk("run-3", "att-ok", 0, "delta:0", finalized=False)
    ledger.append_external_stream_chunk("run-3", "att-ok", 1, "delta:done", finalized=True)

    audit = ledger.inspect_run("run-3")
    assert audit["unfinalized_external_streams"] == 1


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_naive_retry_produces_duplicates_after_real_process_kill(tmp_path, boundary):
    outcome = run_single_trial("naive_retry", boundary, 0, tmp_path)
    assert outcome.process_killed is True
    assert outcome.kill_exit_code != 0
    assert outcome.all_tools_applied is True
    assert outcome.duplicate_side_effects >= 1
    assert outcome.clean_recovery is False


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_uncoordinated_checkpoint_fails_boundary_after_real_process_kill(tmp_path, boundary):
    outcome = run_single_trial("uncoordinated_checkpoint", boundary, 0, tmp_path)
    assert outcome.process_killed is True
    assert outcome.kill_exit_code != 0
    assert outcome.all_tools_applied is True
    assert outcome.duplicate_side_effects >= 1
    assert outcome.clean_recovery is False
    if boundary in {"post_write_pre_ack", "mid_stream"}:
        assert outcome.orphaned_or_corrupt is True


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_harness3_wal_journal_recovers_cleanly_with_zero_duplicates(tmp_path, boundary):
    outcome = run_single_trial("harness3_wal_journal", boundary, 0, tmp_path)
    assert outcome.process_killed is True
    assert outcome.kill_exit_code != 0
    assert outcome.status == "completed"
    assert outcome.all_tools_applied is True
    assert outcome.duplicate_side_effects == 0
    assert outcome.deduplicated_replays == 1
    assert outcome.orphaned_or_corrupt is False
    assert outcome.clean_recovery is True
    assert outcome.recovery_ms > 0


def test_run_chaos_matrix_writes_csv_json_and_table(tmp_path):
    report = run_chaos_matrix(trials=2, workers=4, work_dir=tmp_path / "work")
    assert report["total_trials"] == 2 * len(RUNTIMES) * len(BOUNDARIES)
    assert report["total_process_kills_verified"] == report["total_trials"]

    by_key = {(c["runtime"], c["boundary"]): c for c in report["cells"]}
    for boundary in BOUNDARIES:
        assert by_key[("harness3_wal_journal", boundary)]["status"] == "PASS"
        assert by_key[("harness3_wal_journal", boundary)]["duplicate_side_effects_total"] == 0
        assert by_key[("harness3_wal_journal", boundary)]["clean_recoveries"] == 2
        assert by_key[("naive_retry", boundary)]["status"] == "FAIL"
        assert by_key[("naive_retry", boundary)]["duplicate_side_effects_total"] >= 2
        assert by_key[("uncoordinated_checkpoint", boundary)]["status"] == "FAIL"
        assert by_key[("uncoordinated_checkpoint", boundary)]["duplicate_side_effects_total"] >= 2

    csv_path = tmp_path / "matrix.csv"
    json_path = tmp_path / "matrix.json"
    write_matrix_csv(report, csv_path)
    write_matrix_json(report, json_path)

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json["cells"]) == 12
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 12

    table = format_matrix_table(report, ascii_only=True)
    assert "harness3_wal_journal" in table
    assert "PASS 2/2 (0 dups)" in table


def test_cli_run_subcommand_outputs_matrix_and_artifacts(tmp_path, capsys):
    csv_path = tmp_path / "cli_matrix.csv"
    json_path = tmp_path / "cli_matrix.json"
    rc = main(
        [
            "run",
            "--trials",
            "1",
            "--workers",
            "2",
            "--runtimes",
            "naive_retry",
            "harness3_wal_journal",
            "--boundaries",
            "pre_checkpoint",
            "mid_stream",
            "--csv",
            str(csv_path),
            "--json",
            str(json_path),
            "--ascii",
        ]
    )
    assert rc == 0
    assert csv_path.is_file()
    assert json_path.is_file()
    out = capsys.readouterr().out
    assert "harness3_wal_journal" in out
    assert "PASS 1/1 (0 dups)" in out


def test_cli_rejects_invalid_trial_count():
    with pytest.raises(SystemExit) as exc:
        main(["run", "--trials", "0"])
    assert exc.value.code != 0
