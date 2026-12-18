"""Installed CLI recording and replay with dynamic-hash record IDs."""

import json
import os
import struct
import subprocess
import sys

from mneme.cli import main as mneme_main
from mneme.recorded_execution import RecordedExecution


def test_default_controls(build_test_program, tmp_path, monkeypatch):
    monkeypatch.setenv("MNEME_SKIP_RECORDINGS", "1")
    monkeypatch.setenv("MNEME_MAX_RECORDINGS", "0")
    monkeypatch.setenv("MNEME_RR_KERNELS", "^_Z11vecAdd_test")
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "record-db"

    assert mneme_main(
        [
            "record",
            "-sr", "2",
            "-mr", "1",
            "--", str(build_test_program["binary"]), "1024",
        ]
    ) == 0

    databases = list(directory.glob("run-*/proc-*/*.json"))
    assert len(databases) == 1
    instances = json.loads(databases[0].read_text())["instances"]
    assert len(instances) == 1
    snapshot = databases[0].parent / next(iter(instances.values()))["Prologue"]

    # last arg is i % 2; skipping two launches captures iteration 2
    assert struct.unpack("<Qi", snapshot.read_bytes()[-12:]) == (4, 0)
    assert not list(directory.glob(".mneme-filter-*"))


def test_config_record_and_replay(build_test_program, tmp_path):
    policy = tmp_path / "filter.yaml"
    policy.write_text(
        """recording:
  defaults:
    skip: 1
    every: 3
    max_records: 3
"""
    )
    directory = tmp_path / "records"

    assert mneme_main(
        [
            "record",
            "--filter-config", str(policy),
            "-rdb", str(directory),
            "--", str(build_test_program["binary"]), "1024",
        ]
    ) == 0

    databases = list(directory.glob("run-*/proc-*/*.json"))
    assert len(databases) == 1
    assert not list(directory.glob(".mneme-filter-*"))
    records = RecordedExecution.from_json(str(databases[0]))
    instances = json.loads(databases[0].read_text())["instances"]
    assert len(instances) == 1
    record_id, instance = next(iter(instances.items()))

    assert instance["Occurrences"] == 10
    snapshot = databases[0].parent / instance["Prologue"]

    # candidates are iterations 1, 4, and 7
    assert struct.unpack("<Qi", snapshot.read_bytes()[-12:]) == (4, 1)

    assert records[record_id].record_id == record_id
    assert records[record_id].dynamic_hash == instance["DynamicHash"] == record_id
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MNEME_") and key != "LD_PRELOAD"
    }
    result = subprocess.run(
        [
            sys.executable, "-m", "mneme.cli", "replay",
            "-rdb", str(databases[0]),
            "-rid", record_id,
            "default<O0>",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)

    report, _ = json.JSONDecoder().raw_decode(
        result.stdout[result.stdout.index('{\n  "Replay-config"'):]
    )
    assert report["Result"]["verified"]
    assert not report["Result"]["noop_verifies"]
    assert report["Result"]["stages"]["verification"]["result"]["verified"]
    assert not report["Result"]["stages"]["verification"]["result"]["noop_verifies"]


def test_run_and_process_ids(build_test_program, tmp_path):
    directory = tmp_path / "records"
    binary = str(build_test_program["binary"])

    assert mneme_main(
        [
            "record", "--record-ranks", "all", "-rdb", str(directory), "--",
            "sh", "-ec",
            'FLUX_TASK_RANK=0 "$1" 1024; FLUX_TASK_RANK=1 "$1" 1024',
            "sh", binary,
        ]
    ) == 0
    databases = sorted(directory.glob("run-*/proc-*/*.json"))
    assert len(databases) == 2
    records = [RecordedExecution.from_json(path) for path in databases]
    assert len({record.run_id for record in records}) == 1
    assert len({record.process_id for record in records}) == 2
    assert {record.rank for record in records} == {0, 1}
    assert len({path.name for path in databases}) == 1
    for database, record in zip(databases, records):
        assert database.parent == (
            directory / f"run-{record.run_id}" / f"proc-{record.process_id}"
        )
        assert min(instance.occurrence_id for _, instance in record.items()) == 1

    assert mneme_main(
        ["record", "--record-ranks", "all", "-rdb", str(directory), "--", binary, "1024"]
    ) == 0
    (new_database,) = set(directory.glob("run-*/proc-*/*.json")) - set(databases)
    assert RecordedExecution.from_json(new_database).run_id != records[0].run_id

    copied = tmp_path / "copied"
    moved = tmp_path / "moved"
    copied.mkdir()
    moved.mkdir()
    assert mneme_main(["copy", *(str(path) for path in databases), str(copied)]) == 0
    assert mneme_main(["move", *(str(path) for path in databases), str(moved)]) == 0
    for database, record in zip(databases, records):
        assert not database.exists()
        for destination in (copied, moved):
            path = destination / database.relative_to(directory)
            relocated = RecordedExecution.from_json(path)
            assert (relocated.run_id, relocated.process_id, relocated.rank) == (
                record.run_id, record.process_id, record.rank
            )
            assert [instance.occurrence_id for _, instance in relocated.items()] == [
                instance.occurrence_id for _, instance in record.items()
            ]
    
