import json
import os
import re
import subprocess
import sys

import pytest

from mneme.recorded_execution import RecordedExecution
from mneme.mneme_types import ExperimentConfiguration
from mneme.async_executor import AsyncReplayExecutor
from mneme.replay_stages import default_stage_chain
from mneme.cli import main as mneme_main
from mneme.llvm.module import parse_bitcode


def test_tune(recorded_execution, has_amd_gpu, has_nvidia_gpu):
    recorded_kernel = RecordedExecution.from_json(str(recorded_execution))
    dynamic_hash = list(recorded_kernel.kernel_instances.keys())[0]
    kernel = recorded_kernel[dynamic_hash]
    baseline_config = {
        "block": {
            "x": kernel.block_dim.x,
            "y": kernel.block_dim.y,
            "z": kernel.block_dim.z,
        },
        "grid": {
            "x": kernel.grid_dim.x,
            "y": kernel.grid_dim.y,
            "z": kernel.grid_dim.z,
        },
        "shared_mem": kernel.shared_mem,
        "specialize": True,
        "set_launch_bounds": True,
        "specialize_dims": True,
        "passes": "default<O3>",
    }

    executor = AsyncReplayExecutor(
        record_db=recorded_execution,
        record_id=dynamic_hash,
        stage_chain=default_stage_chain(iterations=5),
        results_db_dir="./",
        num_workers=1,
    )

    baseline_result = executor.evaluate(
        ExperimentConfiguration.from_dict(baseline_config)
    )
    executor.shutdown()
    verification = baseline_result.stages["verification"].result
    assert verification.verified, "Replay run was not verified"
    assert not verification.noop_verifies
    timing = baseline_result.stages["timing"].result
    assert len(timing.exec_time) == 5


@pytest.mark.parametrize(
    "recorded_execution, noop_verifies",
    [(1024, False), (1, True)],
    indirect=["recorded_execution"],
)
def test_replay(recorded_execution, noop_verifies, has_amd_gpu, has_nvidia_gpu, capsys):
    result = mneme_main(
        [
            "replay",
            "-rdb",
            str(recorded_execution),
            "default<O0>",
        ]
    )

    assert result == 0
    captured = capsys.readouterr()
    out = captured.out
    report, _ = json.JSONDecoder().raw_decode(out[out.index('{\n  "Replay-config"'):])
    assert report["Result"]["stages"]["verification"]["result"]["verified"]
    assert report["Result"]["stages"]["verification"]["result"]["noop_verifies"] is noop_verifies
    assert ("a kernel that does nothing would pass verification" in captured.err) is noop_verifies


def test_replay_mismatch_exit_code(build_annotation_test_program, tmp_path, capsys):
    out_dir = tmp_path / "record_out"
    binary = build_annotation_test_program["binary"]
    rc = mneme_main(["record", "--record-db-dir", str(out_dir), "--", str(binary), "1024"])
    assert rc == 0, "vecAddAnnotations failed under mneme record"

    (record_db,) = out_dir.glob("*.json")
    record_id = next(iter(json.loads(record_db.read_text())["instances"]))

    # The kernel has no grid-stride loop, so one block leaves most of out unwritten.
    capsys.readouterr()
    rc = mneme_main(
        ["replay", "-rdb", str(record_db), "-rid", record_id, "--grid-dim-x", "1", "default<O0>"]
    )

    assert rc == 3
    captured = capsys.readouterr()
    out = captured.out
    report, _ = json.JSONDecoder().raw_decode(out[out.index('{\n  "Replay-config"'):])
    assert report["Result"]["stages"]["verification"]["result"]["verified"] is False
    assert "did not match the recording" in captured.err


def test_replay_small_allocations(build_small_allocs_program, tmp_path, capsys):
    binary = build_small_allocs_program["binary"]
    out_dir = tmp_path / "record_out"
    rc = mneme_main(["record", "--record-db-dir", str(out_dir), "--", str(binary)])
    assert rc == 0, "smallAllocs failed under mneme record"

    records = list(out_dir.glob("*.json"))
    assert len(records) == 1, "Expected one record JSON"

    capsys.readouterr()
    assert mneme_main(["replay", "-rdb", str(records[0]), "default<O0>"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["Result"]["stages"]["verification"]["result"]["verified"], "Replay of small allocations not verified"


MiB = 1 << 20
CHUNK_LOG = re.compile(r"New (\d+)-byte allocation chunk (0x[0-9a-f]+)")
MALLOC_LOG = re.compile(r"Intercepted Device Malloc PTR:(0x[0-9a-f]+) SIZE:(\d+)")


@pytest.mark.parametrize("chunk_size", [None, 8 * MiB])
def test_replay_chunked_allocations(
    build_chunked_allocs_program,
    tmp_path,
    capsys,
    monkeypatch,
    has_nvidia_gpu,
    chunk_size,
):
    binary = build_chunked_allocs_program["binary"]
    out_dir = tmp_path / "record_out"
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    # Scoped to the record run so replay's in-process config stays default.
    with monkeypatch.context() as env:
        env.setenv("MNEME_LOG_LEVEL", "debug")
        env.setenv("MNEME_LOG_DIR", str(log_dir))
        flags = ["--chunk-size", f"{chunk_size // MiB}M"] if chunk_size else []
        rc = mneme_main(
            ["record", "--record-db-dir", str(out_dir), *flags, "--", str(binary)]
        )
    assert rc == 0, "chunkedAllocs failed under mneme record"

    (log,) = [p.read_text() for p in log_dir.glob("*.log")]
    # CUDA chunks cover whole 32 MiB driver blocks.
    block = 32 * MiB if has_nvidia_gpu else 1
    chunk = -(-(chunk_size or 4096 * MiB) // block) * block
    chunks = {}
    for line in log.splitlines():
        if m := CHUNK_LOG.search(line):
            chunks[int(m[2], 16)] = int(m[1])
        elif m := MALLOC_LOG.search(line):
            ptr, size = int(m[1], 16), int(m[2])
            expected = [chunk] if size <= chunk else []
            owner = [s for c, s in chunks.items() if c <= ptr < c + s]
            assert owner == expected, f"{size}-byte allocation at {ptr:#x}"
    if chunk_size:
        assert log.count("raise MNEME_CHUNK_SIZE") == 1
        assert len(CHUNK_LOG.findall(log)) < 50, "Chunks were remapped"
    else:
        assert len(CHUNK_LOG.findall(log)) == 1, "Chunks were remapped"

    records = list(out_dir.glob("*.json"))
    assert len(records) == 1, "Expected one record JSON"

    capsys.readouterr()
    assert mneme_main(["replay", "-rdb", str(records[0]), "default<O0>"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["Result"]["stages"]["verification"]["result"]["verified"], "Replay of chunked allocations not verified"


@pytest.fixture
def device_globals_recording(build_device_globals_program, tmp_path):
    directory = tmp_path / "records"
    assert mneme_main(
        [
            "record",
            "-rdb", str(directory),
            "--", str(build_device_globals_program["binary"]), "1024",
        ]
    ) == 0

    (database,) = directory.glob("*.json")
    return str(database)


def test_replay_globals_reloaded_per_module(device_globals_recording):
    from mneme.replay_executor import BaseExecutor
    from mneme.replay_stages import ReplayExperiment, StageChain, VerificationStage

    verify = VerificationStage()
    with BaseExecutor(device_globals_recording, stage_chain=StageChain((verify,))) as executor:
        kernel = executor.kernel_descr
        config = ExperimentConfiguration(grid=kernel.grid_dim, block=kernel.block_dim)
        original = executor.link_ir()
        # Renaming offset leaves the first kernel reading its zero initializer.
        # The next module must restore the recorded 0.5 using the same prologue.
        renamed = original.clone()
        renamed.get_global_variable("offset").name = "unrecorded_offset"
        assert not verify.execute(ReplayExperiment(executor, config, renamed)).verified
        assert verify.execute(ReplayExperiment(executor, config, original)).verified


@pytest.mark.parametrize("passes", ["default<O0>", "default<O3>"])
def test_replay_device_globals(device_globals_recording, passes):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MNEME_") and key != "LD_PRELOAD"
    }
    result = subprocess.run(
        [sys.executable, "-m", "mneme.cli", "replay", "-rdb", device_globals_recording, passes],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)

    report, _ = json.JSONDecoder().raw_decode(
        result.stdout[result.stdout.index('{\n  "Replay-config"'):]
    )
    assert report["Result"]["stages"]["verification"]["result"]["verified"]
    assert not report["Result"]["stages"]["verification"]["result"]["noop_verifies"]



def _recorded_ir(rdb, tmp_path):
    """Return the kernel name and the recorded IR as .bc and .ll files."""
    records = RecordedExecution.from_json(rdb)
    (bc,) = records.llvm_files
    ll = tmp_path / "candidate.ll"
    ll.write_text(str(parse_bitcode(open(bc, "rb").read())))
    return records.kernel_name, bc, ll


@pytest.mark.parametrize("suffix", [".bc", ".ll"])
def test_replay_ir(recorded_execution, suffix, tmp_path, has_amd_gpu, has_nvidia_gpu, capsys):
    rdb = str(recorded_execution)
    _, bc, ll = _recorded_ir(rdb, tmp_path)
    ir = str(bc if suffix == ".bc" else ll)
    capsys.readouterr()

    assert mneme_main(["replay", "-rdb", rdb, "--ir", ir, "default<O3>"]) == 0
    out = capsys.readouterr().out
    report, _ = json.JSONDecoder().raw_decode(out[out.index('{\n  "Replay-config"'):])
    assert report["Result"]["stages"]["verification"]["result"]["verified"]


def test_replay_ir_rejects_mismatch(recorded_execution, tmp_path, has_amd_gpu, has_nvidia_gpu, capsys):
    rdb = str(recorded_execution)
    kernel, _, ll = _recorded_ir(rdb, tmp_path)
    header = "\n".join(
        line for line in ll.read_text().splitlines()
        if line.startswith(("target triple", "target datalayout"))
    )
    missing = tmp_path / "missing.ll"
    missing.write_text(header + "\n")
    wrong = tmp_path / "wrong.ll"
    wrong.write_text(header + f'\ndefine void @"{kernel}"() {{\n  ret void\n}}\n')
    capsys.readouterr()

    assert mneme_main(["replay", "-rdb", rdb, "--ir", str(missing), "default<O0>"]) == 1
    assert f"does not define kernel {kernel}" in capsys.readouterr().err
    assert mneme_main(["replay", "-rdb", rdb, "--ir", str(wrong), "default<O0>"]) == 1
    assert "recorded kernel takes" in capsys.readouterr().err
    assert mneme_main(["replay", "-rdb", rdb, "--ir", str(tmp_path / "x.o"), "default<O0>"]) == 1
    assert "expected a .bc or .ll file" in capsys.readouterr().err
