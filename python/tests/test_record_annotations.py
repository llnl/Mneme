import json
import struct
from pathlib import Path

from mneme.cli import main as mneme_main


# Enum values from include/mneme/MnemeAnnotation.hpp
BUILTIN_F64 = 10
THRESHOLD_ABSOLUTE = 0
THRESHOLD_RELATIVE = 1
NORM_L2 = 2
NORM_LINF = 3


# The container prefix SnapshotHeader writes. Older recordings have none.
CONTAINER_MAGIC = b"MNEMESNP"
CONTAINER_SIZE = 16


def _payload_offset(data: bytes) -> int:
    if len(data) >= CONTAINER_SIZE and data[:8] == CONTAINER_MAGIC:
        return CONTAINER_SIZE
    return 0


def _parse_prologue_blob_metadata(prologue_path: Path):
    data = prologue_path.read_bytes()
    off = _payload_offset(data)
    version = struct.unpack_from("<I", data, 12)[0] if off else 0

    def read_u64():
        nonlocal off
        v = struct.unpack_from("<Q", data, off)[0]
        off += 8
        return v

    def read_u8():
        nonlocal off
        v = struct.unpack_from("B", data, off)[0]
        off += 1
        return v

    def read_f64():
        nonlocal off
        v = struct.unpack_from("<d", data, off)[0]
        off += 8
        return v

    def skip(n):
        nonlocal off
        off += n

    # globals
    for _ in range(read_u64()):
        name_len = read_u64()
        skip(name_len)
        var_size = read_u64()
        skip(8)  # dev addr
        skip(var_size)

    assert version == 2
    out = {}
    # blobs
    for _ in range(read_u64()):
        read_u64()  # actual size
        blob_size = read_u64()
        skip(8)  # dev addr
        skip(blob_size)

        regions = []
        for _ in range(read_u64()):
            regions.append(
                {
                    "offset": read_u64(),
                    "extent": read_u64(),
                    "builtin": read_u8(),
                    "threshold": read_f64(),
                    "threshold_kind": read_u8(),
                    "norm": read_u8(),
                }
            )
            assert read_u64() == 0  # No duplicate verification tag.

        # This fixture names and annotates whole vectors.
        for _ in range(read_u64()):
            length = read_u64()
            name = data[off : off + length].decode("utf-8")
            skip(length)
            offset = read_u64()
            dtype = read_u8()
            shape = [read_u64() for _ in range(read_u64())]
            (region,) = regions
            assert offset == region["offset"] == 0
            assert dtype == region["builtin"] == BUILTIN_F64
            assert shape == [blob_size // 8]
            assert region["extent"] == blob_size
            assert name not in out
            out[name] = region

    return out


def _approx_eq(a, b, eps=1e-12):
    return abs(a - b) <= eps


def test_record_annotations_complex_cases(build_annotation_test_program, tmp_path):
    binary = build_annotation_test_program["binary"]
    assert binary.exists(), "vecAddAnnotations binary must exist"

    out_dir = tmp_path / "record_annotations_out"
    out_dir.mkdir()

    policy = tmp_path / "filter.json"
    policy.write_text(json.dumps({"recording": {"defaults": {"max_records": 8}}}))

    rc = mneme_main(
        [
            "record",
            "--record-db-dir",
            str(out_dir),
            "--filter-config",
            str(policy),
            "--",
            str(binary),
            "1024",
        ]
    )
    assert rc == 0, "mneme record returned non-zero exit code"

    json_records = list(out_dir.glob("*.json"))
    assert len(json_records) == 1, "Expected one record JSON"

    rr = json.loads(json_records[0].read_text())
    instances = rr["instances"]
    assert len(instances) >= 2, "Expected at least two dynamic kernel instances"

    record_dir = json_records[0].resolve().parent

    expected_outputs = {4: ("out_loose", 0.01), 8: ("out_tight", 0.005)}
    seen_grids = set()

    for instance in instances.values():
        prologue = record_dir / instance["Prologue"]
        epilogue = record_dir / instance["Epilogue"]
        assert prologue.exists(), f"Missing prologue snapshot: {prologue}"
        assert epilogue.exists(), f"Missing epilogue snapshot: {epilogue}"

        all_blob_md = _parse_prologue_blob_metadata(prologue)

        grid = instance["GridDims"]["x"]
        name, threshold = expected_outputs[grid]
        assert set(all_blob_md) == {"in_vec", name}
        seen_grids.add(grid)

        in_md = all_blob_md["in_vec"]
        assert in_md["builtin"] == BUILTIN_F64
        assert _approx_eq(in_md["threshold"], 0.125)
        assert in_md["threshold_kind"] == THRESHOLD_ABSOLUTE
        assert in_md["norm"] == NORM_L2

        out_md = all_blob_md[name]
        assert out_md["builtin"] == BUILTIN_F64
        assert _approx_eq(out_md["threshold"], threshold)
        assert out_md["threshold_kind"] == THRESHOLD_RELATIVE
        assert out_md["norm"] == NORM_LINF

    assert seen_grids == set(expected_outputs)


def test_replay_outputs_read_live_device_memory(build_annotation_test_program, tmp_path):
    import numpy as np
    import pytest

    from mneme.mneme_types import ExperimentConfiguration, dim3
    from mneme.replay_executor import BaseExecutor
    from mneme.replay_stages import (
        BuildVariant, ReplayExperiment, StageChain, VerificationStage,
    )

    out_dir = tmp_path / "record_out"
    binary = build_annotation_test_program["binary"]
    assert mneme_main(["record", "--record-db-dir", str(out_dir), "--", str(binary), "1024"]) == 0
    (database,) = out_dir.glob("*.json")
    record_id = next(iter(json.loads(database.read_text())["instances"]))
    chain = StageChain((VerificationStage(),))
    with BaseExecutor(str(database), record_id, stage_chain=chain) as executor:
        # Replay one block. The recording wrote 512 elements without a grid-stride loop.
        config = ExperimentConfiguration(grid=dim3(1), block=executor.kernel_descr.block_dim)
        experiment = ReplayExperiment(executor, config, executor.link_ir())
        recording = experiment.recording
        name = "out_loose" if recording.grid_dim.x == 4 else "out_tight"
        expected = recording.epilogue[name]
        initial = recording.prologue[name]
        artifact = experiment.build(BuildVariant(purge_autoinit=False))
        with experiment.load(artifact) as kernel:
            result = kernel.launch(1)
            actual = result.memory[name]
            inputs = kernel.inputs
            np.testing.assert_array_equal(inputs[name], initial)
            with pytest.raises(ValueError):
                inputs[name] = initial[:-1]
            with pytest.raises(TypeError):
                inputs[name] = initial.astype(np.float32)
            replacement = np.full((initial.size, 2), 37, dtype=initial.dtype)[:, 0]
            inputs[name] = replacement
            np.testing.assert_array_equal(inputs[name], replacement)
            np.testing.assert_array_equal(result.memory[name], actual)
            for _ in range(2):
                output = kernel.launch(1).memory[name]
                np.testing.assert_array_equal(output[config.block.x:], replacement[config.block.x:])
            np.testing.assert_array_equal(recording.prologue[name], initial)
            np.testing.assert_array_equal(recording.epilogue[name], expected)

    with pytest.raises(RuntimeError, match="closed"):
        inputs[name] = initial

    count = config.block.x
    assert np.any(expected[count:] != initial[count:])
    np.testing.assert_array_equal(actual[:count], expected[:count])
    np.testing.assert_array_equal(actual[count:], initial[count:])
    assert not actual.flags.writeable
