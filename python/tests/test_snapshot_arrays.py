"""Exercise the native host reader with small recordings made without a GPU."""

import json
import os
import pickle
from struct import pack
from unittest.mock import patch

import numpy as np
import pytest

from mneme.llvm import ffi
from mneme.recorded_execution import MemStateRef, RecordedExecution, SnapshotType


def _view(name, offset, dtype, shape):
    return (
        pack("<Q", len(name)) + name
        + pack("<QBQ", offset, dtype, len(shape))
        + pack(f"<{len(shape)}Q", *shape)
    )


def _snapshot(path, *, diff=False, legacy=False):
    # One allocation with a pair of int32s followed by a 2x2 float64 matrix.
    kind, version = (2, 3) if diff else (1, 1 if legacy else 2)
    data = pack("<8sIIQQ", b"MNEMESNP", kind, version, 0, 1)
    data += pack("<QQQ", 40, 40, 0x1000)
    if not diff:
        data += pack("<ii4d", -1, 2, 1, 2, 3, 4)
    tag = b"old" if legacy else b""
    data += pack("<QQQBdBBQ", 1, 0, 40, 0, 0, 0, 0, len(tag)) + tag
    if not legacy:
        data += pack("<Q", 2)
        data += _view(b"new" if diff else b"ids", 0, 5, (2,))
        data += _view(b"T", 8, 10, (2, 2))
    if diff:
        data += pack("<QQQd", 1, 16, 8, 42)
    path.write_bytes(data if diff else data + pack("<Q", 0))  # no arguments
    return str(path)


@pytest.fixture
def snapshot(tmp_path):
    return MemStateRef(_snapshot(tmp_path / "pro"), "kernel", SnapshotType.PROLOGUE)


def test_array_lookup(snapshot):
    assert "ids" in snapshot and "missing" not in snapshot
    assert set(snapshot.arrays.keys()) == {"ids", "T"}
    assert len(snapshot.arrays) == 2
    info = snapshot.arrays.metadata("T")
    assert (info.name, info.shape, info.dtype) == ("T", (2, 2), np.float64)
    assert (info.offset, info.address, info.nbytes) == (8, 0x1008, 32)
    ids = snapshot["ids"]
    assert ids.dtype == np.int32
    np.testing.assert_array_equal(ids, [-1, 2])
    assert ids.flags.owndata and not ids.flags.writeable
    with pytest.raises(KeyError):
        snapshot["missing"]
    with pytest.raises(KeyError):
        snapshot.arrays.metadata("missing")
    assert not snapshot._load


def test_host_snapshot_lifetime(snapshot):
    arrays = snapshot.arrays
    with patch("mneme.llvm.ffi.lib", wraps=ffi.lib) as lib:
        load = lib.MnemePy_openHostSnapshot
        close = lib.MnemePy_closeHostSnapshot
        load.assert_not_called()
        assert "T" in snapshot
        arrays.metadata("ids")
        load.assert_called_once()
        close.assert_called_once()
        first = snapshot["T"]
        assert load.call_count == close.call_count == 2
        with pytest.raises(KeyError):
            with arrays:
                values = dict(arrays.items())
                assert load.call_count == 3 and close.call_count == 2
                arrays["missing"]
        assert load.call_count == close.call_count == 3

    assert not np.shares_memory(first, values["T"])
    np.testing.assert_array_equal(values["T"], [[1, 2], [3, 4]])


def test_diff(snapshot, tmp_path):
    path = _snapshot(tmp_path / "epi", diff=True)
    epi = MemStateRef(path, "kernel", SnapshotType.EPILOGUE, snapshot.fn)
    with epi.arrays as arrays:
        assert set(arrays) == {"new", "T"}
        np.testing.assert_array_equal(arrays["new"], [-1, 2])
        np.testing.assert_array_equal(arrays["T"], [[1, 42], [3, 4]])
    np.testing.assert_array_equal(snapshot["T"], [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="base prologue"):
        MemStateRef(path, "kernel", SnapshotType.EPILOGUE)["T"]


def test_legacy_tags_are_not_names(tmp_path):
    path = _snapshot(tmp_path / "old", legacy=True)
    snapshot = MemStateRef(path, "kernel", SnapshotType.PROLOGUE)
    assert snapshot and not snapshot.arrays
    with pytest.raises(TypeError):
        iter(snapshot)
    with pytest.raises(KeyError):
        snapshot["old"]


def test_recorded_execution_inspection(tmp_path):
    _snapshot(tmp_path / "pro")
    _snapshot(tmp_path / "epi", diff=True)
    dims = {"x": 1, "y": 1, "z": 1}
    instance = {
        "Args": [],
        "SharedMem": 0,
        "BlockDims": dims,
        "GridDims": dims,
        "Occurrences": 1,
        "Prologue": "pro",
        "Epilogue": "epi",
    }
    record = {
        "StaticHash": "S",
        "KernelName": "kernel",
        "DemangledName": "kernel",
        "Modules": [],
        "ArgNames": [],
        "Specializations": [],
        "instances": {"id": instance},
    }
    path = tmp_path / "recording.json"
    path.write_text(json.dumps(record))
    recording = RecordedExecution.from_json(str(path))["id"]
    with recording.prologue.arrays as arrays:
        before = arrays["T"]
        restored = pickle.loads(pickle.dumps(recording.prologue))
    np.testing.assert_array_equal(restored["T"], before)
    delta = recording.epilogue["T"] - before
    np.testing.assert_array_equal(delta, [[0, 40], [0, 0]])


@pytest.mark.parametrize("base", [False, True])
def test_snapshot_paths(tmp_path, base):
    path = _snapshot(tmp_path / "pro")
    invalid = tmp_path / "removed"
    invalid.touch()
    for target, error in [(tmp_path, IsADirectoryError), (invalid, FileNotFoundError)]:
        ref = MemStateRef(
            path if base else str(target), "kernel", SnapshotType.EPILOGUE,
            str(target) if base else None,
        )
        if target == invalid:
            invalid.unlink()
        with pytest.raises(error):
            ref["T"]


def test_unreadable_snapshot(snapshot, tmp_path):
    path = tmp_path / "pro"
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("Process can read files without read permissions")
        with pytest.raises(PermissionError):
            snapshot["T"]
    finally:
        path.chmod(0o600)


def test_nonregular_snapshot(snapshot, tmp_path):
    path = tmp_path / "pro"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(OSError, match="regular snapshot file"):
        snapshot["T"]
