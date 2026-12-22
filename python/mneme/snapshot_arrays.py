"""Access to named arrays in recorded snapshots and replay device memory."""

import ctypes as ct
import math
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from threading import Lock

import numpy as np

from .llvm import ffi
from .recorded_execution import MnemeRecordStateRef


@dataclass(frozen=True)
class ArrayMetadata:
    """A named array's layout and recorded device address. Offsets are bytes."""

    name: str
    dtype: np.dtype
    shape: tuple[int, ...]
    offset: int
    address: int

    @property
    def nbytes(self) -> int:
        return self.dtype.itemsize * math.prod(self.shape)


class _ArrayView(ct.Structure):
    _fields_ = [
        ("name", ct.c_void_p),
        ("name_size", ct.c_size_t),
        ("shape", ct.POINTER(ct.c_uint64)),
        ("rank", ct.c_size_t),
        ("offset", ct.c_uint64),
        ("address", ct.c_size_t),
        ("data", ct.c_void_p),
        ("dtype", ct.c_char_p),
    ]

    def metadata(self):
        if self.dtype is None:
            raise ValueError("Unsupported Mneme array dtype")
        return ArrayMetadata(
            ct.string_at(self.name, self.name_size).decode("utf-8", "surrogateescape"),
            np.dtype(self.dtype.decode("ascii")),
            tuple(self.shape[: self.rank]),
            self.offset,
            self.address,
        )


_HostSnapshot = ffi._make_opaque_ref("HostSnapshot")
ffi.lib.MnemePy_openHostSnapshot.argtypes = [
    ct.c_char_p, ct.c_char_p, ct.c_char_p,
    ct.POINTER(ct.POINTER(_ArrayView)), ct.POINTER(ct.c_size_t),
]
ffi.lib.MnemePy_openHostSnapshot.restype = _HostSnapshot
ffi.lib.MnemePy_closeHostSnapshot.argtypes = [_HostSnapshot]
ffi.lib.MnemePy_closeHostSnapshot.restype = None


def _check_snapshot_file(path):
    info = os.stat(path)
    if stat.S_ISDIR(info.st_mode):
        raise IsADirectoryError(path)
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"Expected a regular snapshot file: {path}")
    # Check read permissions before handing the path to the fatal native reader.
    with open(path, "rb"):
        pass


class _NamedArrays(Mapping[str, np.ndarray]):
    def metadata(self, name: str) -> ArrayMetadata:
        """Return layout information without creating a NumPy array."""
        return self._index()[name]

    def __contains__(self, name):
        return name in self._index()

    def __iter__(self):
        return iter(self._index())

    def __len__(self):
        return len(self._index())


class SnapshotArrays(_NamedArrays):
    """Cache layout information and share a host snapshot inside a with block."""

    def __init__(self, filename, kernel, base):
        self._filename = filename
        self._kernel = kernel
        self._base = base
        self._metadata = None
        self._lock = Lock()
        self._depth = 0
        self._host = None
        self._data = {}

    def __reduce__(self):
        # Workers reopen their own snapshots. Never pickle native addresses.
        return type(self), (self._filename, self._kernel, self._base)

    def __enter__(self):
        # ctypes releases the GIL during native reads and copies.
        with self._lock:
            if not self._depth:
                self._open()
            self._depth += 1
        return self

    def __exit__(self, *exc):
        with self._lock:
            self._depth -= 1
            if not self._depth:
                self._data.clear()
                ffi.lib.MnemePy_closeHostSnapshot(self._host)
                self._host = None

    def _open(self):
        _check_snapshot_file(self._filename)
        if self._base:
            _check_snapshot_file(self._base)
        views = ct.POINTER(_ArrayView)()
        count = ct.c_size_t()
        host = ffi.lib.MnemePy_openHostSnapshot(
            self._kernel.encode(), os.fsencode(self._filename),
            os.fsencode(self._base) if self._base else None,
            ct.byref(views), ct.byref(count),
        )
        if not host:
            raise ValueError("A differential snapshot requires a base prologue")
        try:
            metadata = {}
            data = {}
            for view in views[: count.value]:
                info = view.metadata()
                metadata[info.name] = info
                data[info.name] = view.data
        except BaseException:
            ffi.lib.MnemePy_closeHostSnapshot(host)
            raise
        self._metadata = metadata
        self._data = data
        self._host = host

    def _index(self):
        if self._metadata is not None:
            return self._metadata
        with self:
            return self._metadata

    def __getitem__(self, name):
        with self:
            info = self._metadata[name]
            result = np.empty(info.shape, dtype=info.dtype)
            ct.memmove(result.ctypes.data, self._data[name], result.nbytes)
            result.flags.writeable = False
            return result


ffi.lib.MnemePy_replayArrays.argtypes = [
    MnemeRecordStateRef, ct.POINTER(_ArrayView), ct.c_size_t,
]
ffi.lib.MnemePy_replayArrays.restype = ct.c_size_t
ffi.lib.MnemePy_copyReplayArray.argtypes = [
    MnemeRecordStateRef, ct.c_size_t, ct.c_uint64, ct.c_void_p, ct.c_size_t,
]
ffi.lib.MnemePy_copyReplayArray.restype = ct.c_bool


class ReplayArrays(_NamedArrays):
    """Read named arrays from the open executor’s live device memory."""

    def __init__(self, prologue, state):
        self._prologue = prologue
        self._state = state
        self._check_open()
        count = ffi.lib.MnemePy_replayArrays(state, None, 0)
        views = (_ArrayView * count)()
        ffi.lib.MnemePy_replayArrays(state, views, count)
        self._metadata = {}
        for view in views:
            info = view.metadata()
            self._metadata[info.name] = info

    def _check_open(self):
        if self._state is None or self._state is not self._prologue._state:
            raise RuntimeError("Replay memory is closed")

    def _index(self):
        self._check_open()
        return self._metadata

    def __getitem__(self, name):
        info = self.metadata(name)
        result = np.empty(info.shape, dtype=info.dtype)
        if not ffi.lib.MnemePy_copyReplayArray(
            self._state, info.address - info.offset, info.offset,
            result.ctypes.data, result.nbytes,
        ):
            raise RuntimeError(f"Could not copy replay output {name!r} from device")
        result.flags.writeable = False
        return result


ffi.lib.MnemePy_transferReplayInput.argtypes = [
    MnemeRecordStateRef, ct.c_size_t, ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_bool,
]
ffi.lib.MnemePy_transferReplayInput.restype = ct.c_bool


class ReplayInputs(ReplayArrays):
    """Named inputs restored before each launch of the open executor.

    Reads return independent NumPy copies. Assign a whole array to persist
    edits until the executor closes. Recording files are never modified.
    """

    def _transfer(self, info, array, write):
        if not ffi.lib.MnemePy_transferReplayInput(
            self._state, info.address - info.offset, info.offset,
            array.ctypes.data, info.nbytes, write,
        ):
            raise RuntimeError(f"Could not transfer replay input {info.name!r}")

    def __getitem__(self, name):
        info = self.metadata(name)
        result = np.empty(info.shape, dtype=info.dtype)
        self._transfer(info, result, False)
        return result

    def __setitem__(self, name, value):
        info = self.metadata(name)
        if not isinstance(value, np.ndarray) or value.dtype != info.dtype:
            raise TypeError(f"{name} requires a NumPy array of dtype {info.dtype}")
        if value.shape != info.shape:
            raise ValueError(f"{name} requires shape {info.shape}, got {value.shape}")
        self._transfer(info, np.ascontiguousarray(value), True)
