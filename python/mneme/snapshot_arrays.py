"""Host-side access to the named arrays in a recorded snapshot."""

import ctypes as ct
import math
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from threading import Lock

import numpy as np

from .llvm import ffi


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


class SnapshotArrays(Mapping[str, np.ndarray]):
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

    def metadata(self, name: str) -> ArrayMetadata:
        """Return layout information without creating a NumPy array."""
        return self._index()[name]

    def __contains__(self, name):
        return name in self._index()

    def __iter__(self):
        return iter(self._index())

    def __len__(self):
        return len(self._index())

    def __getitem__(self, name):
        with self:
            info = self._metadata[name]
            result = np.empty(info.shape, dtype=info.dtype)
            ct.memmove(result.ctypes.data, self._data[name], result.nbytes)
            result.flags.writeable = False
            return result
