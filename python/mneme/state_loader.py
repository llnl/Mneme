"""Size of the reusable pinned buffer used to load replay snapshots."""

import argparse
import re
import sys
from ctypes import c_size_t

from .llvm import ffi


def _native_size(fn):
    fn.argtypes = []
    fn.restype = c_size_t
    return fn()


DEFAULT_BUFFER_SIZE = _native_size(ffi.lib.MnemePy_defaultSnapshotBufferSize)
MIN_BUFFER_SIZE = _native_size(ffi.lib.MnemePy_minSnapshotBufferSize)


def buffer_bytes(value):
    """ A nice reader for human readable buffer sizes to make the CLI a bit easier to use
    """
    match = re.fullmatch(r"([0-9]+)(B|KiB|MiB|GiB)?", str(value), re.IGNORECASE)
    if not match:
        raise ValueError("buffer size must be a byte count or an integer with KiB, MiB or GiB")

    scale = {"b": 1, "kib": 1 << 10, "mib": 1 << 20, "gib": 1 << 30}
    size = int(match[1]) * scale[(match[2] or "B").lower()]
    if not MIN_BUFFER_SIZE <= size <= sys.maxsize:
        raise ValueError(
            f"buffer size must be at least {MIN_BUFFER_SIZE >> 10}KiB and fit in a signed pointer"
        )
    return size


def add_buffer_size_arg(parser):
    parser.add_argument(
        "--buffer-size", type=buffer_bytes, default=argparse.SUPPRESS,
        help=f"Size of the snapshot staging buffer, e.g. 4MiB (minimum: {MIN_BUFFER_SIZE >> 10}KiB, default: {DEFAULT_BUFFER_SIZE >> 20}MiB)",
    )
