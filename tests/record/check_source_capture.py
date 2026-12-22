"""Check the kernel metadata after Proteus extraction and Mneme recording."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zlib


def read_manifest(ir, kernel, *, expect_compression=None):
    definition = next(
        line
        for line in ir.splitlines()
        if line.startswith("define ") and f"@{kernel}(" in line
    )
    attachment = re.search(r"!mneme\.source !(\d+)", definition)
    assert attachment, definition
    prefix = "!" + attachment[1] + ' = !{!"'
    node = next(line for line in ir.splitlines() if line.startswith(prefix))
    assert node.endswith('"}'), node
    encoded = node[len(prefix) : -2].encode()
    # llvm-dis escapes bytes in metadata strings as backslash and two hex digits.
    data = re.sub(
        rb"\\([0-9A-Fa-f]{2}|\\)",
        lambda m: b"\\" if m[1] == b"\\" else bytes.fromhex(m[1].decode()),
        encoded,
    )
    compressed = not data.startswith(b"{")
    if expect_compression is not None:
        assert compressed == expect_compression
    if compressed:
        decoded = zlib.decompress(data)
        assert len(decoded) > len(data)
        data = decoded
    return json.loads(data)


def check_manifest(manifest):
    source = Path(__file__).resolve().with_name("test_source_file.cpp")
    cwd = Path(manifest["cwd"])
    assert cwd.is_absolute()
    assert (cwd / manifest["main_file"]).resolve() == source
    assert manifest["manifest_version"] == 1
    assert manifest["compiler"]
    assert manifest["cc1"][0] == "-cc1"
    assert manifest["triple"] in manifest["cc1"]
    assert manifest["arch"] in manifest["cc1"]
    files = {(cwd / f["path"]).resolve(): f for f in manifest["files"]}
    for path in (source, source.parents[2] / "include/mneme/DeviceTraits.hpp"):
        contents = path.read_bytes()
        assert files[path]["size"] == len(contents)
        assert files[path]["sha256"] == hashlib.sha256(contents).hexdigest()


def check_recording(disassembler, preload, executable, capture):
    with tempfile.TemporaryDirectory() as directory:
        env = dict(os.environ, LD_PRELOAD=preload, MNEME_DATA_DIR=directory)
        subprocess.run([executable], env=env, check=True)
        records = list(Path(directory).glob("*.json"))
        assert len(records) == 3, records
        for record in records:
            info = json.loads(record.read_text())
            module = record.parent / info["Modules"][0]
            ir = subprocess.check_output([disassembler, module, "-o", "-"], text=True)
            if capture:
                check_manifest(read_manifest(ir, info["KernelName"]))
            else:
                assert "!mneme.source" not in ir


if __name__ == "__main__":
    disassembler, preload, default, enabled = sys.argv[1:]
    check_recording(disassembler, preload, default, False)
    check_recording(disassembler, preload, enabled, True)
