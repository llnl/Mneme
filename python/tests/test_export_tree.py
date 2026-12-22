import hashlib
import json
import zlib

import pytest

from mneme.cli import main
from mneme.llvm.module import parse_assembly
from mneme.recorded_execution import RecordedExecution
from mneme.source_manifest import decode_manifest, export_tree


@pytest.fixture
def manifest(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    source = b'#include "a.h"\n'
    (project / "t.hip").write_bytes(source)
    (tmp_path / "a.h").write_bytes(b"header")
    (project / "probe.h").write_bytes(b"not read")

    def loaded(path, data):
        return {
            "path": path,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    return {
        "manifest_version": 1,
        "main_file": "t.hip",
        "cwd": str(project),
        "compiler": "clang",
        "arch": "gfx942",
        "triple": "amdgcn-amd-amdhsa",
        "cc1": ["-cc1", "t.hip"],
        "files": [
            loaded("t.hip", source),
            loaded("../a.h", b"header"),
            {"path": str(project / "probe.h")},
        ],
    }


def recording(tmp_path, payload):
    modules = []
    for name, data in [("other", b"unrelated"), ("k", payload)]:
        escaped = "".join(f"\\{byte:02X}" for byte in data)
        ir = f'define void @{name}() !mneme.source !0 {{ ret void }}\n!0 = !{{!"{escaped}"}}'
        path = tmp_path / f"{name}.bc"
        with parse_assembly(ir) as module:
            module.to_bitcode(str(path))
        modules.append(str(path))
    return RecordedExecution("1", "k", "k", modules, [], [], {})


@pytest.mark.parametrize("compressed", [True, False])
def test_export_tree(tmp_path, manifest, compressed):
    payload = json.dumps(manifest).encode()
    record = recording(tmp_path, zlib.compress(payload) if compressed else payload)
    db = tmp_path / "recording.json"
    record.to_json(str(db))
    output = tmp_path / "export"
    args = ["export-tree", str(db), "-o", str(output)]
    assert main(args) == 0
    assert json.loads((output / "manifest.json").read_text()) == manifest
    root = output / "files" / tmp_path.relative_to(tmp_path.anchor)
    assert (root / "a.h").read_bytes() == b"header"
    assert (root / "project/t.hip").read_bytes() == (
        tmp_path / "project/t.hip"
    ).read_bytes()
    assert (root / "project/probe.h").read_bytes() == b""
    (root / "a.h").write_text("edited")
    assert main(args) == 1
    assert (root / "a.h").read_text() == "edited"
    (tmp_path / "a.h").unlink()
    assert record.source_manifest() == manifest


@pytest.mark.parametrize(
    "data, error", [(b"short", "size"), (b"edited", "SHA-256"), (None, "Missing")]
)
def test_changed_sources(tmp_path, manifest, data, error):
    if data is None:
        (tmp_path / "project/probe.h").unlink()
    else:
        (tmp_path / "a.h").write_bytes(data)
    output = tmp_path / "export"
    with pytest.raises(ValueError, match=error):
        export_tree(manifest, output)
    assert not output.exists()


def test_missing_manifest(tmp_path, capsys):
    record = recording(tmp_path, b"unused")
    record.kernel_name = "missing"
    assert record.source_manifest() is None
    db = tmp_path / "recording.json"
    record.to_json(str(db))
    assert main(["export-tree", str(db), "-o", str(tmp_path / "out")]) == 1
    assert "CAPTURE_SOURCE" in capsys.readouterr().err


def test_invalid_manifest(manifest):
    with pytest.raises(ValueError, match="Malformed"):
        decode_manifest(b"bad zlib")
    with pytest.raises(ValueError, match="version"):
        decode_manifest(b'{"manifest_version":2}')
    manifest["files"][0].pop("size")
    with pytest.raises(ValueError, match="size"):
        decode_manifest(json.dumps(manifest).encode())


def test_malformed_metadata():
    with parse_assembly(
        "define void @k() !mneme.source !0 { ret void }\n!0 = !{i32 1}"
    ) as module:
        with pytest.raises(ValueError, match="mneme.source"):
            module.source_manifest_bytes("k")


def test_conflicting_paths(tmp_path, manifest):
    manifest["files"].append({"path": "./t.hip"})
    output = tmp_path / "export"
    with pytest.raises(FileExistsError):
        export_tree(manifest, output)
    assert not output.exists()
