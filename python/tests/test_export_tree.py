import hashlib
import json
import zlib

import pytest

from mneme.cli import main
from mneme.llvm.module import parse_assembly
from mneme.recorded_execution import RecordedExecution
from mneme.source_manifest import decode_manifest, export_recordings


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


def recording(tmp_path, payload, key="1"):
    modules = []
    for name, data in [("other", b"unrelated"), ("k", payload)]:
        escaped = "".join(f"\\{byte:02X}" for byte in data)
        ir = f'define void @{name}() !mneme.source !0 {{ ret void }}\n!0 = !{{!"{escaped}"}}'
        path = tmp_path / f"{key}-{name}.bc"
        with parse_assembly(ir) as module:
            module.to_bitcode(str(path))
        modules.append(str(path))
    return RecordedExecution(key, "k", "k", modules, [], [], {})


@pytest.mark.parametrize("compressed", [True, False])
def test_export_tree(tmp_path, manifest, compressed):
    payload = json.dumps(manifest).encode()
    record = recording(tmp_path, zlib.compress(payload) if compressed else payload)
    db = tmp_path / "1.json"
    record.to_json(str(db))
    output = tmp_path / "export"
    args = ["export-tree", str(tmp_path), "-o", str(output)]
    (tmp_path / "project/probe.h").write_bytes(b"updated after recording")
    assert main(args) == 0
    assert json.loads((output / "manifests/1.json").read_text()) == manifest
    root = output / "files" / tmp_path.relative_to(tmp_path.anchor)
    assert (root / "a.h").read_bytes() == b"header"
    assert (root / "project/t.hip").read_bytes() == (
        tmp_path / "project/t.hip"
    ).read_bytes()
    assert (root / "project/probe.h").read_bytes() == b"updated after recording"
    (root / "a.h").write_text("edited")
    assert main(args) == 1
    assert (root / "a.h").read_text() == "edited"
    (tmp_path / "a.h").unlink()
    assert record.source_manifest() == manifest


@pytest.mark.parametrize(
    "data, error", [(b"short", "size"), (b"edited", "SHA-256"), (None, "Missing")]
)
def test_changed_sources(tmp_path, manifest, data, error):
    write_record(tmp_path, "1", manifest)
    if data is None:
        (tmp_path / "project/probe.h").unlink()
    else:
        (tmp_path / "a.h").write_bytes(data)
    output = tmp_path / "export"
    with pytest.raises(ValueError, match=error):
        export_recordings(tmp_path, output)
    assert not output.exists()


def test_missing_manifest(tmp_path, capsys):
    record = recording(tmp_path, b"unused")
    record.kernel_name = "missing"
    assert record.source_manifest() is None
    db = tmp_path / "1.json"
    record.to_json(str(db))
    assert main(["export-tree", str(tmp_path)]) == 1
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


def write_record(tmp_path, key, manifest):
    record = recording(tmp_path, json.dumps(manifest).encode(), key)
    record.to_json(str(tmp_path / f"{key}.json"))


def test_shared_tree(tmp_path, manifest):
    write_record(tmp_path, "1", manifest)
    manifest["files"][1]["path"] = str(tmp_path / "a.h")
    write_record(tmp_path, "2", manifest)
    (tmp_path / "config.json").write_text("{}")
    assert main(["export-tree", str(tmp_path)]) == 0
    output = tmp_path / "sources"
    assert sorted(p.name for p in (output / "manifests").iterdir()) == ["1.json", "2.json"]
    assert json.loads((output / "manifests/2.json").read_text()) == manifest
    assert sorted(p.name for p in (output / "files").rglob("*") if p.is_file()) == [
        "a.h", "probe.h", "t.hip"
    ]


@pytest.mark.parametrize("loaded,probe", [("1", "2"), ("2", "1")])
def test_probe_cannot_mask_change(tmp_path, manifest, loaded, probe, capsys):
    write_record(tmp_path, loaded, manifest)
    manifest["files"][1] = {"path": "../a.h"}
    write_record(tmp_path, probe, manifest)
    (tmp_path / "a.h").write_bytes(b"edited")
    assert main(["export-tree", str(tmp_path)]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not (tmp_path / "sources").exists()


def test_conflicting_digests(tmp_path, manifest, capsys):
    write_record(tmp_path, "1", manifest)
    manifest["files"][1]["sha256"] = "0" * 64
    write_record(tmp_path, "2", manifest)
    assert main(["export-tree", str(tmp_path)]) == 1
    assert "Conflicting source digests" in capsys.readouterr().err
    assert not (tmp_path / "sources").exists()


def test_no_recordings(tmp_path, capsys):
    assert main(["export-tree", str(tmp_path)]) == 1
    assert "No recording databases" in capsys.readouterr().err
    assert not (tmp_path / "sources").exists()
