"""Decode a recorded source manifest and export its compilation inputs."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import zlib


def _valid_string(value):
    return isinstance(value, str) and bool(value) and "\x00" not in value


def decode_manifest(payload: bytes) -> dict:
    """Validate the version 1 JSON emitted by the source capture plugin."""
    try:
        if not payload.startswith(b"{"):
            payload = zlib.decompress(payload)
        manifest = json.loads(payload)
    except (zlib.error, ValueError) as exc:
        raise ValueError(f"Malformed source manifest: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("Expected a source manifest object")
    version = manifest.get("manifest_version")
    if type(version) is not int or version != 1:
        raise ValueError(f"Unsupported source manifest version: {version!r}")

    for key in ("main_file", "cwd", "compiler", "triple", "arch"):
        if not _valid_string(manifest.get(key)):
            raise ValueError(f"Invalid source manifest field: {key}")
    if not Path(manifest["cwd"]).is_absolute():
        raise ValueError("Source manifest cwd must be absolute")
    args = manifest.get("cc1")
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("Invalid source manifest cc1 arguments")

    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("Expected a source manifest file list")
    loaded = set()
    for entry in files:
        if not isinstance(entry, dict) or not _valid_string(entry.get("path")):
            raise ValueError("Invalid source manifest file path")
        if entry.keys() == {"path"}:
            continue
        size = entry.get("size")
        digest = entry.get("sha256")
        if (
            type(size) is not int
            or size < 0
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"Invalid size or SHA-256 for {entry['path']}")
        loaded.add(entry["path"])
    if manifest["main_file"] not in loaded:
        raise ValueError("Source manifest lacks the main file's digest")
    return manifest


def export_tree(manifest: dict, output: Path) -> None:
    """Export into a fresh directory and remove incomplete results on failure."""
    cwd = Path(manifest["cwd"])
    output.mkdir(mode=0o700, parents=True)
    try:
        for entry in manifest["files"]:
            source = cwd / entry["path"]
            if not source.is_file():
                raise ValueError(f"Missing source file: {source}")
            # Preserve the compiler's spelling through symlinks on read. Normalize
            # '..' and strip the root only when deriving the destination.
            absolute = Path(os.path.normpath(source))
            target = output / "files" / absolute.relative_to(absolute.anchor)
            if "size" in entry:
                data = source.read_bytes()
                if len(data) != entry["size"]:
                    raise ValueError(f"Source size mismatch: {source}")
                if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                    raise ValueError(f"Source SHA-256 mismatch: {source}")
            else:
                # Only existence was observed, e.g. through __has_include.
                data = b""
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(output)
        raise
