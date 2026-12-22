"""Exercise the capture plugin without linking or running a GPU application."""

from pathlib import Path
import subprocess
import sys
import tempfile

from check_source_capture import read_manifest


def check_compiler(compiler, plugin, cwd):
    (cwd / "sub").mkdir()
    (cwd / "loaded.h").write_text("#pragma once\n")
    (cwd / "probe.h").touch()
    (cwd / "test.hip").write_text(
        '#include "sub/../loaded.h"\n'
        '#include "loaded.h"\n'
        '#if __has_include("probe.h")\n'
        'extern "C" __attribute__((global)) void kernel() {}\n'
        "#endif\n"
    )
    command = [
        compiler,
        "--offload-device-only",
        "--offload-arch=gfx942",
        "-nogpuinc",
        "-nogpulib",
        f"-fplugin={plugin}",
        f"-fpass-plugin={plugin}",
        "-S",
        "-emit-llvm",
        "test.hip",
        "-o",
        "test.ll",
    ]

    def compile_manifest():
        subprocess.run(command, cwd=cwd, check=True)
        return read_manifest((cwd / "test.ll").read_text(), "kernel")

    manifest = compile_manifest()
    assert "-o" not in manifest["cc1"]
    assert compile_manifest() == manifest
    loaded = {(cwd / f["path"]).resolve() for f in manifest["loaded"]}
    known = {(cwd / path).resolve() for path in manifest["known_not_loaded"]}
    assert cwd / "loaded.h" in loaded
    assert cwd / "probe.h" in known
    assert loaded.isdisjoint(known)

    result = subprocess.run(
        [*command, "-save-temps"], cwd=cwd, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Mneme source capture requires" in result.stderr, result.stderr


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check_compiler(*sys.argv[1:], Path(directory).resolve())
