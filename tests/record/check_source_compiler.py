"""Exercise the capture plugin without linking or running a GPU application."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

from check_source_capture import read_manifest


def check_compiler(compiler, plugin, cwd, expect_compression):
    for directory in ("src/sub", "inc", "vendor", "quoted", "inc-extra", "after"):
        (cwd / directory).mkdir(parents=True)
    for header in (
        "inc/app.h",
        "vendor/library.h",
        "quoted/config.h",
        "inc-extra/internal.h",
        "inc-extra/ignored_probe.h",
        "after/sdk.h",
    ):
        (cwd / header).touch()
    (cwd / "src/link").symlink_to("../vendor")
    (cwd / "src/alias.h").symlink_to("../inc/target.h")
    (cwd / "inc/target.h").touch()
    (cwd / "vendor/detail.h").touch()
    (cwd / "src/loaded.h").write_text("#pragma once\n")
    (cwd / "src/probe.h").touch()
    (cwd / "src/test.hip").write_text(
        '#include "sub/../loaded.h"\n'
        '#include "alias.h"\n'
        '#include "link/detail.h"\n'
        '#include "loaded.h"\n'
        "#include <app.h>\n"
        "#include <library.h>\n"
        '#include "config.h"\n'
        "#include <internal.h>\n"
        "#include <sdk.h>\n"
        '#if __has_include("probe.h") && __has_include(<ignored_probe.h>)\n'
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
        "-Iinc/",
        "-isystem",
        str(cwd / "vendor"),
        "-iquote",
        "src/../quoted",
        "-Xclang",
        "-internal-isystem",
        "-Xclang",
        "inc-extra",
        "-idirafter",
        "after",
        "src/test.hip",
        "-o",
        "test.ll",
    ]

    def compile_manifest():
        subprocess.run(command, cwd=cwd, check=True)
        return read_manifest(
            (cwd / "test.ll").read_text(), "kernel", expect_compression=expect_compression
        )

    manifest = compile_manifest()
    assert "-o" not in manifest["cc1"]
    for directory in ("inc-extra", "after"):
        assert directory in manifest["cc1"]
    assert compile_manifest() == manifest
    entries = manifest["files"]
    files = {(cwd / f["path"]).resolve(): f for f in entries}
    assert len(files) == len(entries)
    assert set(files[cwd / "src/probe.h"]) == {"path"}
    loaded = {
        "inc/target.h",
        "vendor/detail.h",
        "src/loaded.h",
        "src/test.hip",
        "inc/app.h",
        "vendor/library.h",
        "quoted/config.h",
    }
    assert set(files) == {cwd / name for name in loaded | {"src/probe.h"}}
    for name in loaded:
        path = cwd / name
        contents = path.read_bytes()
        assert files[path]["size"] == len(contents)
        assert files[path]["sha256"] == hashlib.sha256(contents).hexdigest()

    result = subprocess.run(
        [*command, "-save-temps"], cwd=cwd, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Mneme source capture requires" in result.stderr, result.stderr

    # src/link points to vendor, so link/../other.h reaches cwd/other.h.
    (cwd / "other.h").touch()
    for directive in (
        '#include "link/../other.h"',
        '#if __has_include("link/../other.h")\n#endif',
    ):
        (cwd / "src/test.hip").write_text(directive + "\n")
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        assert result.returncode != 0, directive
        assert "link/../other.h" in result.stderr, result.stderr
        assert "does not resolve to the same file" in result.stderr, result.stderr
        # The normalized path exists on the second run, with a different ID.
        (cwd / "src/other.h").touch()


if __name__ == "__main__":
    expect_compression = bool(int(sys.argv[3])) if len(sys.argv) > 3 else None
    with tempfile.TemporaryDirectory() as directory:
        check_compiler(
            sys.argv[1], sys.argv[2], Path(directory).resolve(), expect_compression
        )
