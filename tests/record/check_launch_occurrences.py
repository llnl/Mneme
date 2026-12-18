"""Check occurrence IDs across kernels and capture filters."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main(binary, library, prefix):
    with TemporaryDirectory(prefix=Path(prefix).name, dir=Path(prefix).parent) as root:
        env = {
            key: value for key, value in os.environ.items() if not key.startswith("MNEME_")
        }
        env.update(
            LD_PRELOAD=library,
            MNEME_DATA_DIR=root,
            MNEME_RECORD_RANKS="all",
            MNEME_MAX_RECORDINGS_PER_INSTANCE="2",
        )
        runs = set()
        for filtered in (False, True):
            if filtered:
                env["MNEME_RR_KERNELS"] = "count_kernel"
            subprocess.run([binary, "interleaved"], env=env, check=True)
            (run,) = set(Path(root).iterdir()) - runs
            runs.add(run)
            (process,) = run.iterdir()
            captures = []
            for path in process.glob("*.json"):
                record = json.loads(path.read_text())
                assert run.name == f"run-{record['RunId']}"
                assert process.name == f"proc-{record['ProcessId']}"
                for capture in record["instances"].values():
                    captures.append(
                        (capture["OccurrenceId"], record["DemangledName"], capture)
                    )
            captures.sort()
            expected = [1, 3] if filtered else [1, 2, 3]
            assert [occurrence for occurrence, _, _ in captures] == expected
            repeated = [capture for _, name, capture in captures if "count_kernel" in name]
            assert [capture["LaunchIndex"] for capture in repeated] == [1, 2]
            assert all(capture["DeviceId"] is not None for _, _, capture in captures)
            assert {capture["StreamHandle"] for capture in repeated} == {"0x0"}
            if not filtered:
                _, name, capture = captures[1]
                assert "other_kernel" in name
                assert int(capture["StreamHandle"], 16) != 0
                assert capture["DeviceId"] == repeated[0]["DeviceId"]

        env.pop("MNEME_DATA_DIR")
        subprocess.run([binary, "interleaved"], cwd=root, env=env, check=True)
        (database,) = (Path(root) / "record-db").glob("run-*/proc-*/*.json")
        record = json.loads(database.read_text())
        assert database.parent.name == f"proc-{record['ProcessId']}"
        assert database.parent.parent.name == f"run-{record['RunId']}"


if __name__ == "__main__":
    main(*sys.argv[1:])
