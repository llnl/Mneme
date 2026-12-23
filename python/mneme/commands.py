"""
Mneme command-line interface implementation.

This module defines the concrete subcommands exposed by the ``mneme`` CLI.
Each command is implemented as a small class with two static entry points:

  - ``set_cli_args(parser)``: declares command-specific arguments
  - ``run(args, verbosity)``: executes the command

The CLI supports workflows for:
  * recording GPU executions (``record``)
  * cleaning, copying, and moving recorded databases (``clean``, ``copy``, ``move``)
  * querying Mneme configuration (``config``)
  * replaying and executing recorded kernels with custom configurations (``execute``)

This module is intentionally procedural and orchestration-focused.
It delegates all heavy lifting to lower-level Mneme components such as
``RecordedExecution`` and ``BaseExecutor``.
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from mneme.llvm import utils
from mneme.mneme_logging import logger
from mneme.mneme_types import ExperimentConfiguration, dim3
from mneme.source_manifest import export_recordings
from mneme.state_loader import add_buffer_size_arg
from mneme.pass_plugins import add_pass_plugin_args
from mneme.proteus import jit
from mneme.recorded_execution import RecordedExecution
from mneme.replay_executor import BaseExecutor, noop_verifies_warning
from mneme.replay_stages import default_stage_chain
from mneme.utils import MnemeEncoder

VERIFICATION_FAILED_EXIT_CODE = 3


def _copy_or_move(sources, dest, move=False):
    for s in sources:
        if not s.exists():
            continue

        exec = RecordedExecution.from_json(str(s))
        new_ir_files = []
        for ll in exec.llvm_files:
            dest_ll = dest / Path(ll).name
            if move:
                shutil.move(ll, dest_ll)
            else:
                shutil.copy(ll, dest_ll)
            new_ir_files.append(str(dest_ll))

        exec.llvm_files = new_ir_files

        for _, kernel in exec.items():
            kfn = Path(kernel.prologue.fn)
            dest_kfn = dest / kfn.name
            if move:
                shutil.move(kfn, dest_kfn)
            else:
                shutil.copy(kfn, dest_kfn)
            kernel.prologue.fn = str(dest_kfn)

            kfn = Path(kernel.epilogue.fn)
            dest_kfn = dest / kfn.name
            if move:
                shutil.move(kfn, dest_kfn)
            else:
                shutil.copy(kfn, dest_kfn)
            kernel.epilogue.fn = str(dest_kfn)

        json_fn = dest / s.name
        exec.to_json(str(json_fn))
        if move:
            s.unlink()
        return 0


class Clean:
    """
    Remove recorded Mneme databases and associated artifacts.

    This command deletes:
      - the specified Mneme JSON database files
      - all referenced LLVM IR files
      - all prologue/epilogue snapshot files

    Use with care: this operation is destructive.
    """

    @staticmethod
    def set_cli_args(parser):
        parser.add_argument(
            "record_database", help="Recorded Mneme DB files", nargs="+"
        )
        parser.set_defaults(func=Clean.run)

    @staticmethod
    def run(args, verbosity):
        dbs = args.record_database
        for db in dbs:
            if not Path(db).exists():
                raise FileNotFoundError(f"Mneme Database '{db}' does not exist")

        ir_records = set()
        mneme_db_files = set()
        for db in dbs:
            exec = RecordedExecution.from_json(db)
            ir_records |= {Path(e) for e in exec.llvm_files}
            for _, kernel in exec.items():
                mneme_db_files.add(Path(kernel.prologue.fn))
                mneme_db_files.add(Path(kernel.epilogue.fn))
            Path(db).unlink()

        for fn in ir_records:
            if fn.exists():
                fn.unlink()

        for fn in mneme_db_files:
            if fn.exists():
                fn.unlink()
        return 0


class ExportTree:
    @staticmethod
    def set_cli_args(parser):
        parser.add_argument("directory", type=Path, help="Mneme recording directory")
        parser.add_argument(
            "-o",
            "--output",
            type=Path,
            help="New output directory (default: <directory>/sources)",
        )
        parser.set_defaults(func=ExportTree.run)

    @staticmethod
    def run(args, verbosity):
        try:
            export_recordings(args.directory, args.output or args.directory / "sources")
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            print(f"mneme export-tree: {exc}", file=sys.stderr)
            return 1
        return 0


class Copy:
    """
    Copy one or more Mneme recording databases to a new directory.

    All referenced artifacts (LLVM IR, prologue, epilogue snapshots)
    are duplicated and the database is rewritten to point to the new locations.
    """

    @staticmethod
    def set_cli_args(parser):
        parser.add_argument(
            "record_database",
            nargs="+",
            help="Source paths of Mneme DB records followed by a destination path to which data will be copied to",
        )
        parser.set_defaults(func=Copy.run)

    @staticmethod
    def run(args, verbosity):
        paths = args.record_database
        if len(paths) < 2:
            raise ValueError(
                f"Please provide both source and destination directories {paths}"
            )

        *_sources, _dest = paths
        dest = Path(_dest).absolute()
        if not dest.exists():
            raise RuntimeError(f"Destination target '{str(dest)}' does not exist")
        if not dest.is_dir():
            raise NotADirectoryError(
                f"Destination target '{str(dest)}' is not a directory"
            )

        sources = [Path(s) for s in _sources]
        return _copy_or_move(sources, dest)


class Move:
    """
    Move one or more Mneme recording databases to a new directory.

    This is equivalent to ``copy`` followed by deletion of the original files.
    All internal paths in the database are rewritten accordingly.
    """

    @staticmethod
    def set_cli_args(parser):
        parser.add_argument(
            "record_database",
            nargs="+",
            help="Source paths of Mneme DB records followed by a destination path to which data will be moved to",
        )
        parser.set_defaults(func=Move.run)

    @staticmethod
    def run(args, verbosity):
        paths = args.record_database
        if len(paths) < 2:
            raise ValueError(
                f"Please provide both source and destination directories {paths}"
            )

        *_sources, _dest = paths
        dest = Path(_dest).absolute()
        if not dest.exists():
            raise RuntimeError(f"Destination target '{str(dest)}' does not exist")
        if not dest.is_dir():
            raise NotADirectoryError(
                f"Destination target '{str(dest)}' is not a directory"
            )

        sources = [Path(s) for s in _sources]

        return _copy_or_move(sources, dest, move=True)


_RECORDING_FILTER_ENV_VARS = (
    "MNEME_SKIP_RECORDINGS",
    "MNEME_MAX_RECORDINGS",
    "MNEME_MAX_RECORDINGS_PER_INSTANCE",
    "MNEME_RR_KERNELS",
)


def _load_recording_filter(path, parser):
    """ Convert YAML to JSON.
        The Mneme rt validates, so we don't do it here. 
    """
    import yaml

    try:
        with open(path) as stream:
            document = yaml.safe_load(stream)

        if not isinstance(document, dict):
            parser.error("The recording filter document must be a mapping")

        return json.dumps(document, allow_nan=False)
    except (OSError, yaml.YAMLError, TypeError, ValueError) as exc:
        parser.error(f"Cannot load filter config {path!r}: {exc}")


def _parse_recording_count(value, flag, env_name, parser):
    try:
        if not value.isascii() or not value.isdecimal():
            raise ValueError()

        count = int(value)
        if count > 2**64 - 1:
            raise ValueError()

        return count
    except ValueError:
        parser.error(f"{flag} / {env_name} requires a nonnegative 64-bit integer")


def _prepare_default_recording_controls(args, record_env, mode):
    """Resolve default-mode controls or warn and remove them in other modes."""
    count_options = (
        (
            "--per-kernel-skip-recordings",
            "MNEME_SKIP_RECORDINGS",
            args.per_kernel_skip_recordings,
        ),
        (
            "--per-kernel-max-recordings",
            "MNEME_MAX_RECORDINGS",
            args.per_kernel_max_recordings,
        ),
        (
            "--per-instance-max-recordings",
            "MNEME_MAX_RECORDINGS_PER_INSTANCE",
            args.per_instance_max_recordings,
        ),
    )
    supplied = [name for name in _RECORDING_FILTER_ENV_VARS if name in record_env]
    supplied.extend(flag for flag, _, value in count_options if value is not None)

    if mode != "default":
        if supplied:
            print(
                f"[mneme] Warning: {', '.join(supplied)} are ignored in "
                f"{mode} filter mode; they apply only in default mode.",
                file=sys.stderr,
            )
        for name in _RECORDING_FILTER_ENV_VARS:
            record_env.pop(name, None)
        return

    for flag, env_name, value in count_options:
        if value is None:
            value = record_env.get(env_name)

        if value is not None:
            record_env[env_name] = str(
                _parse_recording_count(value, flag, env_name, args.parser)
            )


def _prepare_recording_filter(args, record_env):
    """Resolve CLI filtering and prepare the environment and JSON."""
    mode = args.filter_mode
    if mode is None:
        mode = "config" if args.filter_config is not None else "default"

    # --filter-config is shorthand for setting --filter-mode config
    # error if the user provided a different mode or omitted the config file
    if args.filter_config is not None and mode != "config":
        args.parser.error("--filter-config requires --filter-mode config")

    if mode == "config" and not args.filter_config:
        args.parser.error("--filter-mode config requires --filter-config")

    filter_json = None
    if args.filter_config:
        filter_json = _load_recording_filter(args.filter_config, args.parser)

    _prepare_default_recording_controls(args, record_env, mode)

    record_env.pop("MNEME_FILTER_CONFIG", None)
    record_env["MNEME_FILTER_MODE"] = mode
    return filter_json


@contextmanager
def _recording_filter_file(filter_json, record_db_dir):
    """Keep a config-mode filter file available until the application exits."""
    if filter_json is None:
        yield None
        return

    with tempfile.TemporaryDirectory(
        prefix=".mneme-filter-", dir=record_db_dir
    ) as directory:
        path = Path(directory) / "policy.json"
        path.write_text(filter_json)
        yield path


class Record:
    """
    Record GPU kernel executions using Mneme.

    This command runs a user-provided executable under ``LD_PRELOAD`` with
    the Mneme recording runtime enabled. Kernel launches, memory state,
    and execution metadata are captured into one or more Mneme databases.

    The command expects ``--`` to separate Mneme arguments from the target
    executable and its arguments.
    """

    @staticmethod
    def set_cli_args(parser):
        parser.add_argument(
            "-rdb",
            "--record-db-dir",
            dest="record_db_dir",
            default=os.getcwd(),
            help="Path to directory to store the recorded database(s) and memory snapshots",
        )
        parser.add_argument(
            "--chunk-size",
            default=None,
            help=(
                "Device memory Mneme maps at once and packs allocations into, "
                "as bytes or with a suffix such as 64MB or 4GB, where MB "
                "means MiB (a multiple of 2 MiB; default 4GB). Sets MNEME_CHUNK_SIZE."
            ),
        )
        # Ignored; kept so existing scripts still parse.
        parser.add_argument(
            "-vass",
            "--virtual-address-space-size",
            type=int,
            default=None,
            help=argparse.SUPPRESS,
        )

        parser.add_argument(
            "--filter-mode",
            choices=["default", "scoped", "config"],
            default=None,
            help=(
                "Select built-in recording defaults, application scopes, or a filter config; "
                "defaults to config with --filter-config, otherwise default"
            ),
        )
        parser.add_argument(
            "--filter-config",
            help="YAML or JSON recording filter file; implies --filter-mode config",
        )
        parser.add_argument(
            "-mr",
            "--per-kernel-max-recordings",
            default=None,
            help="Maximum captures per kernel in default mode (environment or 4 if omitted)",
        )
        parser.add_argument(
            "-mri",
            "--per-instance-max-recordings",
            default=None,
            help=(
                "Maximum captures per launch configuration in default mode "
                "(environment or 1 if omitted); they count toward "
                "--per-kernel-max-recordings"
            ),
        )
        parser.add_argument(
            "-sr",
            "--per-kernel-skip-recordings",
            default=None,
            help="Launches to skip per kernel in default mode (environment or 0 if omitted)",
        )
        parser.add_argument(
            "--epilogue-format",
            choices=["bytes", "diff", "best"],
            default="diff",
            help="The format to use when saving epilogue snapshots: full bytes, diffs from the prologue, or the smaller of the two",
        )
        parser.add_argument(
            "-rr",
            "--record-ranks",
            dest="record_ranks",
            default=None,
            help=(
                "Restrict recording to a comma-separated set of MPI ranks "
                "(e.g. '0', '0,1,3'), or 'all' for every rank. "
                "Overrides MNEME_RECORD_RANKS and filter-file defaults.ranks. "
                "Without any rank setting, distributed runs record on rank 0; "
                "single-process runs record."
            ),
        )
        parser.add_argument(
            "--copy-source",
            dest="copy_source",
            action="store_true",
            help="Copy the source file that defines each recorded kernel into the record directory",
        )
        parser.add_argument("cmd", nargs=argparse.REMAINDER)
        parser.set_defaults(func=Record.run, parser=parser)

    @staticmethod
    def run(args, verbosity):
        parser = args.parser
        idx = 0
        try:
            idx = args.cmd.index("--")
        except ValueError:
            idx = -1

        if idx != 0:
            parser.error(f"Unrecognized options are passed to mneme {args.cmd[:idx]}")

        cmd = args.cmd[idx + 1 :]
        record_env = os.environ.copy()

        filter_json = _prepare_recording_filter(args, record_env)

        librecord_path = utils.get_mneme_record_library_name()
        logger.debug(f"LD_PRELOAD={librecord_path}")
        record_env["LD_PRELOAD"] = librecord_path
        if args.virtual_address_space_size is not None:
            print(
                "mneme: warning: -vass is deprecated and ignored. Mneme no "
                "longer reserves a fixed address space; it maps device memory "
                "on demand in chunks. Use --chunk-size to set the chunk size.",
                file=sys.stderr,
            )
        if args.chunk_size is not None:
            logger.debug(f"MNEME_CHUNK_SIZE={args.chunk_size}")
            record_env["MNEME_CHUNK_SIZE"] = args.chunk_size

        record_db_dir = Path(args.record_db_dir).resolve()
        if record_db_dir.exists() and not record_db_dir.is_dir():
            raise NotADirectoryError(f"Path '{args.record_db_dir}' is not a directory")
        record_db_dir.mkdir(parents=True, exist_ok=True)

        logger.debug(f"MNEME_DATA_DIR={str(record_db_dir)}")
        record_env["MNEME_DATA_DIR"] = str(record_db_dir)

        record_env["MNEME_EPILOGUE_TYPE"] = args.epilogue_format.lower()

        if args.record_ranks is not None:
            logger.debug(f"MNEME_RECORD_RANKS={args.record_ranks}")
            record_env["MNEME_RECORD_RANKS"] = str(args.record_ranks)

        if args.copy_source:
            logger.debug("MNEME_COPY_SOURCE=1")
            record_env["MNEME_COPY_SOURCE"] = "1"

        if verbosity is not None:
            logger.debug(f"MNEME_LOG_LEVEL={verbosity}")
            record_env["MNEME_LOG_LEVEL"] = verbosity

        try:
            with _recording_filter_file(filter_json, record_db_dir) as filter_path:
                if filter_path is not None:
                    record_env["MNEME_FILTER_CONFIG"] = str(filter_path)

                try:
                    result = subprocess.run(cmd, env=record_env)
                except FileNotFoundError:
                    parser.error(f"Executable '{cmd[0]}' not found")
                except PermissionError:
                    parser.error(f"Executable '{cmd[0]}' is not executable")
                except OSError as exc:
                    parser.error(f"Failed to execute '{cmd[0]}': {exc.strerror}")
        except OSError as exc:
            parser.error(
                f"Failed to manage temporary recording filter in "
                f"'{record_db_dir}': {exc}"
            )

        return result.returncode


class Config:
    """
    Query Mneme build-time configuration.

    This command prints values from Mneme’s installation-time configuration
    file, similar in spirit to ``llvm-config``.
    """

    @staticmethod
    def set_cli_args(parser):
        cfg_file = Path(utils.get_config_file())
        if not cfg_file.exists():
            raise RuntimeError("mneme config file not found — installation broken.")

        with open(cfg_file) as fd:
            cfg = json.load(fd)

        runtime_prefix = str(cfg_file.parent.resolve())

        # Replace @PREFIX@ placeholder with actual mneme installation path
        for k, v in cfg.items():
            if isinstance(v, str):
                cfg[k] = v.replace("@PREFIX@", runtime_prefix)

        parser.add_argument("key", choices=list(cfg.keys()), help="Config key to query")
        parser.add_argument(
            "--capture-source",
            action="store_true",
            help="Include the experimental source manifest plugin in cflags",
        )
        parser.set_defaults(func=Config.run, mneme_config=cfg, config_parser=parser)

    @staticmethod
    def run(args, verbosity):
        key = args.key
        cfg = args.mneme_config

        if key not in cfg:
            raise ValueError(
                f"Unknown config key '{key}'. Available: {list(cfg.keys())}"
            )

        value = cfg[key]
        if args.capture_source:
            if key != "cflags":
                args.config_parser.error("--capture-source requires the cflags key")
            plugin = Path(cfg["libdir"]) / "libMnemeSourceCapture.so"
            value += f" -fplugin={plugin} -fpass-plugin={plugin}"

        # Pretty print lists as space-separated, like llvm-config
        if isinstance(value, list):
            print(" ".join(value))
        else:
            print(value)


class Tune:
    """
    Tune a recorded kernel using Mneme's in-process replay executor.
    """

    # tuning dependencies are optional so the modules are imported lazily

    @staticmethod
    def set_cli_args(parser):
        if importlib.util.find_spec("optuna") is None:
            parser.set_defaults(func=Tune.missing_optuna, parser=parser)
            return

        from mneme.tuning.cli import add_tune_args

        add_tune_args(parser)
        parser.set_defaults(func=Tune.run, parser=parser)

    @staticmethod
    def run(args, verbosity):
        from mneme.tuning.cli import run_tune

        return run_tune(args, verbosity)

    @staticmethod
    def missing_optuna(args, verbosity):
        print(
            "mneme tune requires optuna, please install mneme with the tune extra "
            "or install optuna, e.g. pip install mneme[tune]",
            file=sys.stderr,
        )
        return 1


class Replay(BaseExecutor):
    """
    Replay and execute a recorded kernel with a user-defined configuration.

    This command allows:
      - overriding grid/block dimensions
      - enabling specialization and launch bounds
      - selecting an LLVM optimization pipeline
      - controlling code generation parameters
      - executing the kernel multiple times for measurement

    The execution reuses the recorded prologue/epilogue state to ensure
    correctness and reproducibility.
    """

    @staticmethod
    def set_cli_args(parser):
        parser.add_argument(
            "-rdb",
            "--record-database",
            dest="record_db",
            required=True,
            help="Path to Mneme JSON/db file",
        )

        parser.add_argument(
            "-record-id",
            "-rid",
            dest="record_id",
            default=None,
            help="Kernel ID to operate on; inferred when the database contains exactly one instance",
        )

        parser.add_argument(
            "--grid-dim-x",
            "-gidx",
            dest="grid_dim_x",
            type=int,
            default=None,
            help="Value of GridDim.x during kernel replay, when omitted the recorded value is used",
        )

        parser.add_argument(
            "--grid-dim-y",
            "-gidy",
            dest="grid_dim_y",
            type=int,
            default=None,
            help="Value of GridDim.y during kernel replay, when omitted the recorded value is used",
        )

        parser.add_argument(
            "--grid-dim-z",
            "-gidz",
            dest="grid_dim_z",
            type=int,
            default=None,
            help="Value of GridDim.z during kernel replay, when omitted the recorded value is used",
        )

        parser.add_argument(
            "--block-dim-x",
            "-bidx",
            dest="block_dim_x",
            type=int,
            default=None,
            help="Value of BlockDim.x during kernel replay, when omitted the recorded value is used",
        )

        parser.add_argument(
            "--block-dim-y",
            "-bidy",
            dest="block_dim_y",
            type=int,
            default=None,
            help="Value of BlockDim.y during kernel replay, when omitted the recorded value is used",
        )

        parser.add_argument(
            "--block-dim-z",
            "-bidz",
            dest="block_dim_z",
            type=int,
            default=None,
            help="Value of BlockDim.z during kernel replay, when omitted the recorded value is used",
        )

        parser.add_argument(
            "--shared-mem",
            "-shem",
            dest="shared_mem",
            type=int,
            default=None,
            help="Size of shared memory, if not set we default to recorded value",
        )

        parser.add_argument(
            "--specialize",
            default=False,
            required=False,
            action=argparse.BooleanOptionalAction,
            dest="specialize",
            help="Apply argument specialization on the kernel",
        )

        parser.add_argument(
            "--set-launch-bounds",
            "-slb",
            dest="set_launch_bounds",
            default=False,
            required=False,
            action=argparse.BooleanOptionalAction,
            help="Set the launch bounds of the execution",
        )

        parser.add_argument(
            "--max-threads",
            default=None,
            required=False,
            type=int,
            dest="max_threads",
            help="Set launch bound 'max_threads' parameter to the provided value",
        )

        parser.add_argument(
            "--min-threads-per-block",
            default=0,
            type=int,
            dest="min_blocks_per_sm",
            help="Set launch bound 'min_blocks_per_sm' of kernel to the provided value",
        )

        parser.add_argument(
            "--specialize-dims",
            "-sdims",
            dest="specialize_dims",
            default=False,
            required=False,
            action=argparse.BooleanOptionalAction,
            help="Specialize ThreadID.*, BlockDim.* and GridDim.* with constants",
        )

        parser.add_argument(
            "passes",
            help="Compilation pipeline of the kernel to execute",
        )

        parser.add_argument(
            "--codegen-opt",
            "-co",
            dest="codegen_opt",
            type=int,
            default=3,
            help="Optimization level to be used when generating machine code (back end optimizations)",
        )

        parser.add_argument(
            "--kernel-timing",
            choices=["on", "off"],
            default="on",
            help="Enable internal GPU timing (default: on); use off with external profilers",
        )

        parser.add_argument(
            "--iterations",
            "-it",
            required=False,
            type=int,
            help="The number of iterations to run every execution, used to get statistical meaningful results",
            default=3,
        )

        parser.add_argument(
            "--output-ll",
            "-ol",
            dest="output_ll",
            required=False,
            default=None,
            help="Store the output LLVM IR to this file",
        )

        parser.add_argument(
            "--ir",
            dest="ir",
            default=None,
            help="Replay this LLVM IR file (.bc or .ll) instead of the recorded "
            "IR; it must define the recorded kernel with the same signature",
        )

        parser.add_argument(
            "--warmup",
            "-wu",
            required=False,
            type=int,
            help="The number of warmup iterations to run before the actual timing runs; defaults to zero when --kernel-timing off",
            default=None,
        )

        parser.add_argument(
            "--short-circuit",
            "-sc",
            required=False,
            action=argparse.BooleanOptionalAction,
            help="Cancel the timing stage if verification fails",
            default=False,
        )

        add_buffer_size_arg(parser)
        add_pass_plugin_args(parser)

        parser.set_defaults(func=Replay.run)

    def __init__(self, *args, **kwargs):
        self.grid_dim_x = kwargs.pop("grid_dim_x", None)
        self.grid_dim_y = kwargs.pop("grid_dim_y", None)
        self.grid_dim_z = kwargs.pop("grid_dim_z", None)

        self.block_dim_x = kwargs.pop("block_dim_x", None)
        self.block_dim_y = kwargs.pop("block_dim_y", None)
        self.block_dim_z = kwargs.pop("block_dim_z", None)

        self.shared_mem = kwargs.pop("shared_mem", None)
        self.specialize = kwargs.pop("specialize", False)
        self.set_launch_bounds = kwargs.pop("set_launch_bounds", False)
        self.max_threads = kwargs.pop("max_threads", None)
        self.min_blocks_per_sm = kwargs.pop("min_blocks_per_sm", 0)
        self.specialize_dims = kwargs.pop("specialize_dims", False)
        self.passes = kwargs.pop("passes", None)
        self.codegen_opt = kwargs.pop("codegen_opt", 3)

        self.output_ll = kwargs.pop("output_ll", None)
        self.ir = kwargs.pop("ir", None)
        kernel_timing = kwargs.pop("kernel_timing", "on") == "on"
        warmup = kwargs.pop("warmup", None)
        if warmup is None:
            warmup = 2 if kernel_timing else 0
        kwargs["stage_chain"] = default_stage_chain(
            iterations=kwargs.pop("iterations", 3),
            warmup=warmup,
            short_circuit=kwargs.pop("short_circuit", False),
            kernel_timing=kernel_timing,
        )

        super().__init__(*args, **kwargs)
        self._db = None

    def get_mneme_config(self, passes):
        """
        Construct an ExperimentConfiguration from CLI arguments and recorded defaults.

        CLI-provided values override recorded values where present.
        Missing values are filled from the original recorded execution.

        Parameters
        ----------
        passes
            Textual LLVM pass pipeline, as accepted by ``opt -passes``.

        Returns
        -------
        ExperimentConfiguration
            Fully specified configuration ready for execution.
        """
        self.block_dim_x = (
            self.kernel_descr.block_dim.x
            if (self.block_dim_x is None)
            else self.block_dim_x
        )
        self.block_dim_y = (
            self.kernel_descr.block_dim.y
            if (self.block_dim_y is None)
            else self.block_dim_y
        )
        self.block_dim_z = (
            self.kernel_descr.block_dim.z
            if (self.block_dim_z is None)
            else self.block_dim_z
        )

        self.grid_dim_x = (
            self.kernel_descr.grid_dim.x
            if (self.grid_dim_x is None)
            else self.grid_dim_x
        )
        self.grid_dim_y = (
            self.kernel_descr.grid_dim.y
            if (self.grid_dim_y is None)
            else self.grid_dim_y
        )
        self.grid_dim_z = (
            self.kernel_descr.grid_dim.z
            if (self.grid_dim_z is None)
            else self.grid_dim_z
        )

        max_threads = self.max_threads
        if self.set_launch_bounds:
            if self.max_threads == -1 or self.max_threads is None:
                max_threads = self.block_dim_x * self.block_dim_y * self.block_dim_z

        self.shared_mem = (
            self.kernel_descr.shared_mem if self.shared_mem is None else self.shared_mem
        )

        return ExperimentConfiguration(
            grid=dim3(self.grid_dim_x, self.grid_dim_y, self.grid_dim_z),
            block=dim3(self.block_dim_x, self.block_dim_y, self.block_dim_z),
            shared_mem=self.shared_mem,
            specialize=self.specialize,
            set_launch_bounds=self.set_launch_bounds,
            max_threads=max_threads,
            min_blocks_per_sm=self.min_blocks_per_sm,
            specialize_dims=self.specialize_dims,
            passes=passes,
            codegen_opt=self.codegen_opt,
            prune=True,
            internalize=True,
        )

    def __str__(self):
        return f"{self.__class__.__name__}"

    def load_ir(self, recorded):
        """Load ``self.ir`` and check it can stand in for ``recorded``."""
        path = Path(self.ir)
        if path.suffix not in (".bc", ".ll"):
            raise ValueError(f"--ir {path}: expected a .bc or .ll file")
        if not path.is_file():
            raise ValueError(f"--ir {path}: no such file")
        name = self.kernel_descr.kernel_name
        ir = self.set_new_ir(str(path))
        try:
            kernel = ir.get_function(name)
        except NameError:
            kernel = None
        if kernel is None or kernel.is_declaration:
            raise ValueError(f"--ir {path}: does not define kernel {name}")
        expected = [str(a.type) for a in recorded.get_function(name).arguments]
        actual = [str(a.type) for a in kernel.arguments]
        if actual != expected:
            raise ValueError(
                f"--ir {path}: kernel {name} takes ({', '.join(actual)}), "
                f"recorded kernel takes ({', '.join(expected)})"
            )
        return ir

    @staticmethod
    def run(args, verbosity):
        kwargs = vars(args)
        kwargs.pop("command")
        kwargs.pop("func")
        executor = Replay(**kwargs)

        # We currently link all LLVM IR modules together
        # NOTE: Does this break with externals on CUDA?
        root_ir = executor.link_ir()
        if executor.ir is not None:
            try:
                root_ir = executor.load_ir(root_ir)
            except ValueError as e:
                print(f"mneme: error: {e}", file=sys.stderr)
                return 1
        # Check before open() loads the snapshots onto the device.
        jit.check_pass_pipeline(
            root_ir, executor.device_arch, executor.passes, executor.codegen_opt
        )

        with executor as Memory:
            if executor.noop_verifies:
                print(noop_verifies_warning(executor.record_id), file=sys.stderr)
            exp = executor.get_mneme_config(executor.passes)
            outcome = executor.execute(exp, root_ir.clone())
            if executor.output_ll is not None:
                if outcome.last_artifact is None:
                    print(
                        f"mneme: error: no stage built the kernel; "
                        f"{executor.output_ll} was not written",
                        file=sys.stderr,
                    )
                else:
                    with open(executor.output_ll, "w") as fd:
                        fd.write(str(outcome.last_artifact.ir_module))
            res = outcome.result
            out = {"Replay-config": exp.to_dict(), "Result": res.to_dict()}
            print(
                json.dumps(out, cls=MnemeEncoder, indent=2),
            )

        if res.failed:
            return 1
        verification = res.stages.get("verification")
        if (
            verification is None
            or verification.result is None
            or not verification.result.verified
        ):
            print(
                f"mneme: replay of record {executor.record_id} did not match "
                "the recording (verified: false)",
                file=sys.stderr,
            )
            return VERIFICATION_FAILED_EXIT_CODE
        return 0
