# Command-line interface

Mneme provides a unified command-line interface for recording, replaying,
and managing GPU kernel execution artifacts.

This page documents the available commands, their options, and expected
behavior. Each command is designed to be composable, scriptable, and
safe to use in automated workflows.

---

## CLI overview & conventions

### General form

All Mneme commands follow the form:

```bash
mneme <command> [options] [arguments]
```

Commands are subcommand-oriented (e.g., record, replay, clean)
and expose stable, explicit flags.

## mneme record

```bash
mneme record [options] -- <command> [args]
```
### Description
The mneme record command executes an application while recording GPU
kernel executions and the associated device memory state.

Recording is performed transparently by Mneme and does not require
modifying the application source code or runtime environment.
Each recorded kernel execution is stored as an independent replayable
artifact.

### Arguments

| Argument | Description                                                   |
| -------- | ------------------------------------------------------------- |
| `cmd`    | The executable to run, followed by its command-line arguments |


| Option                                  | Description                                                                                                               |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------            |
| `-rdb`, `--record-db-dir`               | Path to a **existing** directory where recorded artifacts (metadata, LLVM IR, and device memory snapshots) will be stored |
| `-mr`, `--per-kernel-max-recordings` | Maximum captures per kernel in default mode; explicit CLI values override `MNEME_MAX_RECORDINGS`, otherwise default 4. Ignored with a warning in scoped/config modes. |
| `-mri`, `--per-instance-max-recordings` | Maximum captures per launch configuration in default mode, counted toward `--per-kernel-max-recordings`; explicit CLI values override `MNEME_MAX_RECORDINGS_PER_INSTANCE`, otherwise default 1. Ignored with a warning in scoped/config modes. |
| `-sr`, `--per-kernel-skip-recordings` | Launches to skip per kernel in default mode; explicit CLI values override `MNEME_SKIP_RECORDINGS`, otherwise default 0. Ignored with a warning in scoped/config modes. |
| `--filter-mode` | `default` (default), `scoped`, or `config`. Selected from CLI flags, ignoring inherited mode variables. |
| `--filter-config` | YAML/JSON filter file; implies `config` when the mode is omitted. Required in config mode. |
| `--chunk-size` | Device memory mapped at once and shared by smaller allocations, e.g. `64MB` or `4GB`; default `4GB`. Sets `MNEME_CHUNK_SIZE`. See the notes below. |
| `--epilogue-format`                     | Store epilogue snapshots as `diff`, `bytes`, or `best`; defaults to `diff`                                                        |
| `-rr`, `--record-ranks`                 | Restrict recording to a comma-separated set of MPI ranks (e.g. `0`, `0,1,3`) or `all` for every rank. See *Multi-rank recording* below. |
| `--copy-source`                         | Copy the source file that defines each recorded kernel into the record directory and record its MD5 checksum         |
| `-h`, `--help`                          | Show help message and exit                                                                                                |

### Recording database

Each invocation of mneme record produces a recording database for every kernel executed by the `command`. The kernel databases are stored
under the directory specified by `--record-db-dir`.

The database contains:
- a JSON metadata file describing the recorded kernel(s),
- the associated LLVM IR used for replay, and
- device memory snapshots captured before and after kernel execution.

See [Usage → Artifacts](artifacts.md) for a detailed description of the database layout.

### Examples

1. Record a GPU application execution:
```bash
mneme record -rdb record-dir -- ./vecAdd 1024
```

2. Apply a recording filter (for example, `recording: {defaults: {max_records: 1}}`):
```bash
mneme record -rdb record-dir --filter-config filter.yaml -- ./vecAdd 1024
```

3. Record only on rank 0 of a 4-rank MPI run (this is also the default for distributed runs):

```bash
mneme record -rdb record-dir --record-ranks 0 -- mpirun -n 4 ./app
```

For application-directed selection, use
`mneme record --filter-mode scoped -- ./app`. See
[Selecting launches with scopes](record.md#selecting-launches-with-scopes)
for the C++ API, nesting rules, and interaction with existing controls.

### Multi-rank recording

For SPMD applications, every rank runs the same kernel code on different per-rank
data. Recording on every rank produces N copies of nominally-equivalent
snapshots and multiplies storage and runtime overhead by N. By default,
`mneme record` therefore restricts recording to rank 0 in distributed runs:

- **Single-process runs** (no rank environment variable detected): record as
  before.
- **Multi-rank runs** (rank detected via `FLUX_TASK_RANK`,
  `OMPI_COMM_WORLD_RANK`, `PMI_RANK`, `MPI_RANK`, `SLURM_PROCID`,
  `JSM_NAMESPACE_RANK`, `PMIX_RANK`, or `PBS_TASKNUM`): record on rank 0
  only.

To override the default, pass `--record-ranks`:

- `--record-ranks all` records on every rank (previous default behavior).
- `--record-ranks 0,2` records only on the listed ranks.

!!! warning "GPU-aware Cray MPICH on AMD APUs"
    On-node MPI messages from GPU buffers can crash with `SIGBUS` while
    recording. Set `MPICH_SMP_SINGLE_COPY_MODE=NONE` for the recorded run.
    See [Limitations](../limitations.md#4-gpu-aware-cray-mpich-on-amd-apus-needs-mpich_smp_single_copy_modenone).

### Notes

!!! note
    Mneme can save several instances of a kernel. Set `recording.defaults.max_records` in a filter file to limit the recorded launches of each kernel. By default each launch configuration is recorded once, even when its inputs change; set `max_records_per_instance` (or `-mri`) to record repeated launches of the same configuration.
    Launches that are skipped, not selected, or exceed the limit are still counted in the kernel's database, under `TotalLaunches` and the `Occurrences` of each recorded launch configuration.

!!! note
    Set the environment variable `MNEME_KERNEL_TIMING=profiler` to also record the GPU duration of the counted launches.
    See [Artifacts → Kernel timing](artifacts.md#kernel-timing).

!!! note
    Mneme no longer reserves a fixed virtual address space. It maps device memory on demand, in chunks at addresses it chooses. The `-vass` option is deprecated: it is still accepted, but ignored with a warning. Use `--chunk-size` instead.

!!! note
    Mneme packs allocations no larger than the chunk size into shared device mappings, since creating a mapping is slow. Larger allocations each get their own mapping. Set the chunk size with `--chunk-size` or the `MNEME_CHUNK_SIZE` environment variable, as bytes or with a suffix such as `64MB` or `4GB`. Suffixes `K`, `M`, `G` and `T` are powers of 2 and may be followed by `B` or `iB`, so `64M`, `64MB` and `64MiB` are all 64 MiB. It must be a multiple of 2 MiB, and the default is `4GB`. On CUDA, chunks are rounded up to a multiple of 32 MiB. If the device lacks memory for a full chunk, Mneme maps a smaller one.

!!! note
    `--record-ranks` is equivalent to setting the environment variable
    `MNEME_RECORD_RANKS` directly (e.g., when launching the recording
    library via `LD_PRELOAD` outside of `mneme record`). Omitting both the
    flag and the env var triggers the default policy (rank 0 only in
    distributed runs).

### Exit status

0 on successful recording non-zero if execution or recording fails

!!! tip "Tolerance-aware verification"
    Recording does not require modifying application source code.  However,
    if you want tolerance-aware verification during replay, you can
    annotate device pointers with `mneme::annotate()` before the kernel
    launches that will be recorded.  See
    [Usage → Verification](verification.md) for details.

## mneme export-tree

```bash
mneme export-tree record-db/
mneme export-tree record-db/ -o another-directory/
```

Export a shared reference tree for all kernels in a recording directory.
Enable source capture at build time with `add_mneme(target CAPTURE_SOURCE)`
or `mneme config cflags --capture-source`, then record the application.

Mneme reads the top-level `<static-hash>.json` databases and extracts the
source manifests from their LLVM bitcode. Run the command where the original
build paths are accessible. Only use trusted recordings, since manifests can
reference system headers and other files outside the project.

By default, Mneme creates `sources/` in the recording directory. Use `-o`
or `--output` to choose another location. The destination must be new.
For example, two kernels compiled from `/work/app/t.hip` share one copy
of the source and its headers.

```text
record-db/sources/
├── manifests/
│   ├── 123.json
│   └── 456.json
└── files/
    └── work/app/
        ├── t.hip
        └── a.h
```

Each manifest keeps its original paths. Mneme checks each loaded file's
size and SHA-256 before copying it. If every reference to a file is a
path-only probe (for example, from `__has_include`), Mneme copies its
current contents without verification. Export fails if a kernel lacks a
manifest, a file is missing, a loaded file has changed, or two manifests
disagree about a file's contents.

For parallel tuning, make a separate working copy for each experiment
before editing files.

To inspect the manifest without accessing the original sources, use Python.

```python
from mneme.recorded_execution import RecordedExecution

recording = RecordedExecution.from_json("record-db/123.json")
manifest = recording.source_manifest()  # None if capture was disabled
```

## mneme replay

```bash
mneme replay [options] <passes>
```

### Description

The `mneme replay` command replays a previously recorded GPU kernel
execution as an independent executable.

During replay, users may modify kernel launch parameters, enable or
disable specialization, adjust compiler optimization levels, and
experiment with alternative code-generation strategies.
Replay executes the kernel using the recorded device memory state and
verifies correctness against the original execution.
When the database contains exactly one recorded instance,
Mneme selects it automatically.
Databases with multiple instances require an explicit record ID.
Empty databases cannot be replayed.

### Arguments

| Argument | Description                                                                       |
| -------- | --------------------------------------------------------------------------------- |
| `passes` | Compilation pipeline used to compile and execute the kernel (e.g., `default<O3>`) |


### Required option

| Option                      | Description                                          |
| --------------------------- | ---------------------------------------------------- |
| `-rdb`, `--record-database` | Path to the Mneme JSON recording database file       |

### Record selection

Use `-record-id` or `-rid` to select a recorded kernel instance explicitly.
The option may be omitted when the database contains exactly one instance.

### Kernel launch configuration
When omitted, all values default to those recorded during execution.

| Option                   | Description                 |
| ------------------------ | --------------------------- |
| `--grid-dim-x`, `-gidx`  | Override `GridDim.x`        |
| `--grid-dim-y`, `-gidy`  | Override `GridDim.y`        |
| `--grid-dim-z`, `-gidz`  | Override `GridDim.z`        |
| `--block-dim-x`, `-bidx` | Override `BlockDim.x`       |
| `--block-dim-y`, `-bidy` | Override `BlockDim.y`       |
| `--block-dim-z`, `-bidz` | Override `BlockDim.z`       |
| `--shared-mem`, `-shem`  | Override shared memory size |

### Specialize Options

| Option                                                  | Description                                                           |
| ------------------------------------------------------- | --------------------------------------------------------------------- |
| `--specialize`, `--no-specialize`                       | Enable or disable argument specialization (default: disabled)         |
| `--specialize-dims`, `--no-specialize-dims`, `-sdims`   | Specialize `ThreadID.*`, `BlockDim.*`, and `GridDim.*` with constants |
| `--set-launch-bounds`, `--no-set-launch-bounds`, `-slb` | Enable or disable kernel launch bounds                                |
| `--max-threads`                                         | Set launch-bound `max_threads` to the provided value                  |
| `--min-threads-per-block`                               | Set launch-bound `min_blocks_per_sm`                                  |

### Code generation Options

| Option                    | Description                                                    |
| ------------------------- | -------------------------------------------------------------- |
| `--codegen-opt`, `-co`    | Backend optimization level used during machine code generation |
| `--output-ll`, `-ol`      | Store the generated LLVM IR to the specified file              |

### Execution Options

| Option                | Description                                                           |
| --------------------- | --------------------------------------------------------------------- |
| `--iterations`, `-it` | Number of iterations to execute the kernel for statistical evaluation |
| `--kernel-timing {on,off}` | Internal GPU timing (default: `on`); use `off` with an external profiler |


### Examples

1. Replay a recorded kernel with default settings

```bash
mneme replay \
  -rdb record-dir/15941914485064662553.json \
  "default<O3>"
```

2. Replay while overriding launch configuration

```bash
mneme replay \
  -rdb record-dir/15941914485064662553.json \
  -rid 16313427880266313990 \
  --block-dim-x 256 \
  --grid-dim-x 40000 \
  "default<O3>"
```

3. Replay with specialization and multiple iterations: 

```bash
mneme replay \
  -rdb record-dir/15941914485064662553.json \
  -rid 16313427880266313990 \
  --specialize \
  --iterations 10 \
  "default<O3>"
```

### Notes
!!! note
    When launch parameters are not explicitly provided, Mneme reuses the
    values recorded during the original execution.

!!! note
    Enabling specialization or modifying launch bounds may change kernel
    performance characteristics and should be validated carefully.

!!! tip "Replay verification"
    After execution, Mneme compares the resulting device memory state
    against the recorded epilogue snapshot.  By default this is a byte-exact
    check.  If buffers were annotated with `mneme::annotate()` before
    recording, Mneme uses the stored tolerance metadata instead.  See
    [Usage → Verification](verification.md) for the full semantics.

### Exit status

| Code  | Meaning                                                                       |
| ----- | ----------------------------------------------------------------------------- |
| 0     | The replay ran and matched the recording (`"verified": true`)                 |
| 3     | The replay ran but did not match the recording (`"verified": false`)          |
| other | The replay could not run, for example because of invalid arguments or a crash |

With exit status 3, Mneme still prints the replay result
and writes a one-line message to standard error.

## mneme config

```bash
mneme config <key>
```

### Description

The mneme config command queries build and toolchain configuration
information required to compile and link applications against Mneme.

This command is primarily intended to be used from build systems
(e.g., CMake) and scripts to ensure consistent compiler and library
configuration.

### Arguments

| Key          | Description                                                   |
| ------------ | ------------------------------------------------------------- |
| `cc`         | C compiler to be used when building Mneme-instrumented code   |
| `cxx`        | C++ compiler to be used when building Mneme-instrumented code |
| `prefix`     | Installation prefix of the Mneme package                      |
| `libdir`     | Directory containing Mneme libraries                          |
| `includedir` | Directory containing Mneme headers                            |
| `cmakedir`   | Directory containing Mneme CMake configuration files          |
| `cflags`     | Compiler flags required to build against Mneme                |
| `ldflags`    | Linker flags required to link against Mneme                   |

| Option         | Description                |
| -------------- | -------------------------- |
| `-h`, `--help` | Show help message and exit |

### Examples

1. Query the C compiler used by Mneme:
```bash
mneme config cc
```

2. Query the C++ compiler:

```
mneme config cxx
```

3. Obtain the CMake configuration directory for use in a build system:
```bash
mneme config cmakedir
```


4. Use Mneme-provided compilers in a CMake invocation:

```bash
cmake -DCMAKE_C_COMPILER=$(mneme config cc) \
      -DCMAKE_CXX_COMPILER=$(mneme config cxx) \
      -DCMAKE_PREFIX_PATH=$(mneme config cmakedir) \
      ..
```

### Notes

!!! note
    The values returned by mneme config are guaranteed to be consistent
    with the Mneme installation and should be preferred over manually
    specifying compiler paths or flags.

!!! note
    This command performs no side effects and may be safely invoked
    multiple times from scripts or build systems.

### Exit status

0 on successful replay non-zero if replay or compilation fails


## mneme clean

```bash
mneme clean <record_database> [record_database ...]
```

### Description

The mneme clean command removes recorded artifacts associated with one
or more Mneme recording databases.

This command is intended to help users reclaim disk space by deleting
device memory snapshots and auxiliary files that are no longer needed
after experimentation or tuning.

### Arguments
| Argument          | Description                                                    |
| ----------------- | -------------------------------------------------------------- |
| `record_database` | One or more Mneme recording database files (`*.json`) to clean |

### Options

| Option         | Description                |
| -------------- | -------------------------- |
| `-h`, `--help` | Show help message and exit |

### Behavior

For each provided recording database, `mneme clean`:
1. identifies associated recorded artifacts (e.g., memory snapshots and IR files), and
2. removes those artifacts from disk.

The recording database file itself will be removed.

### Examples

1. Clean a single recording database:
```bash
mneme clean record-example-dir/15941914485064662553.json
```

2. Clean multiple recording databases at once:
```bash
mneme clean record-example-dir/*.json
```

### Notes

!!! note
    This operation is destructive. Removed artifacts cannot be recovered
    once deleted.

!!! note
    The mneme clean command does not require access to the original
    executable or compiler toolchain.

### Exit status
0 on successful cleanup non-zero if one or more databases cannot be processed


## mneme move

```bash
mneme move <record_database> [record_database ...]
```

### Description

The `mneme move` command relocates one or more Mneme recording databases
and their associated artifacts to a new destination.

This command is useful for reorganizing recordings, migrating data to
different storage locations, or consolidating multiple recordings into
a common directory.

### Arguments

| Argument          | Description                                                                               |
| ----------------- | ----------------------------------------------------------------------------------------- |
| `record_database` | Source paths of Mneme recording database files (`*.json`), followed by a destination path |

The final argument specifies the destination directory to which the
recording databases and all associated artifacts will be moved.

### Options

| Option         | Description                |
| -------------- | -------------------------- |
| `-h`, `--help` | Show help message and exit |


### Behavior

For each provided recording database, mneme move:

relocates the JSON recording database file, and

moves all associated artifacts (e.g., memory snapshots and LLVM IR files)
to the specified destination.

Internal references within the recording database are updated to reflect
the new location.

### Examples

Move a single recording database to a new directory:

```bash
mneme move record-example-dir/15941914485064662553.json archive/
```

Move multiple recording databases to a common destination:

```bash
mneme move record-example-dir/*.json archive/
```

### Notes

!!! note
    The destination path must exist and be writable.

!!! note
    The move operation preserves the internal consistency of the
    recording database and does not require re-recording.

### Exit status

0 on successful move non-zero if one or more databases cannot be moved


## mneme copy

```bash
mneme copy <record_database> [record_database ...]
```

### Description

The mneme copy command creates copies of one or more Mneme recording
databases and their associated artifacts at a specified destination.

This command is useful for archiving recordings, creating backups, or
duplicating datasets for experimentation without modifying the original
recordings.

### Arguments

| Argument          | Description                                                                               |
| ----------------- | ----------------------------------------------------------------------------------------- |
| `record_database` | Source paths of Mneme recording database files (`*.json`), followed by a destination path |

The final argument specifies the destination directory to which the
recording databases and all associated artifacts will be copied.

### Options

| Option         | Description                |
| -------------- | -------------------------- |
| `-h`, `--help` | Show help message and exit |

### Behavior

For each provided recording database, mneme copy:
1. copies the JSON recording database file, and
2. duplicates all associated artifacts (e.g., device memory snapshots and LLVM IR files)
into the destination directory.

The original recording databases and artifacts remain unchanged.


### Examples

1. Copy a single recording database to a new directory:

```bash
mneme copy record-example-dir/15941914485064662553.json backup/
```

2. Copy multiple recording databases at once:

```bash
mneme copy record-example-dir/*.json backup/
```

### Notes

!!! note
    The destination path must exist and be writable.

!!! note
    Unlike mneme move, the mneme copy command leaves the original
    recording databases and artifacts intact.
