# Record

The `mneme record` command executes an application while transparently
capturing GPU kernel executions and the associated device memory state.
For full CLI details, see [CLI → mneme record](cli.md#mneme-record).

Recording does not require modifying application source code.  However,
if you want **tolerance-aware verification** during replay, you can
optionally annotate device pointers with comparison metadata before the
kernel launches that will be recorded.

## Selecting which launches are recorded

Mneme supports several ways to filter which kernel launches get recorded
and which do not.

_Scoped_ filtering uses a Mneme runtime API to enable/disable recording.
It is best used when application state determines which invocation
should be recorded.

```cpp
#include "mneme/MnemeRecordScope.hpp"

for (int iter = 0; iter < iterations; ++iter) {
    mneme::record_scope scope(iter == 5);
    advance_solution();  // All kernels submitted here are eligible at iteration 5.
}
```

Run the instrumented application with:

```bash
mneme record --filter-mode scoped -- ./app
```

The default mode, `default`, records normally and ignores scopes.
Invalid modes are rejected. Scoped mode records nothing without an enabled scope.

To select a particular kernel, pass its function instead:

```cpp
{
  mneme::record_scope scope(foo, iter == 5);
  foo<<<grid, block>>>(data);
  bar<<<grid, block>>>(data);  // This scope does not select bar.
}
foo<<<grid, block>>>(data); // This does not record, since `scope` is out-of-scope.
```

Kernel selectors use function addresses, not names. Template specializations
such as `foo<double>` are supported; overloaded functions require an explicit
function-pointer cast. Null pointers throw `std::invalid_argument`.
The **innermost matching scope** decides whether a launch is eligible for
recording. A scope without a kernel matches every kernel; a kernel-specific scope
matches only its selected kernel. Without a matching scope, the launch is not recorded.

```cpp
mneme::record_scope outer_scope(foo, false);
{
  mneme::record_scope inner_scope(foo, true);
  foo<<<grid, block>>>(data);  // recorded
}
foo<<<grid, block>>>(data);  // not recorded
```

Scopes cover host launch submission on the calling thread, including ordinary
helper calls. Worker threads need their own scopes. Scope entry and exit do
not synchronize the GPU. Memory allocated before a scope remains available
for recording. All kernels still execute whether or not they are recorded.

## Selecting launches with a configuration file

```bash
mneme record --filter-mode config --filter-config filter.yaml -- ./app
# Equivalent shorthand:
mneme record --filter-config filter.yaml -- ./app
```

Config mode ignores application scopes. It is an error to pass 
`--filter-config` if the mode is set to scope.
With neither `--filter-mode` nor `--filter-config`, the CLI selects `default`.

```yaml
recording:
  defaults:
    skip: 0
    every: 1
    max_records: 1
    ranks: [0, 2]              # or: all; [] disables all ranks
  kernel_overrides:
    - match:
        demangled_regex: "^foo\\("
      skip: 5
    - match:
        demangled_regex: "^bar\\("
      skip: 1
      every: 10
      max_records: 3
      max_records_per_instance: 3
```

`recording` is required, but all fields inside it are optional.
The built-in defaults are `skip: 0`, `every: 1`, `max_records: 4`, and
`max_records_per_instance: 1`.

`max_records` limits the recorded launches of a kernel.
`max_records_per_instance` limits the recorded launches of each launch
configuration (grid, block, and shared memory size). With the default of 1,
a configuration is recorded once and its later launches are only counted.
A larger value records later launches too, as selected by `skip` and `every`,
until either limit is reached. It must be at least 1; use `max_records: 0`
to disable recording. In the example above, `bar` records its
launches 2, 12, and 22 even when all use the same configuration.
Every recorded launch writes its own prologue and epilogue snapshots, so
storage grows with each one.
Mneme uses these by default, unless `defaults` overrides them or
the fields supplied by the **first matching override** change them.

### Default-mode CLI and environment controls

Default mode accepts some overrides from CLI and/or environment variables:

| CLI option | Environment variable | Default |
| --- | --- | --- |
| `-sr` / `--per-kernel-skip-recordings` | `MNEME_SKIP_RECORDINGS` | `0` |
| `-mr` / `--per-kernel-max-recordings` | `MNEME_MAX_RECORDINGS` | `4` |
| `-mri` / `--per-instance-max-recordings` | `MNEME_MAX_RECORDINGS_PER_INSTANCE` | `1` |
| — | `MNEME_RR_KERNELS` | All kernels |

They apply only in `--filter-mode default`. An explicit CLI count overrides its
environment variable, including explicit zero or four. The below example would
record the `foo` kernel, skip its first five invocations, and record a maximum
of two unique configurations of `foo`.

```bash
MNEME_RR_KERNELS='foo' mneme record -sr 5 -mr 2 -- ./app
```

In `scoped` and `config` modes, these count options and environment variables
are **ignored with a warning**.

## Annotating buffers for verification

By default, replay verification uses exact byte-wise comparison between
the replayed and recorded epilogue snapshots.  For kernels that produce
floating-point results, this is often too strict.

Mneme provides a lightweight C++ API — `mneme::annotate()` — that lets
you attach a data type, error threshold, aggregation norm, and an
optional tag to any device pointer.  The metadata is captured inside
the recorded snapshot and used automatically during every subsequent
replay.

```cpp
#include "mneme/MnemeAnnotation.hpp"

mneme::annotate(d_output, mneme::Metadata{
    .builtin        = mneme::BuiltinDType::F64,
    .threshold      = 1e-6,
    .threshold_kind = mneme::ThresholdKind::Relative,
    .norm           = mneme::Norm::Linf,
    .tag            = std::string("output_vector"),
});
```

For cases where the pointer you want to annotate is an interior pointer
into a larger allocation, use the sub-region annotation feature and
pass a `mneme::Span` over the elements of the logical field you want
Mneme to verify.  The span sets `builtin` from its element type:


```cpp
double* d_alias = base + offset;

mneme::annotate(mneme::Span(d_alias, count), mneme::Metadata{
    .threshold      = 1e-6,
    .threshold_kind = mneme::ThresholdKind::Relative,
    .norm           = mneme::Norm::Linf,
    .tag            = std::string("alias_region"),
});
```

Annotate **before** the kernel launch the annotation should affect.
To use different tolerances for different launches of the same kernel,
annotate again between them.
Where annotations overlap, the later one wins,
so annotate the whole allocation first and its sub-regions after it.

For the supported data types and threshold semantics,
see **[Usage → Verification](verification.md)**.
