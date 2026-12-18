# Verification

After a replay, Mneme compares the device memory the kernel left behind
with the recorded epilogue snapshot.
By default the comparison is byte-exact,
which fails on harmless floating-point rounding differences
after a recompilation or a launch-parameter change.

**Annotations** say what "correct enough" means for a buffer:
its data type, an error threshold, and how errors are aggregated.
You attach them at record time,
and every later replay of that recording uses them.

---

## Annotating a buffer

Include `mneme/MnemeAnnotation.hpp`.
Targets created with `add_mneme(my_target)` link the annotation runtime
(`mnemert`) automatically.

```cpp
#include "mneme/MnemeAnnotation.hpp"

double *d_out = nullptr;
cudaMalloc(&d_out, N * sizeof(double));

mneme::annotate(d_out, mneme::Metadata{
    .threshold      = 1e-6,
    .threshold_kind = mneme::ThresholdKind::Relative,
    .norm           = mneme::Norm::Linf,
    .tag            = std::string("output_vector"),
});

my_kernel<<<grid, block>>>(d_out, ...);
```

Annotate before the kernel launch the annotation should affect.
The pointer must be the start of a device allocation;
recording aborts otherwise.
For a typed pointer such as `double *`, `builtin` is set from the pointer type;
for a `void *`, set `builtin` yourself.

To use different tolerances for different launches of the same kernel,
annotate again between them:

```cpp
mneme::annotate(d_out, mneme::Metadata{.threshold = 0.01,
                                       .threshold_kind = mneme::ThresholdKind::Relative,
                                       .norm = mneme::Norm::Linf});
vecAdd<<<4, 128>>>(d_in, d_out, N);

mneme::annotate(d_out, mneme::Metadata{.threshold = 0.005,
                                       .threshold_kind = mneme::ThresholdKind::Relative,
                                       .norm = mneme::Norm::Linf});
vecAdd<<<8, 64>>>(d_in, d_out, N);
```

Record and replay as usual.
The verification stage of the replay result reports `"verified": true`
when every buffer passes its comparison.
Buffers without annotations are compared byte for byte.

---

## Metadata fields

### `builtin`

The element type of the buffer.

| Value  | C++ type     |
| ------ | ------------ |
| `U8`   | `uint8_t`    |
| `I8`   | `int8_t`     |
| `U16`  | `uint16_t`   |
| `I16`  | `int16_t`    |
| `U32`  | `uint32_t`   |
| `I32`  | `int32_t`    |
| `U64`  | `uint64_t`   |
| `I64`  | `int64_t`    |
| `F16`  | `__half`     |
| `F32`  | `float`      |
| `F64`  | `double`     |

### `threshold` and `threshold_kind`

`threshold` is the largest acceptable error, a non-negative `double`.
`threshold_kind` sets how the error between the replayed value *r*
and the recorded value *e* is computed:

| Value      | Error                                         |
| ---------- | --------------------------------------------- |
| `Absolute` | $\lvert r - e \rvert$                         |
| `Relative` | $\frac{\lvert r - e \rvert}{\lvert e \rvert}$ |

### `norm`

How the per-element errors are combined before comparing with `threshold`:

| Value  | Passes when |
| ------ | ----------- |
| `None` | every element's error is at most `threshold` |
| `L1`   | $\sum_i \text{err}(i) \leq \text{threshold}$ |
| `L2`   | $\sqrt{\sum_i \text{err}(i)^2} \leq \text{threshold}$ |
| `Linf` | $\max_i \text{err}(i) \leq \text{threshold}$ |

For `F16`, `F32` and `F64`, two NaNs match,
and two infinities match when their signs agree;
any other NaN or infinity fails the comparison.

### `tag`

Setting `.tag` names the annotated pointer or span just like `mneme::name`.
Changing tolerances later leaves the named array intact.

**Compatibility change.** Tags now follow the naming rules below.
Older snapshots retain their tags as verification labels only.

## Naming arrays

Use `mneme::name` to name a whole allocation or a contiguous span
without changing verification settings.

```cpp
mneme::name(d_out, "output_vector");
mneme::name(mneme::Span(d_workspace, N), "density");
mneme::name(mneme::Span(d_workspace + N, N), "pressure");
```

Use `mneme::MDSpan` with `name` or `annotate` for contiguous row-major arrays.
Pass the fastest-varying dimension last.
During recording, `name` and `annotate` reject zero or negative dimensions
and byte sizes that overflow.
The entire array must fit in one allocation.

```cpp
mneme::annotate(mneme::MDSpan(d_T, Nz, Ny, Nx),
                {.threshold = 1e-6, .tag = "temperature"});
```

Use `mneme::named` to set a tolerance without the original pointer.

```cpp
mneme::annotate(mneme::named("pressure"), {.threshold = 1e-6});
```

This checks just the named span using its registered element type.
During recording, an unknown name or a conflicting `.tag` raises `std::invalid_argument`.

Names must be nonempty and unique within a snapshot.
Named arrays must have a supported element type and cannot overlap.
You can repeat a name for the same address, type, and shape.

Mneme releases names when it sees the allocation freed.
To reuse a name sooner, call `mneme::unname("density")` before naming another array.
Earlier snapshots and verification settings stay unchanged.

## Inspecting named arrays in Python

Read the recorded values without replaying a kernel or initializing a GPU.

```python
from mneme.recorded_execution import RecordedExecution

db = RecordedExecution.from_json("recording.json")

for recording in db.values():
    before = recording.prologue["density"]
    after = recording.epilogue["density"]
    delta = after - before
    print(delta.shape, abs(delta).max())
```

Each direct lookup loads the full snapshot into host memory,
copies the requested array and releases the snapshot.
To read several arrays from the same snapshot, use `with` to load it once.

```python
for recording in db.values():
    with recording.prologue.arrays as arrays:
        density = arrays["density"]
        pressure = arrays["pressure"]

    # The snapshot has been released. Both read-only NumPy copies are still valid.
    print(density.mean(), pressure.mean())
```

Mneme caches metadata after the first load.
Missing names raise `KeyError`.
The native reader can abort the process on corrupt or unsupported snapshots
or when a differential snapshot does not match its base.

## Checking whether recording is enabled

Include `mneme/MnemeRuntime.hpp` to call `mneme::recording_enabled()`.
It returns true when the recorder is loaded and
the current rank is enabled. Filters, sampling and scopes can still skip a launch.

---

## Annotating part of an allocation

To annotate an interior pointer into a larger allocation,
or to give the fields of one allocation different tolerances,
pass the region as a `mneme::Span` of `count` elements.
The span sets `builtin` from its element type:

```cpp
double *d_field = base + offset;

mneme::annotate(mneme::Span(d_field, count), mneme::Metadata{
    .threshold      = 1e-12,
    .threshold_kind = mneme::ThresholdKind::Relative,
    .norm           = mneme::Norm::L2,
});
```

- A `mneme::Span` can also be built from a C array
  or from anything with `data()` and `size()`, such as `std::vector`.
- Where annotations overlap, the later one wins,
  so annotate the whole allocation first and its regions after it.
- Each region is checked on its own, with its own norm.
- The region must lie inside the allocation,
  and it cannot start or end inside an element of an earlier annotation.
  Recording aborts otherwise.
- An element type with no `builtin` value is a compile error.
  For such data, pass the size in bytes instead,
  `mneme::annotate(ptr, nbytes, md)`, and set `builtin` yourself.
