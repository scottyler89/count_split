# Changelog

All notable changes to this project are documented here.

## 1.0.1 — 2026-07-31

- Fix current Ruff lint findings discovered by the first GitHub CI run.
- Pin the CI lint tool and update official GitHub Actions to Node.js 24
  runtimes.

## 1.0.0 — 2026-07-31

- Move the canonical source repository to GitHub and add automated CI and
  trusted PyPI release workflows.

### Correctness

- Replace sequential multi-splitting with simultaneous categorical allocation
  using one uniform random value per observed molecule.
- Fix the odd/even rounding rule that biased small count entries.
- Guarantee element-wise conservation and validate it after every allocation.
- Normalize arbitrary nonnegative fold weights without mutating caller input.
- Add explicit, reproducible seeds while retaining the legacy Numba RNG bridge.

### Performance and scale

- Compile molecule allocation and re-collation with Numba.
- Allocate sparse matrices directly from canonical CSC nonzero data without
  densifying inputs.
- Process dense HDF5 matrices in column chunks with chunk-invariant seeded
  results.

### Validation and diagnostics

- Reject invalid count values and unsafe integer/seed ranges instead of
  silently truncating them.
- Add regression coverage for dense, CSR, CSC, sparse duplicate entries, empty
  matrices, zero-weight folds, thread-count determinism, legacy APIs, and HDF5.

### Compatibility notes

- Public function names and prior positional arguments remain available; the
  optional `seed` argument was appended.
- `multi_split` still returns a list, and sparse functions still return CSC.
- Integer matrix inputs preserve their dtype on output; sparse results no
  longer use the legacy `float32` dtype. Sparse duplicate coordinates are
  summed in safe `int64` scratch space and rejected if the canonicalized count
  exceeds the input dtype capacity. Legacy helper results use `int64` to
  prevent offset overflow.
- Fractional floating counts now raise an error rather than being truncated.
- Multi-fold results intentionally differ from pre-1.0 releases because the
  former sequential implementation did not honor requested final proportions.
