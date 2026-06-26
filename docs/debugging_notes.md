# Debugging notes

Documenting two real bugs caught during development, both surfaced by the
test suite rather than by visual inspection of training curves -- which is
the whole point of having gradient checks and integration tests for a
from-scratch implementation.

## Bug 1: cross-module RNG state leakage in tests

**Symptom:** `test_full_model_end_to_end_gradients` failed with a relative
gradient error of ~0.07 (tolerance was `1e-5`) -- but only when run as part
of the full suite. Running the same test function alone, in a fresh
process, passed with error ~1e-9.

**Root cause:** Both test files called `np.random.seed(...)` once, at
*import* time (module-level code), rather than at the start of each test
function. `pytest` imports all test modules before running any tests, so
by the time a given test function actually executed, the global NumPy RNG
state had already been advanced by random draws from *other* tests that
ran earlier in the session -- the seed call had long since been
"used up." The test was silently comparing two different random problem
instances against each other in spirit (different weight initializations
implicitly), even though both branches used the same nominal seed value.

**Fix:** move the `np.random.seed(...)` call into an `autouse` pytest
fixture that runs before *every* test function, not at module import time.
See `tests/test_gradients.py` and `tests/test_model.py`.

**Why this matters beyond just fixing the test:** this is a generally
under-appreciated source of flaky tests in any ML codebase that mixes
`pytest` with global random state (NumPy, Python's `random`, even
framework-level seeding). The fix generalizes: seed inside the test, not
at import time.

## Bug 2: optimizer state keyed by `id(layer)` breaks across pickling

**Symptom:** Resuming training from a checkpoint crashed with
`KeyError: <some large integer>` inside `Adam.step()`.

**Root cause:** The optimizer's momentum/variance buffers (`self.m`,
`self.v` in `Adam`) were stored in dictionaries keyed by `id(layer)` --
Python's built-in `id()`, which returns a CPython object's memory address.
That's a fine within-process key, but:
- it is **not** preserved across `pickle.dump` / `pickle.load`, because
  unpickling allocates new objects at new memory addresses;
- it is **not** stable across separate process invocations (e.g. resuming
  training in a new `python train.py` call), for the same reason.

So the checkpoint saved `self.m`/`self.v` with keys from the *original*
process's address space, and after unpickling in a new process, the
(newly-reconstructed) layer objects had different `id()` values that never
matched those old keys.

**Fix:** key optimizer state by the layer's *index* in the parameter list
instead (`numpy_cnn/optimizers.py`). Index is stable as long as the same
layers are passed to the optimizer in the same order on reconstruction,
which always holds here since both the model and the optimizer iterate
layers in construction order.

**Why this matters beyond just fixing the bug:** `id()`-as-dict-key is a
classic latent bug -- it works perfectly in the *exact* scenario you first
write and test (single process, no serialization), and only breaks once
you add a feature (checkpointing) that the original code was never
exercised against. It's a good reminder that "the tests passed" only
proves what the tests actually exercised; checkpoint/resume needed its own
explicit test, which is why the resumable training run in this repo is a
useful end-to-end check in its own right, not just a convenience feature.
