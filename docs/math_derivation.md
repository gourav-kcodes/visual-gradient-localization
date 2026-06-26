# Math: deriving the Conv2D backward pass

This is the derivation behind `numpy_cnn/layers.py::Conv2D.backward()`, the
part of this project that's easiest to get subtly wrong. Writing it down
fully is also what made the gradient-check failures (see
`docs/debugging_notes.md`) easy to track down.

## Forward pass

For a single output channel `c_out`, single sample, ignoring padding/stride
bookkeeping for clarity:

```
out[c_out, i, j] = sum over c_in, di, dj of
                       W[c_out, c_in, di, dj] * x[c_in, i+di, j+dj]
                   + b[c_out]
```

This is just a sliding dot product between the filter and a patch of the
input. The `im2col` trick reframes it as a single matrix multiply: every
patch the filter slides over becomes one column of a matrix `col`, the
filter becomes one row of a reshaped weight matrix, and convolution becomes

```
out_flat = W_reshaped @ col + b
```

which is why `Conv2D.forward` is ~10 lines instead of four nested loops.

## Backward pass

We're given `dL/dout` (called `dout` in code) and need `dL/dW`, `dL/db`,
`dL/dx`.

**Bias gradient.** Each `b[c_out]` is added to every spatial position of
that output channel, for every sample, so by the multivariable chain rule
its gradient is just the sum over all the positions it touched:

```
dL/db[c_out] = sum over i, j, n of dout[n, c_out, i, j]
```

**Weight gradient.** `out = W_reshaped @ col`, a plain matrix product, so
the gradient w.r.t. the left matrix in `A @ B` is `dL/dA = dL/dout @ B^T`:

```
dW_reshaped = dout_reshaped @ col^T
```

reshaped back into `(C_out, C_in, KH, KW)`.

**Input gradient.** Symmetrically, the gradient w.r.t. the right matrix in
`A @ B` is `dL/dB = A^T @ dL/dout`:

```
dcol = W_reshaped^T @ dout_reshaped
```

`dcol` is a gradient *per patch-column*, but the same input pixel
contributes to multiple overlapping patches (whenever stride < kernel
size), so turning `dcol` back into a `dx` image isn't a plain reshape --
each pixel's gradient is the **sum** of its contributions across every
patch it appeared in. This scatter-add is exactly what `col2im` does; it's
the mirror image of `im2col`, using `np.add.at` instead of plain indexing.

This is the step that's easiest to implement wrong (e.g. silently
overwriting instead of accumulating at overlapping positions) -- and it's
exactly the kind of bug a gradient check catches immediately, but that
"the code runs and produces *some* numbers" would never reveal.

## MaxPool backward

Maxpool's forward keeps only the largest value in each window. Its
gradient is a **routing** operation, not a smooth function: the upstream
gradient flows entirely to whichever input position was the max, and is
exactly zero for every other position in that window (a position that
wasn't selected has zero effect on the output to first order, so it has
zero gradient -- this is the subgradient convention). `argmax` is recorded
at forward time and reused at backward time to do this routing, again via
`col2im`-style scatter-add since one input pixel can be the max of more
than one window when stride < pool size.

## BatchNorm backward

This one we derive in code rather than by hand, since the dependency of
the normalized output on the batch mean *and* variance of the same batch
creates several interacting terms. The implementation in
`layers.py::BatchNorm2D.backward` follows the standard closed-form
derivation (see Ioffe & Szegedy, 2015, appendix), and -- as with every
other layer -- its correctness here is established empirically by the
gradient-check test, not by trusting the algebra alone.
