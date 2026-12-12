# Benchmarks

`composablerecurrences` calls the compiled trimmed-Julia `libcomposablerecurrences` library through a thin CPython Buffer Protocol extension (`_smc`) with the GIL released and `ctypes` for general pipeline descriptors.

![Benchmark comparison against NumPy, SciPy, and Python loops](assets/benchmarks.png)

## Convolution and sequential renewal timings

Measurements below report minimum wall-clock times in milliseconds on Apple Silicon (`CPython 3.12`).

| Task | `composablerecurrences` | `numpy.convolve` | `scipy.signal.convolve` | Pure Python loop |
| --- | ---: | ---: | ---: | ---: |
| Delay convolution (`T = 120`) | 0.0018 ms | 0.0006 ms | 0.0040 ms | 0.0655 ms |
| Delay convolution (`T = 1,000`) | 0.0042 ms | 0.0011 ms | 0.0049 ms | 0.5999 ms |
| Delay convolution (`T = 10,000`) | 0.0213 ms | 0.0063 ms | 0.0109 ms | 6.3253 ms |
| Renewal recurrence (`T = 120`) | 0.0015 ms | N/A | N/A | 0.0619 ms |
| Renewal recurrence (`T = 1,000`) | 0.0049 ms | N/A | N/A | 0.5734 ms |
| Renewal recurrence (`T = 10,000`) | 0.0311 ms | N/A | N/A | 6.3516 ms |

At `T = 10,000`, the compiled recurrence engine runs more than 200 times faster than an explicit Python loop because sequential renewal dependencies cannot be vectorised in NumPy.
While `numpy.convolve` is faster for simple 1D time-invariant kernels, `cr.convolve` supports multi-strata arrays, time-varying kernels, exact adjoint transposes, preallocated `out=` buffers, and partial reporting triangles.

## Particle filtering and online updates

| Inference workflow (2 coupled strata) | Best wall time |
| --- | ---: |
| `cr.smc` (`28` days, `256` particles) | 3.55 ms |
| `fit.update` (`1` new day, `256` particles) | 0.18 ms |
| `cr.smc2` (`28`-day triangle, `24 x 120` adaptive particles, `50` nowcasts) | 328.99 ms |

<details>
<summary>Click to expand for benchmark script instructions</summary>

Reproduce all timings locally with:

```bash
uv run python scripts/generate_docs_assets.py
```

Raw timings are written to `docs/assets/benchmarks.json`.

</details>
