# Benchmarks

`composablerecurrences` calls compiled Julia/C99 routines and a custom C99 particle filter (`_smc`) through `ctypes` and the CPython Buffer Protocol.

![Benchmark comparison against NumPy, SciPy, and Python loops](assets/benchmarks.png)

## Convolution and sequential renewal timings

Measurements below report minimum wall-clock times in milliseconds on Apple Silicon (`CPython 3.12`).

| Task | `composablerecurrences` | `numpy.convolve` | `scipy.signal.convolve` | Pure Python loop |
| --- | ---: | ---: | ---: | ---: |
| Delay convolution (`T = 120`) | 0.0056 ms | 0.0006 ms | 0.0040 ms | 0.0682 ms |
| Delay convolution (`T = 1,000`) | 0.0081 ms | 0.0011 ms | 0.0046 ms | 0.6078 ms |
| Delay convolution (`T = 10,000`) | 0.0260 ms | 0.0062 ms | 0.0115 ms | 6.8224 ms |
| Renewal recurrence (`T = 120`) | 0.0055 ms | N/A | N/A | 0.0621 ms |
| Renewal recurrence (`T = 1,000`) | 0.0097 ms | N/A | N/A | 0.6039 ms |
| Renewal recurrence (`T = 10,000`) | 0.0388 ms | N/A | N/A | 6.5388 ms |

At `T = 10,000`, the C recurrence engine runs more than 160 times faster than an explicit Python loop because sequential renewal dependencies cannot be vectorised in NumPy.
While `numpy.convolve` is faster for simple 1D time-invariant kernels, `cr.convolve` supports multi-strata arrays, time-varying kernels, exact adjoint transposes, and partial reporting triangles.

## Particle filtering and online updates

| Inference workflow (2 coupled strata) | Best wall time |
| --- | ---: |
| `cr.smc` (`28` days, `256` particles) | 3.45 ms |
| `fit.update` (`1` new day, `256` particles) | 0.16 ms |
| `cr.smc2` (`28`-day triangle, `24 x 120` adaptive particles, `50` nowcasts) | 680.99 ms |

<details>
<summary>Click to expand for benchmark script instructions</summary>

Reproduce all timings locally with:

```bash
uv run python scripts/generate_docs_assets.py
```

Raw timings are written to `docs/assets/benchmarks.json`.

</details>
