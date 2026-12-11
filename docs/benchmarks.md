# Benchmarks

`composablerecurrences` calls compiled Julia/C99 routines and a custom C99 particle filter (`_smc`) through `ctypes` and the CPython Buffer Protocol.

![Benchmark comparison against NumPy, SciPy, and Python loops](assets/benchmarks.png)

## Convolution and sequential renewal timings

Measurements below report minimum wall-clock times in milliseconds on Apple Silicon (`CPython 3.12`).

| Task | `composablerecurrences` | `numpy.convolve` | `scipy.signal.convolve` | Pure Python loop |
| --- | ---: | ---: | ---: | ---: |
| Delay convolution (`T = 120`) | 0.0060 ms | 0.0007 ms | 0.0045 ms | 0.0764 ms |
| Delay convolution (`T = 1,000`) | 0.0090 ms | 0.0012 ms | 0.0050 ms | 0.6650 ms |
| Delay convolution (`T = 10,000`) | 0.0270 ms | 0.0068 ms | 0.0115 ms | 6.3206 ms |
| Renewal recurrence (`T = 120`) | 0.0056 ms | N/A | N/A | 0.0697 ms |
| Renewal recurrence (`T = 1,000`) | 0.0100 ms | N/A | N/A | 0.6053 ms |
| Renewal recurrence (`T = 10,000`) | 0.0385 ms | N/A | N/A | 6.6827 ms |

At `T = 10,000`, the C recurrence engine runs more than 170 times faster than an explicit Python loop because sequential renewal dependencies cannot be vectorised in NumPy.
While `numpy.convolve` is faster for simple 1D time-invariant kernels, `cr.convolve` supports multi-strata arrays, time-varying kernels, exact adjoint transposes, and partial reporting triangles.

## Particle filtering and online updates

| Inference workflow (2 coupled strata) | Best wall time |
| --- | ---: |
| `cr.smc` (`28` days, `256` particles) | 3.33 ms |
| `fit.update` (`1` new day, `256` particles) | 0.17 ms |
| `cr.smc2` (`28`-day triangle, `24 x 120` adaptive particles, `50` nowcasts) | 694.03 ms |

<details>
<summary>Click to expand for benchmark script instructions</summary>

Reproduce all timings locally with:

```bash
uv run python scripts/generate_docs_assets.py
```

Raw timings are written to `docs/assets/benchmarks.json`.

</details>
