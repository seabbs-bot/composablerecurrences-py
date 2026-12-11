# composablerecurrences

<!-- badges: start -->
[![CI](https://github.com/seabbs-bot/composablerecurrences-py/actions/workflows/ci.yaml/badge.svg)](https://github.com/seabbs-bot/composablerecurrences-py/actions/workflows/ci.yaml)
[![Docs](https://github.com/seabbs-bot/composablerecurrences-py/actions/workflows/docs.yaml/badge.svg)](https://seabbs-bot.github.io/composablerecurrences-py/)
[![R package](https://img.shields.io/badge/R-composablerecurrences-1f6feb)](https://seabbs-bot.github.io/composablerecurrences/)
<!-- badges: end -->

<img src="https://raw.githubusercontent.com/seabbs-bot/composablerecurrences-py/main/docs/assets/logo.svg" align="right" width="120" alt="composablerecurrences logo" />

`composablerecurrences` provides Python bindings to the compiled `libcomposablerecurrences` C ABI together with a C99 buffer-protocol SMC and SMC2 engine.
On first call the loader downloads and verifies the prebuilt shared library from GitHub Releases (`clib-v0.1.0`) so no Julia runtime or extra setup step is required.

Documentation site: [https://seabbs-bot.github.io/composablerecurrences-py/](https://seabbs-bot.github.io/composablerecurrences-py/)

## Installation

```bash
uv add composablerecurrences
```

For local development with `uv`:

```bash
uv sync --all-groups
uv run pytest
```

## Quick example

```python
import numpy as np
import composablerecurrences as cr

gi = np.array([0.2, 0.45, 0.25, 0.10])
delay = np.array([0.15, 0.35, 0.30, 0.20])
mix = cr.mixing_matrix(2, "assortative", epsilon=0.1)

rt = np.vstack([np.linspace(1.5, 0.9, 28), np.linspace(1.25, 0.95, 28)])
seed = cr.growth(gi, r0=rt[:, 0], coupling=mix, initial_infections=40.0)["history"]
inf = cr.recurrence_simple(gi, rt, history=seed, coupling=mix)
cases = np.random.default_rng(1).poisson(
    np.vstack([cr.convolve(inf[s], delay) for s in range(2)])
)

fit = cr.smc(
    cases[:, :20],
    gi=gi,
    delay=delay,
    n_particles=256,
    mixing=mix,
    r0=[1.5, 1.25],
    history=seed,
)
fit = fit.update(cases[:, 20:])
```

![Real-time two-stratum SMC2 nowcast preview](docs/assets/smc-preview.png)

## Real-time SMC2 and online updates

![Real-time SMC2 evolution across incoming case horizons](docs/assets/realtime-smc2.gif)
