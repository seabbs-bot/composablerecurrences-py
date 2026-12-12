# composablerecurrences <a href="https://seabbs.github.io/composablerecurrences-py/"><img src="docs/assets/logo.png" align="right" height="139" alt="composablerecurrences Python website" /></a>

<!-- badges: start -->
[![CI](https://github.com/seabbs/composablerecurrences-py/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/seabbs/composablerecurrences-py/actions/workflows/ci.yaml)
[![Docs](https://github.com/seabbs/composablerecurrences-py/actions/workflows/docs.yaml/badge.svg?branch=main)](https://seabbs.github.io/composablerecurrences-py/)
[![R package](https://img.shields.io/badge/R-composablerecurrences-1f6feb)](https://seabbs.github.io/composablerecurrences/)
[![Julia package](https://img.shields.io/badge/Julia-ComposableRecurrences.jl-9558B2)](https://composablerecurrences.epiaware.org)
[![MIT license](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/seabbs/composablerecurrences-py/blob/main/LICENSE)
<!-- badges: end -->

Composable recurrences, reporting triangles, and real-time sequential Monte Carlo inference in Python.

## Why composablerecurrences?

- Many infectious disease models combine discrete-time recurrences, where each step depends on earlier values, with convolutions, where a delay spreads one series into another.
- Instead of writing custom loops for each variant, `composablerecurrences` provides composable operators for multi-strata mixing, susceptible depletion, vaccination and waning flows, and cohort or report-time delays.
- It computes right-truncated reporting triangles and runs a compiled sequential Monte Carlo taster (`smc()`, `smc2()`, and `update()`) for joint multi-location $R_t$ estimation, online updating, and real-time nowcasting.
- All operators call the prebuilt `libcomposablerecurrences` shared library compiled from [`ComposableRecurrences.jl`](https://composablerecurrences.epiaware.org) and cached automatically on first use, so no Julia installation is needed.
- For full flexibility, use [`ComposableRecurrences.jl`](https://composablerecurrences.epiaware.org) directly in Julia to write custom modifiers and couplings, differentiate models with automatic differentiation, run on GPUs or Reactant, and integrate with `Turing.jl` and [`EpiAware`](https://epiaware.org).
- A companion R package, [`composablerecurrences`](https://seabbs.github.io/composablerecurrences/), provides the same compiled operators and inference engine for R workflows.

## Installation

Install the package with `uv` or `pip`:

```bash
uv add composablerecurrences
# or
pip install composablerecurrences
```

Install the development version from GitHub:

```bash
uv add git+https://github.com/seabbs/composablerecurrences-py.git
# or
pip install git+https://github.com/seabbs/composablerecurrences-py.git
```

## Getting started

Consider an outbreak across three towns connected by travel.
Each town has a finite susceptible population, and a share of infections is reported after a delay.
The reproduction number falls linearly across all three towns between days 50 and 56:

$$
\begin{aligned}
v_{t,i} &= R_{t,i} \sum_{j=1}^{3} K_{ij} \sum_{l=1}^{L} g_l \, I_{t-l,j}, \\
I_{t,i} &= S_{t-1,i} \big(1 - e^{-v_{t,i} / N_i}\big), \qquad S_{t,i} = S_{t-1,i} \, e^{-v_{t,i} / N_i}, \\
C_{t,i} &= \rho \sum_{l=0}^{L_w - 1} w_l \, I_{t-l,i},
\end{aligned}
$$

where $I_{t,i}$ is daily infections in town $i$, $S_{t,i}$ is the remaining susceptible pool starting at $N_i$, and $C_{t,i}$ is expected reports with ascertainment $\rho = 0.4$.
Town A starts with 10 infections per day on each of the six days before day 1, and towns B and C start at zero.

<details>
<summary>Click to expand for spatial coupling and parameter setup</summary>

```python
import numpy as np
import composablerecurrences as cr

gi = np.array([0.05, 0.20, 0.30, 0.25, 0.12, 0.08])
delay = np.array([0.00, 0.10, 0.25, 0.30, 0.20, 0.10, 0.05])
pop = np.array([60_000.0, 25_000.0, 10_000.0])
dist = np.array(
    [
        [0.0, 20.0, 45.0],
        [20.0, 0.0, 30.0],
        [45.0, 30.0, 0.0],
    ]
)
grav = np.where(
    dist > 0.0, pop[None, :] / np.where(dist > 0.0, dist**2, 1.0), 0.0
)
K = 0.998 * np.eye(3) + 0.002 * grav / grav.sum(axis=1, keepdims=True)

days = np.arange(1, 76)
seed = np.array([[10.0] * 6, [0.0] * 6, [0.0] * 6])
rt = np.tile(1.8 - np.clip((days - 50.0) / 6.0, 0.0, 1.0), (3, 1))
```

</details>

```python
sim = cr.recurrence_depletion(
    gi, rt, population=pop, history=seed, coupling=K
)
reports = cr.convolve(sim["values"], delay, gain=0.4, history=seed)
```

<details>
<summary>Click to expand for plot code</summary>

```python
import matplotlib.pyplot as plt

towns = ["Town A", "Town B", "Town C"]
fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), dpi=160, sharex=True)
for idx, ax in enumerate(axes):
    ax.plot(days, sim["values"][idx], lw=2.0, label="Infections")
    ax.plot(days, reports[idx], ls="--", lw=2.0, label="Reports")
    ax.axvline(50, color="grey", ls=":", lw=1.1)
    ax.axvline(56, color="grey", ls=":", lw=1.1)
    ax.set_title(towns[idx])
axes[1].set_xlabel("Day")
axes[0].set_ylabel("Daily count")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
```

</details>

![Daily infections and delayed reports across three coupled towns with an intervention between days 50 and 56.](docs/assets/three-towns.png)

Given right-truncated reporting-triangle observations up to an assessment day, `smc()` jointly filters latent $R_{t,i}$ and nowcasts unreported delayed cases.

<details>
<summary>Click to expand for reporting-triangle simulation</summary>

```python
rng = np.random.default_rng(42)
exp_full = cr.contributions(
    sim["values"][:, :40],
    delay,
    gain=0.4,
    history=seed,
    stop=46,
    indexing="primary",
)
nb_p = 15.0 / (15.0 + np.maximum(exp_full, 1e-12))
obs_full = np.where(
    exp_full > 0.0, rng.negative_binomial(15.0, nb_p), 0
).astype(np.float64)
obs_tri = cr.table_contributions(obs_full, stop=40)
lag_idx = np.arange(delay.size)[:, None]
day_idx = np.arange(40)[None, :]
obs_tri[:, day_idx + lag_idx >= 40] = np.nan
```

</details>

```python
fit = cr.smc(
    obs_tri,
    gi=gi,
    delay=delay,
    obs_type="triangle",
    n_particles=300,
    mixing=K,
    population=pop,
    ascertainment=0.4,
    sigma_local=0.08,
    r0=[1.8, 1.8, 1.8],
    history=seed,
    nowcast_draws=80,
    seed=42,
)
```

<details>
<summary>Click to expand for plot code</summary>

```python
summ = fit.summary()
days_40 = np.arange(1, 41)
rt_a = summ["rt"][:, 0, :]
nc_a = summ["nowcast"][:, 0, :]

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=160)
ax_l.fill_between(days_40, rt_a[0], rt_a[4], alpha=0.20)
ax_l.plot(days_40, rt_a[2], lw=2.0, label="Posterior (90% CrI)")
ax_l.plot(days_40, rt[0, :40], ls="--", lw=1.9, label="True R_t")
ax_l.set_title("Town A: filtered R_t")
ax_l.set_xlabel("Day")
ax_l.set_ylabel("R_t")
ax_l.legend(frameon=False)

ax_r.fill_between(days_40, nc_a[0], nc_a[4], alpha=0.20)
ax_r.plot(days_40, nc_a[2], lw=2.0, label="Nowcast (90% CrI)")
ax_r.plot(days_40, exp_full[0].sum(axis=0), lw=1.9, label="Expected")
ax_r.plot(days_40, np.nansum(obs_tri[0], axis=0), "o", mfc="none", label="Truncated")
ax_r.set_title("Town A: day-40 nowcast")
ax_r.set_xlabel("Onset day")
ax_r.set_ylabel("Cases by onset")
ax_r.legend(frameon=False)
fig.tight_layout()
```

</details>

![Posterior Town A reproduction number and right-truncated nowcast at day 40.](docs/assets/smc-preview.png)

## Real-time nowcasting and SMC2 taster

The package includes a lightweight C-level sequential Monte Carlo taster (`smc()`, `smc2()`, and `update()`) built directly on its recurrence and reporting-triangle operators.
Dedicated stand-alone SMC2 tooling belongs in a separate inference package, while this taster demonstrates fast online filtering and adaptive hyperparameter estimation inside `composablerecurrences`.
It uses Negative Binomial observations (`dispersion > 0`), supports delay chains, AR($p$), day-of-week effects, and case right-truncation, and updates both latent $R_t$ and nowcasts as new reporting horizons arrive.

![Real-time Negative Binomial SMC2 nowcasts and Rt estimates across reporting horizons](docs/assets/realtime-smc2.gif)

## Where to learn more

- [Getting started](https://seabbs.github.io/composablerecurrences-py/getting-started/) compares naive partial-case filtering against right-truncated `smc2()` nowcasting and `update()`.
- [Modifiers and pipelines](https://seabbs.github.io/composablerecurrences-py/modifiers/) adds multi-pool vaccination, waning immunity, behavioural feedback, and post-draw movement modifiers.
- [Reporting triangles](https://seabbs.github.io/composablerecurrences-py/reporting-triangles/) covers onset-by-delay reporting triangles, right truncation, cohort-varying delays, and transposed convolutions.
- [Real-time SMC2](https://seabbs.github.io/composablerecurrences-py/realtime-smc/) demonstrates multi-location $R_t$ filtering, right-truncated reporting-triangle nowcasting, online updates with `update()`, and hyperparameter estimation with `smc2()`.
- [Benchmarks](https://seabbs.github.io/composablerecurrences-py/benchmarks/) benchmarks `composablerecurrences` operators against NumPy, SciPy, and pure Python loops.
- [API reference](https://seabbs.github.io/composablerecurrences-py/reference/) documents all public functions, dataclasses, and modifier stages.

## Contributing

Contributions and issue reports are welcome via [GitHub Issues](https://github.com/seabbs/composablerecurrences-py/issues) following the [epinowcast contributing guide](https://github.com/epinowcast/.github/blob/main/CONTRIBUTING.md) and [code of conduct](https://github.com/epinowcast/.github/blob/main/CODE_OF_CONDUCT.md).
