# Getting started

`composablerecurrences` provides discrete-time epidemic recurrences, delay convolutions, reporting-triangle nowcasting, and sequential Monte Carlo (`smc` and `smc2`) backed by compiled C and trimmed Julia via [`ComposableRecurrences.jl`](https://composablerecurrences.epiaware.org).
Because the C loader caches prebuilt shared libraries automatically, calling the package requires no manual Julia installation.

In this guide we introduce the core concepts behind renewal and delay models.
We simulate a right-truncated two-stratum outbreak, fit both a naive partial-count filter and a triangle-aware `smc2` model, and compare both against the true trajectory before updating online with `update`.
Notice that `smc`, `smc2`, and `update` form a compiled trimmed-Julia sequential Monte Carlo taster, while dedicated stand-alone SMC2 tooling belongs in a separate inference package.

!!! tip "Full flexibility in Julia and companion R package"
    For custom Julia modifiers and couplings, automatic differentiation, GPU or Reactant execution, and `Turing.jl` or [`EpiAware`](https://epiaware.org) integration, see [`ComposableRecurrences.jl`](https://composablerecurrences.epiaware.org).
    A companion R package, [`composablerecurrences`](https://seabbs.github.io/composablerecurrences/), provides the same compiled operators and inference engine in R.

## Key concepts in real-time outbreak modelling

Real-time surveillance combines transmission across a generation interval (`gi`) with delayed reporting across a reporting delay (`delay`).
When assessing an outbreak on day $T$, recent infection days have only partially reported their cases, so naive daily totals drop artificially toward the present.

!!! note "Further background"
    For methodological background on delay distributions and right truncation, see the [Nowcasting and Forecasting Infectious Disease Dynamics](https://nfidd.github.io/nfidd/) course and the [`EpiAware` ecosystem](https://epiaware.org).
    For adaptive inner-particle scaling in `smc2`, see Chopin, Jacob, and Papaspiliopoulos (2013).

## Setup

Import NumPy alongside `composablerecurrences`.

```python
import numpy as np
import composablerecurrences as cr
```

## Simulating outbreak data

We simulate `28` days of a two-stratum outbreak where stratum `1` starts with $R_{1,1} = 1.55$ before easing to `0.85`, while stratum `2` starts at `1.25` and eases to `0.95`.
Both strata exchange `8%` of transmission through `mixing_matrix` over a `5`-day reporting delay.

```python
rng = np.random.default_rng(2026)
gi = np.array([0.15, 0.45, 0.25, 0.15])
delay = np.array([0.10, 0.30, 0.30, 0.20, 0.10])
n_days = 28
mix = cr.mixing_matrix(2, "assortative", epsilon=0.08)

days = np.arange(1, n_days + 1)
rt_true = np.vstack(
    [
        1.55 - 0.70 * np.clip((days - 12) / 7.0, 0.0, 1.0),
        1.25 - 0.30 * np.clip((days - 15) / 6.0, 0.0, 1.0),
    ]
)
```

<details>
<summary>Click to expand for simulation details</summary>

`growth` produces a matched exponential seed history, `recurrence_simple` projects daily infections, and `contributions` builds expected onset-by-delay counts before applying right truncation at day `28`.

```python
seed_hist = cr.growth(
    gi, r0=rt_true[:, 0], coupling=mix, initial_infections=45.0, n_history=4
)["history"]
inf_true = cr.recurrence_simple(gi, rt_true, history=seed_hist, coupling=mix)
tri_exp = np.stack(
    [
        cr.contributions(
            inf_true[s], delay, stop=n_days + delay.size - 1, indexing="primary"
        )
        for s in range(2)
    ],
    axis=0,
)
nb_p = 15.0 / (15.0 + np.maximum(tri_exp, 1e-12))
tri_full = np.where(
    tri_exp > 0.0, rng.negative_binomial(15.0, nb_p), 0
).astype(float)
tri_day28 = tri_full[:, :, :n_days].copy()
for lag in range(delay.size):
    for t in range(n_days):
        if t + lag >= n_days:
            tri_day28[:, lag, t] = np.nan

partial_cases = np.nansum(tri_day28, axis=1)
eventual_cases = np.sum(tri_full[:, :, :n_days], axis=1)
```

</details>

## Fitting models

### Fit a naive model on partial case counts

A naive fit passes incomplete daily totals to `smc` as if reporting were already complete on day `28`.

```python
fit_naive = cr.smc(
    partial_cases,
    gi=gi,
    delay=delay,
    obs_type="cases",
    n_particles=120,
    sigma_global=0.04,
    sigma_local=0.08,
    phi=0.96,
    mixing=mix,
    r0=[1.45, 1.25],
    history=seed_hist,
    nowcast_draws=0,
    seed=2026,
)
```

### Fit a model accounting for right truncation

Passing `tri_day28` with `obs_type="triangle"` lets `smc2` evaluate a Negative Binomial likelihood (`dispersion > 0`) strictly on reported entries.
It simultaneously estimates $\theta = (\sigma_{\text{global}}, \sigma_{\text{local}}, \phi, \text{dispersion})$, adapts inner particle counts up to `max_particles` when acceptance falls below `min_accept_rate`, and draws completed nowcasts.

```python
fit_tri = cr.smc2(
    tri_day28,
    gi=gi,
    delay=delay,
    obs_type="triangle",
    n_particles=120,
    max_particles=240,
    min_accept_rate=0.2,
    n_param_particles=24,
    n_rejuvenate=2,
    prior_lower=[0.01, 0.01, 0.90, 2.0],
    prior_upper=[0.08, 0.16, 1.00, 50.0],
    mixing=mix,
    r0=[1.45, 1.25],
    history=seed_hist,
    nowcast_draws=80,
    seed=2026,
)
print(fit_tri.summary()["theta_mean"])
```

## Comparing estimates against truth

![Naive partial-case SMC versus triangle-aware SMC2 against true R_t](assets/getting-started-compare.png)

The naive filter interprets unreported late onset counts as a sharp fall in transmission, while `smc2` preserves uncertainty near day `28` and recovers the true plateau.

<details>
<summary>Click to expand for plot code</summary>

```python
import matplotlib.pyplot as plt

rt_naive = fit_naive.summary()["rt"]
rt_tri = fit_tri.summary()["rt"]
fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.4), dpi=160, sharex=True)
for s in range(2):
    axes[0, s].bar(days, partial_cases[s], color="#CBD5E1", label="Observed by day 28")
    axes[0, s].plot(days, eventual_cases[s], color="#111111", ls="--", label="Eventual total")
    axes[1, s].fill_between(days, rt_naive[0, s], rt_naive[4, s], alpha=0.18)
    axes[1, s].plot(days, rt_naive[2, s], lw=2.0, label="Naive (partial cases)")
    axes[1, s].fill_between(days, rt_tri[0, s], rt_tri[4, s], alpha=0.22)
    axes[1, s].plot(days, rt_tri[2, s], lw=2.1, label="Triangle-aware SMC2")
    axes[1, s].plot(days, rt_true[s], color="#111111", ls="--", label="True R_t")
```

</details>

When sequential daily totals arrive, `fit.update` extends the terminal particle state without replaying earlier days.

```python
fit_part = cr.smc(
    partial_cases[:, :26],
    gi=gi,
    delay=delay,
    obs_type="cases",
    n_particles=120,
    sigma_global=0.04,
    sigma_local=0.08,
    phi=0.96,
    mixing=mix,
    r0=[1.45, 1.25],
    history=seed_hist,
    nowcast_draws=0,
    seed=2026,
)
fit_updated = fit_part.update(partial_cases[:, 26:])
```

## Learning more

- Compose multi-pool depletion, flows, and feedback in [Modifiers and pipelines](modifiers.md).
- Inspect delay matrices and truncation operators in [Reporting triangles](reporting-triangles.md).
- Explore animated daily updates in [Real-time SMC2](realtime-smc.md) and pure-Python speedups in [Benchmarks](benchmarks.md).
- For full model customisation, automatic differentiation, and GPU or Reactant execution, explore [`ComposableRecurrences.jl`](https://composablerecurrences.epiaware.org).
- For the companion R interface, see [`composablerecurrences` for R](https://seabbs.github.io/composablerecurrences/).
