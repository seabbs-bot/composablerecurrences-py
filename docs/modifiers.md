# Modifiers and pipelines

The general `recurrence` operator executes an ordered pipeline of compiled C modifiers at every time step without copying intermediate buffers back to Python.

!!! tip "Full flexibility in Julia and companion R package"
    `composablerecurrences` exposes the precompiled modifier stages from [`ComposableRecurrences.jl`](https://composablerecurrences.epiaware.org).
    Use [`ComposableRecurrences.jl`](https://composablerecurrences.epiaware.org) directly in Julia to write custom modifiers and couplings, differentiate through pipelines with automatic differentiation, run on GPUs or Reactant, and integrate with `Turing.jl` and [`EpiAware`](https://epiaware.org).
    The companion R package [`composablerecurrences`](https://seabbs-bot.github.io/composablerecurrences/) exposes the same precompiled modifier stages in R.

![Composing modifier stages at identical base R_t](assets/modifiers.png)

## Building modifier stages

Each stage mutates the step output or tracks persistent state such as susceptible pools or weighted recent incidence.

```python
import numpy as np
import composablerecurrences as cr

gi = np.array([0.2, 0.45, 0.25, 0.10])
rt = np.full((2, 40), 1.85)
seed = np.array([[10.0, 12.0, 15.0, 18.0], [8.0, 9.0, 11.0, 13.0]])
mix = cr.mixing_matrix(2, "assortative", epsilon=0.1)

depletion_stage = cr.ModDepletion(
    population=[4000.0, 2500.0],
    form="hazard",
    n_pools=2,
    flows=[cr.Flow(from_pool=2, to_pool=1, demand=0.04, form="share")],
    init_pools=np.array([[3950.0, 2460.0], [50.0, 40.0]]),
)
feedback_stage = cr.ModRecentExp(
    weights=[0.4, 0.3, 0.2, 0.1],
    coeff=-0.004,
)

result = cr.recurrence(
    gi,
    gain=rt,
    history=seed,
    coupling=mix,
    modifiers=[depletion_stage, feedback_stage],
    return_state=True,
    return_trace=True,
)
```

<details>
<summary>Click to expand for plot code comparing all four modifier pipelines</summary>

```python
import matplotlib.pyplot as plt

variants = {
    "Linear renewal": cr.recurrence(gi, gain=rt, history=seed, coupling=mix),
    "Depletion only": cr.recurrence(
        gi,
        gain=rt,
        history=seed,
        coupling=mix,
        modifiers=[cr.ModDepletion(population=[4000.0, 2500.0])],
    ),
    "Depletion + waning immunity flow": cr.recurrence(
        gi,
        gain=rt,
        history=seed,
        coupling=mix,
        modifiers=[depletion_stage],
    ),
    "Depletion + feedback": result,
}

fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=160)
days = np.arange(1, 41)
for name, res in variants.items():
    ax.plot(days, res["values"].sum(axis=0), lw=2.2, label=name)
ax.set_yscale("log")
ax.set_xlabel("Day")
ax.set_ylabel("Total incidence (log scale)")
ax.legend(frameon=False)
```

</details>

## Stratum indexing and pool indexing

`ModAllocate` uses 0-based Python stratum indices inside `strata_groups`.
By contrast, `Flow` inside `ModDepletion` follows the C library convention where pools are numbered `1..n_pools` and pool `0` denotes external removal.
