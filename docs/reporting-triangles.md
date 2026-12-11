# Reporting triangles

Recent epidemic curves suffer from right truncation because cases infected today take several days to be reported.

`contributions` computes the expected delay-by-onset reporting matrix from latent incidence, and `table_contributions` applies right-truncation up to any assessment date.

![Reporting triangle heatmap and right-truncated nowcast](assets/reporting-triangles.png)

## Computing expected triangles and nowcasting

Pass `obs_type="triangle"` to `smc` or `smc2` with `np.nan` in unobserved lower-right entries to infer latent $R_t$ while drawing posterior nowcast completions.

```python
import numpy as np
import composablerecurrences as cr

rng = np.random.default_rng(2026)
gi = np.array([0.15, 0.45, 0.25, 0.15])
delay = np.array([0.10, 0.30, 0.30, 0.20, 0.10])
inf = cr.recurrence_simple(gi, np.full(28, 1.25), history=[20, 24, 29, 35])
tri_exp = cr.contributions(inf, delay, stop=28 + delay.size - 1)
nb_p = 15.0 / (15.0 + np.maximum(tri_exp, 1e-12))
tri_obs = np.where(
    tri_exp > 0.0, rng.negative_binomial(15.0, nb_p), 0
).astype(float)

for lag in range(delay.size):
    for t in range(28):
        if t + lag >= 28:
            tri_obs[lag, t] = np.nan

fit = cr.smc(
    tri_obs,
    gi=gi,
    delay=delay,
    obs_type="triangle",
    n_particles=128,
    nowcast_draws=80,
)
nowcast_quantiles = fit.summary()["nowcast"]
```

<details>
<summary>Click to expand for plot code</summary>

```python
import matplotlib.pyplot as plt

days = np.arange(1, 29)
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=160)
ax_l.imshow(tri_obs, aspect="auto", origin="lower", cmap="Blues")
ax_l.set_xlabel("Infection day")
ax_l.set_ylabel("Reporting delay (days)")
ax_r.fill_between(days, nowcast_quantiles[0, 0], nowcast_quantiles[4, 0], alpha=0.25)
ax_r.plot(days, nowcast_quantiles[2, 0], lw=2.0, label="Nowcast median")
ax_r.bar(days, np.nansum(tri_obs, axis=0), alpha=0.5, label="Observed so far")
ax_r.legend(frameon=False)
```

</details>
