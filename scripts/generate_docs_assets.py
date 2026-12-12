"""Generate documentation figures, animated SMC2 GIF, and benchmarks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import signal

import composablerecurrences as cr

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
PALETTE = ["#0B4F6C", "#E86A58", "#2A9D8F", "#F4A261", "#6D597A"]


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E5E9EF", linewidth=0.8)
    ax.set_axisbelow(True)


def make_three_towns() -> None:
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
    coupling = 0.998 * np.eye(3) + 0.002 * grav / grav.sum(
        axis=1, keepdims=True
    )

    days = np.arange(1, 76)
    seed = np.array(
        [
            [10.0] * 6,
            [0.0] * 6,
            [0.0] * 6,
        ]
    )
    rt = np.tile(1.8 - np.clip((days - 50.0) / 6.0, 0.0, 1.0), (3, 1))

    sim = cr.recurrence_depletion(
        gi, rt, population=pop, history=seed, coupling=coupling
    )
    reports = cr.convolve(sim["values"], delay, gain=0.4, history=seed)

    towns = ["Town A", "Town B", "Town C"]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), dpi=160, sharex=True)
    for idx, ax in enumerate(axes):
        ax.plot(
            days,
            sim["values"][idx],
            color=PALETTE[0],
            lw=2.0,
            label="Infections",
        )
        ax.plot(
            days,
            reports[idx],
            color=PALETTE[1],
            ls="--",
            lw=2.0,
            label="Reports",
        )
        ax.axvline(50, color="#9AA5B1", ls=":", lw=1.1)
        ax.axvline(56, color="#9AA5B1", ls=":", lw=1.1)
        ax.set_title(towns[idx])
        if idx == 1:
            ax.set_xlabel("Day")
        if idx == 0:
            ax.set_ylabel("Daily count")
        _style_ax(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(ASSETS / "three-towns.png")
    plt.close(fig)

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

    fit = cr.smc(
        obs_tri,
        gi=gi,
        delay=delay,
        obs_type="triangle",
        n_particles=300,
        mixing=coupling,
        population=pop,
        ascertainment=0.4,
        sigma_local=0.08,
        r0=[1.8, 1.8, 1.8],
        history=seed,
        nowcast_draws=80,
        seed=42,
    )
    summ = fit.summary()
    days_40 = np.arange(1, 41)
    rt_a = summ["rt"][:, 0, :]
    nc_a = summ["nowcast"][:, 0, :]
    expected_a = exp_full[0].sum(axis=0)
    truncated_a = np.nansum(obs_tri[0], axis=0)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=160)
    ax_l.fill_between(
        days_40,
        rt_a[0],
        rt_a[4],
        color=PALETTE[0],
        alpha=0.20,
    )
    ax_l.plot(
        days_40,
        rt_a[2],
        color=PALETTE[0],
        lw=2.0,
        label="Posterior (90% CrI)",
    )
    ax_l.plot(
        days_40,
        rt[0, :40],
        color=PALETTE[1],
        ls="--",
        lw=1.9,
        label="True R_t",
    )
    ax_l.set_title("Town A: filtered R_t")
    ax_l.set_xlabel("Day")
    ax_l.set_ylabel("R_t")
    ax_l.legend(frameon=False, loc="upper left", fontsize=8.5)
    _style_ax(ax_l)

    ax_r.fill_between(
        days_40,
        nc_a[0],
        nc_a[4],
        color=PALETTE[0],
        alpha=0.20,
    )
    ax_r.plot(
        days_40,
        nc_a[2],
        color=PALETTE[0],
        lw=2.0,
        label="Nowcast (90% CrI)",
    )
    ax_r.plot(
        days_40,
        expected_a,
        color=PALETTE[2],
        lw=1.9,
        label="Expected",
    )
    ax_r.plot(
        days_40,
        truncated_a,
        "o",
        color=PALETTE[1],
        mfc="none",
        ms=4.2,
        mew=1.1,
        label="Truncated",
    )
    ax_r.set_title("Town A: day-40 nowcast")
    ax_r.set_xlabel("Onset day")
    ax_r.set_ylabel("Cases by onset")
    ax_r.legend(frameon=False, loc="upper left", fontsize=8.5)
    _style_ax(ax_r)

    fig.tight_layout()
    fig.savefig(ASSETS / "smc-preview.png")
    plt.close(fig)


def make_getting_started_compare() -> None:
    sim = _simulate_rt_scenario(n_days=28, seed=2026)
    days = sim["days"]
    tri = _truncate_triangle(sim["tri_full"], 28)
    partial_cases = np.nansum(tri, axis=1)
    eventual_cases = np.sum(sim["tri_full"][:, :, :28], axis=1)

    fit_naive = cr.smc(
        partial_cases,
        gi=sim["gi"],
        delay=sim["delay"],
        obs_type="cases",
        n_particles=120,
        sigma_global=0.04,
        sigma_local=0.08,
        phi=0.96,
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["hist"],
        nowcast_draws=0,
        seed=2026,
    )
    fit_tri = cr.smc2(
        tri,
        gi=sim["gi"],
        delay=sim["delay"],
        obs_type="triangle",
        n_particles=120,
        max_particles=240,
        min_accept_rate=0.2,
        n_param_particles=24,
        n_rejuvenate=2,
        prior_lower=[0.01, 0.01, 0.90, 2.0],
        prior_upper=[0.08, 0.16, 1.00, 50.0],
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["hist"],
        nowcast_draws=80,
        seed=2026,
    )

    rt_naive = fit_naive.summary()["rt"]
    rt_tri = fit_tri.summary()["rt"]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.4), dpi=160, sharex=True)
    strata_names = ["Stratum 1 (higher R0)", "Stratum 2 (moderate R0)"]
    for s in range(2):
        ax_top = axes[0, s]
        ax_top.bar(
            days,
            partial_cases[s],
            color="#CBD5E1",
            width=0.72,
            label="Observed by day 28",
        )
        ax_top.plot(
            days,
            eventual_cases[s],
            color="#111111",
            ls="--",
            lw=1.3,
            label="Eventual total",
        )
        ax_top.set_title(strata_names[s])
        if s == 0:
            ax_top.set_ylabel("Cases by onset day")
        ax_top.legend(frameon=False, fontsize=8, loc="upper left")
        _style_ax(ax_top)

        ax_bot = axes[1, s]
        ax_bot.fill_between(
            days,
            rt_naive[0, s],
            rt_naive[4, s],
            color=PALETTE[1],
            alpha=0.18,
        )
        ax_bot.plot(
            days,
            rt_naive[2, s],
            color=PALETTE[1],
            lw=2.0,
            label="Naive (partial cases)",
        )
        ax_bot.fill_between(
            days,
            rt_tri[0, s],
            rt_tri[4, s],
            color=PALETTE[0],
            alpha=0.22,
        )
        ax_bot.plot(
            days,
            rt_tri[2, s],
            color=PALETTE[0],
            lw=2.1,
            label="Triangle-aware SMC2",
        )
        ax_bot.plot(
            days,
            sim["rt_true"][s],
            color="#111111",
            ls="--",
            lw=1.4,
            label="True R_t",
        )
        ax_bot.axhline(1.0, color="#9AA5B1", ls=":", lw=1.0)
        ax_bot.set_xlabel("Day")
        if s == 0:
            ax_bot.set_ylabel("Reproduction number R_t")
        ax_bot.legend(frameon=False, fontsize=8, loc="upper right")
        _style_ax(ax_bot)

    fig.suptitle(
        "Naive partial counts underestimate recent R_t under right truncation",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "getting-started-compare.png")
    plt.close(fig)


def make_modifiers() -> None:
    gi = np.array([0.2, 0.45, 0.25, 0.10])
    days = np.arange(1, 41)
    rt = np.full((2, 40), 1.85)
    seed = np.array([[10.0, 12.0, 15.0, 18.0], [8.0, 9.0, 11.0, 13.0]])
    mix = cr.mixing_matrix(2, "assortative", epsilon=0.1)

    base = cr.recurrence(gi, gain=rt, history=seed, coupling=mix)["values"]
    depl = cr.recurrence(
        gi,
        gain=rt,
        history=seed,
        coupling=mix,
        modifiers=[cr.ModDepletion(population=[4000.0, 2500.0], form="hazard")],
    )["values"]
    pool2 = cr.recurrence(
        gi,
        gain=rt,
        history=seed,
        coupling=mix,
        modifiers=[
            cr.ModDepletion(
                population=[4000.0, 2500.0],
                form="hazard",
                n_pools=2,
                flows=[
                    cr.Flow(from_pool=2, to_pool=1, demand=0.04, form="share")
                ],
                init_pools=np.array([[3950.0, 50.0], [2460.0, 40.0]]),
            )
        ],
    )["values"]
    fb = cr.recurrence(
        gi,
        gain=rt,
        history=seed,
        coupling=mix,
        modifiers=[
            cr.ModDepletion(population=[4000.0, 2500.0]),
            cr.ModRecentExp(weights=[0.4, 0.3, 0.2, 0.1], coeff=-0.004),
        ],
    )["values"]

    series = [
        ("Linear renewal", base.sum(axis=0)),
        ("Depletion only", depl.sum(axis=0)),
        ("Depletion + waning immunity flow", pool2.sum(axis=0)),
        ("Depletion + behavioural feedback", fb.sum(axis=0)),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=160)
    for idx, (name, vals) in enumerate(series):
        ax.plot(days, vals, color=PALETTE[idx], lw=2.2, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("Day")
    ax.set_ylabel("Total incidence (log scale)")
    ax.set_title("Composing modifier stages at identical base R_t")
    ax.legend(frameon=False, loc="upper left")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(ASSETS / "modifiers.png")
    plt.close(fig)


def _simulate_rt_scenario(
    n_days: int = 30, seed: int = 2026
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    gi = np.array([0.15, 0.45, 0.25, 0.15])
    delay = np.array([0.10, 0.30, 0.30, 0.20, 0.10])
    mix = cr.mixing_matrix(2, "assortative", epsilon=0.08)
    days = np.arange(1, n_days + 1)
    rt_true = np.vstack(
        [
            1.55 - 0.70 * np.clip((days - 12) / 7.0, 0.0, 1.0),
            1.25 - 0.30 * np.clip((days - 15) / 6.0, 0.0, 1.0),
        ]
    )
    gr = cr.growth(gi, r0=rt_true[:, 0], coupling=mix, initial_infections=45.0)
    hist = gr["history"]
    inf = cr.recurrence_simple(gi, rt_true, history=hist, coupling=mix)
    tri_exp = np.stack(
        [
            cr.contributions(
                inf[s],
                delay,
                stop=n_days + delay.size - 1,
                indexing="primary",
            )
            for s in range(2)
        ],
        axis=0,
    )
    nb_p = 15.0 / (15.0 + np.maximum(tri_exp, 1e-12))
    tri_full = np.where(
        tri_exp > 0.0, rng.negative_binomial(15.0, nb_p), 0
    ).astype(np.float64)
    return {
        "days": days,
        "gi": gi,
        "delay": delay,
        "mix": mix,
        "rt_true": rt_true,
        "hist": hist,
        "inf": inf,
        "tri_full": tri_full,
    }


def _truncate_triangle(tri_full: np.ndarray, horizon: int) -> np.ndarray:
    sub = tri_full[:, :, :horizon].copy()
    n_lag = sub.shape[1]
    for lag in range(n_lag):
        for t in range(horizon):
            if t + lag >= horizon:
                sub[:, lag, t] = np.nan
    return sub


def make_reporting_triangles() -> None:
    sim = _simulate_rt_scenario(n_days=28, seed=2026)
    tri = _truncate_triangle(sim["tri_full"], 28)
    fit = cr.smc2(
        tri,
        gi=sim["gi"],
        delay=sim["delay"],
        obs_type="triangle",
        n_particles=120,
        n_param_particles=28,
        n_rejuvenate=2,
        prior_lower=[0.01, 0.01, 0.90, 2.0],
        prior_upper=[0.10, 0.14, 1.00, 50.0],
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["hist"],
        nowcast_draws=80,
        seed=2026,
    )
    summ = fit.summary()
    days = sim["days"]
    obs_partial = np.nansum(tri, axis=1)
    obs_full = np.sum(sim["tri_full"][:, :, :28], axis=1)

    # 1. reporting-triangles.png
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=160)
    im = ax_l.imshow(
        tri[0],
        aspect="auto",
        origin="lower",
        cmap="Blues",
        interpolation="nearest",
    )
    ax_l.set_facecolor("#ECEFF4")
    ax_l.set_xlabel("Infection day")
    ax_l.set_ylabel("Reporting delay (days)")
    ax_l.set_title("Stratum 1 reporting triangle (day 28)")
    fig.colorbar(im, ax=ax_l, fraction=0.046, pad=0.04)

    nc_q = summ["nowcast"]
    ax_r.fill_between(
        days,
        nc_q[0, 0],
        nc_q[4, 0],
        color=PALETTE[0],
        alpha=0.22,
        label="90% CI",
    )
    ax_r.fill_between(
        days,
        nc_q[1, 0],
        nc_q[3, 0],
        color=PALETTE[0],
        alpha=0.40,
        label="50% CI",
    )
    ax_r.plot(
        days, nc_q[2, 0], color=PALETTE[0], lw=2.0, label="Nowcast median"
    )
    ax_r.bar(
        days,
        obs_partial[0],
        color="#B8C4D4",
        alpha=0.75,
        width=0.7,
        label="Observed so far",
    )
    ax_r.plot(
        days, obs_full[0], "k--", lw=1.2, alpha=0.85, label="Eventual total"
    )
    ax_r.set_xlabel("Infection day")
    ax_r.set_ylabel("Cases")
    ax_r.set_title("Right-truncated nowcast")
    ax_r.legend(frameon=False, fontsize=8, loc="upper left")
    _style_ax(ax_r)
    fig.tight_layout()
    fig.savefig(ASSETS / "reporting-triangles.png")
    plt.close(fig)


def make_realtime_gif() -> None:
    sim = _simulate_rt_scenario(n_days=30, seed=2026)
    horizons = [14, 16, 18, 20, 22, 24, 26, 28, 30]
    days_all = sim["days"]
    obs_full_all = np.sum(sim["tri_full"], axis=1)

    frames: list[Image.Image] = []
    # Fit initial SMC2 on day 14 triangle, then assimilate completed days online
    # and refresh truncated window for each horizon.
    for horizon in horizons:
        tri_h = _truncate_triangle(sim["tri_full"], horizon)
        fit_h = cr.smc2(
            tri_h,
            gi=sim["gi"],
            delay=sim["delay"],
            obs_type="triangle",
            n_particles=120,
            n_param_particles=24,
            n_rejuvenate=1,
            prior_lower=[0.01, 0.01, 0.90, 2.0],
            prior_upper=[0.10, 0.14, 1.00, 50.0],
            mixing=sim["mix"],
            r0=[1.45, 1.25],
            history=sim["hist"],
            nowcast_draws=60,
            seed=2026,
        )
        # Also test fast online O(1) incremental update on synthetic new days
        if horizon == 30:
            init_part = cr.smc(
                obs_full_all[:, :20],
                gi=sim["gi"],
                delay=sim["delay"],
                n_particles=120,
                mixing=sim["mix"],
                r0=[1.45, 1.25],
                history=sim["hist"],
                seed=2026,
            )
            _ = init_part.update(obs_full_all[:, 20:])

        s_h = fit_h.summary()
        rt_q = s_h["rt"]
        nc_q = s_h["nowcast"]
        days_h = days_all[:horizon]
        partial_h = np.nansum(tri_h, axis=1)

        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(7.0, 5.2), dpi=180, sharex=True
        )
        for st_idx, lbl in enumerate(["Stratum 1", "Stratum 2"]):
            ax_top.fill_between(
                days_h,
                rt_q[0, st_idx],
                rt_q[4, st_idx],
                color=PALETTE[st_idx],
                alpha=0.22,
            )
            ax_top.plot(
                days_h,
                rt_q[2, st_idx],
                color=PALETTE[st_idx],
                lw=2.1,
                label=f"{lbl} median",
            )
            ax_top.plot(
                days_all,
                sim["rt_true"][st_idx],
                color=PALETTE[st_idx],
                ls="--",
                lw=1.1,
                alpha=0.75,
            )
        ax_top.axvline(horizon, color="#E86A58", ls="-", lw=1.2, alpha=0.8)
        ax_top.axhline(1.0, color="#9AA5B1", ls=":", lw=1.0)
        ax_top.set_xlim(1, 30.5)
        ax_top.set_ylim(0.55, 1.85)
        ax_top.set_ylabel("Latent R_t")
        ax_top.set_title(f"Real-time SMC2 + nowcast as of day {horizon}")
        ax_top.legend(frameon=False, loc="upper right", fontsize=8.5)
        _style_ax(ax_top)

        ax_bot.bar(
            days_h,
            partial_h[0],
            color="#CBD5E1",
            width=0.75,
            label="Partial reports (Stratum 1)",
        )
        ax_bot.fill_between(
            days_h, nc_q[0, 0], nc_q[4, 0], color=PALETTE[0], alpha=0.25
        )
        ax_bot.plot(
            days_h, nc_q[2, 0], color=PALETTE[0], lw=2.0, label="Nowcast median"
        )
        ax_bot.plot(
            days_all,
            obs_full_all[0],
            color="#111111",
            ls="--",
            lw=1.2,
            label="Eventual reports",
        )
        ax_bot.axvline(horizon, color="#E86A58", ls="-", lw=1.2, alpha=0.8)
        ax_bot.set_xlim(1, 30.5)
        ax_bot.set_ylim(0, float(obs_full_all[0].max()) * 1.25)
        ax_bot.set_xlabel("Infection day")
        ax_bot.set_ylabel("Stratum 1 cases")
        ax_bot.legend(frameon=False, loc="upper left", fontsize=8.5)
        _style_ax(ax_bot)

        fig.tight_layout()
        tmp_png = ASSETS / f"_frame_{horizon}.png"
        fig.savefig(tmp_png)
        plt.close(fig)
        frames.append(
            Image.open(tmp_png).convert("P", palette=Image.Palette.ADAPTIVE)
        )
        tmp_png.unlink()

    durations = [650] * (len(frames) - 1) + [1800]
    frames[0].save(
        ASSETS / "realtime-smc2.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def _py_convolve(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    n = x.size
    lw = w.size
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        acc = 0.0
        for d in range(min(lw, t + 1)):
            acc += w[d] * x[t - d]
        out[t] = acc
    return out


def _py_recurrence_simple(
    gi: np.ndarray, rt: np.ndarray, hist: np.ndarray
) -> np.ndarray:
    lg = gi.size
    nh = hist.size
    nt = rt.size
    buf = np.empty(nh + nt, dtype=np.float64)
    buf[:nh] = hist
    for t in range(nt):
        acc = 0.0
        for lag in range(lg):
            acc += gi[lag] * buf[nh + t - 1 - lag]
        buf[nh + t] = rt[t] * acc
    return buf[nh:]


def _time_fn(fn: object, repeats: int = 25) -> float:
    fn()  # type: ignore[operator]
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()  # type: ignore[operator]
        dt = time.perf_counter() - t0
        if dt < best:
            best = dt
    return best * 1e3


def _bench_size(
    n_t: int, gi: np.ndarray, delay: np.ndarray
) -> dict[str, float | str | int]:
    x = np.linspace(10.0, 200.0, n_t)
    rt = np.full(n_t, 1.1)
    hist = np.full(gi.size, 15.0)
    return {
        "T": n_t,
        "cr_convolve_ms": _time_fn(lambda: cr.convolve(x, delay)),
        "numpy_convolve_ms": _time_fn(lambda: np.convolve(x, delay)[:n_t]),
        "scipy_convolve_ms": _time_fn(lambda: signal.convolve(x, delay)[:n_t]),
        "python_convolve_ms": _time_fn(
            lambda: _py_convolve(x, delay), repeats=10
        ),
        "cr_recurrence_ms": _time_fn(
            lambda: cr.recurrence_simple(gi, rt, history=hist)
        ),
        "python_recurrence_ms": _time_fn(
            lambda: _py_recurrence_simple(gi, rt, hist), repeats=10
        ),
    }


def make_benchmarks() -> None:
    sizes = [120, 1000, 10000]
    gi = np.array([0.2, 0.35, 0.25, 0.12, 0.08])
    delay = np.array([0.1, 0.25, 0.30, 0.20, 0.10, 0.05])
    results = [_bench_size(n_t, gi, delay) for n_t in sizes]

    # Particle filter & online update timings
    sim = _simulate_rt_scenario(n_days=30, seed=2026)
    cases = np.sum(sim["tri_full"], axis=1)
    t_smc = _time_fn(
        lambda: cr.smc(
            cases[:, :28],
            gi=sim["gi"],
            delay=sim["delay"],
            n_particles=256,
            mixing=sim["mix"],
            r0=[1.45, 1.25],
            history=sim["hist"],
        ),
        repeats=5,
    )
    fit_base = cr.smc(
        cases[:, :27],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=256,
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["hist"],
    )
    t_upd = _time_fn(lambda: fit_base.update(cases[:, 27:28]), repeats=15)
    t_smc2 = _time_fn(
        lambda: cr.smc2(
            _truncate_triangle(sim["tri_full"], 28),
            gi=sim["gi"],
            delay=sim["delay"],
            obs_type="triangle",
            n_particles=120,
            n_param_particles=24,
            n_rejuvenate=1,
            mixing=sim["mix"],
            r0=[1.45, 1.25],
            history=sim["hist"],
            nowcast_draws=50,
        ),
        repeats=3,
    )

    summary = {
        "microbenchmarks": results,
        "inference_ms": {
            "smc_256_particles_28d": t_smc,
            "online_update_1d": t_upd,
            "smc2_24x120_nowcast_28d": t_smc2,
        },
    }
    (ASSETS / "benchmarks.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    # Plot T=10,000 convolution + recurrence speedups side by side
    r_max = results[-1]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.0, 3.9), dpi=160)

    conv_labels = [
        "composablerecurrences\n(trimmed Julia)",
        "numpy.convolve",
        "scipy.signal\nconvolve",
        "Pure Python\nloop",
    ]
    conv_vals = [
        float(r_max["cr_convolve_ms"]),
        float(r_max["numpy_convolve_ms"]),
        float(r_max["scipy_convolve_ms"]),
        float(r_max["python_convolve_ms"]),
    ]
    ax_l.barh(
        conv_labels,
        conv_vals,
        color=[PALETTE[0], PALETTE[2], PALETTE[3], PALETTE[1]],
    )
    ax_l.set_xscale("log")
    ax_l.set_xlabel("Best wall time (ms, log scale, T=10,000)")
    ax_l.set_title("Discrete delay convolution")
    _style_ax(ax_l)
    ax_l.grid(axis="x", which="major", color="#E5E9EF", linewidth=0.8)
    ax_l.grid(axis="y", visible=False)

    rec_labels = [
        "cr.recurrence_simple\n(T=10,000)",
        "Pure Python loop\n(T=10,000)",
        "cr.smc 28d\n(2 strata, 256p)",
        "cr.update 1d\n(online step)",
    ]
    rec_vals = [
        float(r_max["cr_recurrence_ms"]),
        float(r_max["python_recurrence_ms"]),
        t_smc,
        t_upd,
    ]
    ax_r.barh(
        rec_labels,
        rec_vals,
        color=[PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[4]],
    )
    ax_r.set_xscale("log")
    ax_r.set_xlabel("Best wall time (ms, log scale)")
    ax_r.set_title("Recurrence & online SMC")
    _style_ax(ax_r)
    ax_r.grid(axis="x", which="major", color="#E5E9EF", linewidth=0.8)
    ax_r.grid(axis="y", visible=False)

    fig.tight_layout()
    fig.savefig(ASSETS / "benchmarks.png")
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    make_three_towns()
    make_getting_started_compare()
    make_modifiers()
    make_reporting_triangles()
    make_realtime_gif()
    make_benchmarks()
    print("Generated all assets in", ASSETS)


if __name__ == "__main__":
    main()
