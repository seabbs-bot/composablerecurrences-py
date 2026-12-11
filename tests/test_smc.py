from __future__ import annotations

import numpy as np
import pytest

import composablerecurrences as cr


def _simulate_two_strata(
    seed: int = 42, n_days: int = 28
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    gi = np.array([0.2, 0.45, 0.25, 0.10])
    delay = np.array([0.15, 0.35, 0.30, 0.20])
    mix = cr.mixing_matrix(2, "assortative", epsilon=0.1)
    days = np.arange(n_days)
    rt = np.vstack(
        [
            1.45 - 0.55 * np.clip((days - 10) / 8.0, 0.0, 1.0),
            1.25 - 0.30 * np.clip((days - 12) / 8.0, 0.0, 1.0),
        ]
    )
    seed_hist = cr.growth(
        gi, r0=rt[:, 0], coupling=mix, initial_infections=40.0
    )["history"]
    inf = cr.recurrence_simple(gi, rt, history=seed_hist, coupling=mix)
    rep = np.vstack([cr.convolve(inf[s], delay) for s in range(2)])
    cases = rng.poisson(rep).astype(np.float64)

    tri_exp = np.stack(
        [cr.contributions(inf[s], delay, stop=n_days) for s in range(2)], axis=0
    )
    tri_obs = np.where(
        np.isnan(tri_exp),
        np.nan,
        rng.poisson(np.where(np.isnan(tri_exp), 0.0, tri_exp)),
    ).astype(np.float64)
    # Apply right-truncation
    for lag in range(delay.size):
        for t in range(n_days):
            if t + lag >= n_days:
                tri_obs[:, lag, t] = np.nan

    return {
        "gi": gi,
        "delay": delay,
        "mix": mix,
        "rt": rt,
        "inf": inf,
        "cases": cases,
        "tri": tri_obs,
        "seed": seed_hist,
    }


def test_smc_cases_1d_and_2d() -> None:
    sim = _simulate_two_strata()
    fit1 = cr.smc(
        sim["cases"][0],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=64,
        r0=1.4,
        seed=7,
    )
    assert isinstance(fit1, cr.SmcFit)
    assert fit1.rt_draws.shape == (1, 28, 64)
    assert np.isfinite(fit1.log_likelihood)
    summ1 = fit1.summary()
    assert summ1["rt"].shape == (5, 1, 28)

    fit2 = cr.smc(
        sim["cases"],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=96,
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["seed"],
        seed=11,
    )
    assert fit2.n_strata == 2
    assert fit2.rt_draws.shape == (2, 28, 96)
    rt_med = np.median(fit2.rt_draws, axis=2)
    assert rt_med[0, 2] > rt_med[0, -3]


def test_smc_reporting_triangle_nowcast_and_sequential_update() -> None:
    sim = _simulate_two_strata()
    fit_tri = cr.smc(
        sim["tri"],
        gi=sim["gi"],
        delay=sim["delay"],
        obs_type="triangle",
        n_particles=80,
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["seed"],
        nowcast_draws=30,
        seed=21,
    )
    assert fit_tri.nowcast_draws is not None
    assert fit_tri.nowcast_draws.shape == (2, 28, 30)
    summ = fit_tri.summary()
    assert "nowcast" in summ
    assert np.all(np.isfinite(summ["nowcast"]))

    # Sequential online update from initial 20 days + 8 new days of cases
    fit_init = cr.smc(
        sim["cases"][:, :20],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=64,
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["seed"],
        seed=31,
    )
    ll_init = fit_init.log_likelihood
    fit_upd = fit_init.update(sim["cases"][:, 20:], seed=32)
    assert fit_upd.n_times == 28
    assert fit_upd.rt_draws.shape == (2, 28, 64)
    assert fit_upd.obs_cases is not None
    assert fit_upd.obs_cases.shape == (2, 28)
    assert fit_upd.log_likelihood != ll_init
    np.testing.assert_allclose(fit_upd.rt_draws[:, :20, :], fit_init.rt_draws)


def test_smc2_estimates_parameters_and_supports_update() -> None:
    sim = _simulate_two_strata(seed=99, n_days=24)
    fit2 = cr.smc2(
        sim["tri"],
        gi=sim["gi"],
        delay=sim["delay"],
        obs_type="triangle",
        n_particles=60,
        n_param_particles=16,
        n_rejuvenate=1,
        prior_lower=[0.01, 0.01, 0.85, 0.0],
        prior_upper=[0.12, 0.12, 1.00, 0.0],
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["seed"],
        nowcast_draws=20,
        seed=55,
    )
    assert isinstance(fit2, cr.Smc2Fit)
    assert np.isfinite(fit2.log_evidence)
    assert 1.0 <= fit2.outer_ess <= 16.0
    assert fit2.theta_draws.shape == (4, 16)
    s2 = fit2.summary()
    assert set(s2["theta_mean"]) == {
        "sigma_global",
        "sigma_local",
        "phi",
        "dispersion",
    }

    upd = fit2.update(sim["cases"][:, 20:24], nowcast_draws=10)
    assert upd.n_times == 28
    assert upd.n_particles == fit2.n_particles
    assert upd.nowcast_draws is not None
    assert upd.nowcast_draws.shape == (2, 28 - 24, 10)


def test_smc2_adaptive_inner_particle_expansion() -> None:
    sim = _simulate_two_strata(seed=55, n_days=18)
    fit_fixed = cr.smc2(
        sim["cases"][0],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=40,
        max_particles=40,
        n_param_particles=12,
        n_rejuvenate=2,
        r0=1.3,
        seed=10,
    )
    assert fit_fixed.initial_n_particles == 40
    assert fit_fixed.n_particles == 40
    assert fit_fixed.n_expansions == 0

    fit_exp = cr.smc2(
        sim["cases"][0],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=40,
        max_particles=80,
        min_accept_rate=0.99,
        n_param_particles=16,
        n_rejuvenate=2,
        prior_lower=[0.01, 0.01, 0.90, 0.0],
        prior_upper=[0.15, 0.20, 1.00, 0.0],
        r0=1.3,
        nowcast_draws=16,
        seed=12,
    )
    assert fit_exp.initial_n_particles == 40
    assert fit_exp.n_expansions >= 1
    assert fit_exp.n_particles == 80
    assert fit_exp.rt_draws.shape == (1, 18, 80)
    assert np.isfinite(fit_exp.log_evidence)

    upd = fit_exp.update(sim["cases"][0, 16:18], nowcast_draws=8)
    assert upd.n_particles == 80
    assert upd.rt_draws.shape == (1, 20, 80)


def test_smc_input_validation() -> None:
    gi = [0.5, 0.5]
    delay = [0.5, 0.5]
    with pytest.raises(ValueError, match="non-negative"):
        cr.smc([-1.0, 2.0], gi=gi, delay=delay)
    with pytest.raises(ValueError, match="phi"):
        cr.smc([1.0, 2.0], gi=gi, delay=delay, phi=1.5)
    with pytest.raises(ValueError, match="n_param_particles"):
        cr.smc2([1.0, 2.0], gi=gi, delay=delay, n_param_particles=2)


def test_smc_with_population_imports_and_negbin() -> None:
    sim = _simulate_two_strata(seed=77, n_days=20)
    imports = np.ones((2, 20), dtype=np.float64) * 2.0
    fit = cr.smc(
        sim["cases"][:, :15],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=48,
        dispersion=8.0,
        population=[5000.0, 4000.0],
        mixing="assortative",
        imports=imports[:, :15],
        r0=[1.4, 1.2],
        history=sim["seed"],
        nowcast_draws=12,
        seed=88,
    )
    assert fit.final_state is not None
    assert fit.nowcast_draws is not None
    upd = fit.update(
        sim["cases"][:, 15:],
        imports=imports[:, 15:],
        nowcast_draws=10,
    )
    assert upd.n_times == 20
    assert upd.nowcast_draws is not None
    assert upd.nowcast_draws.shape == (2, 5, 10)
    assert np.all(np.isfinite(upd.ess))


def test_smc_and_smc2_default_to_negbin_and_accept_poisson() -> None:
    sim = _simulate_two_strata(seed=105, n_days=16)
    fit_nb = cr.smc(
        sim["cases"][0],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=64,
        r0=1.3,
        seed=5,
    )
    assert fit_nb.spec.dispersion == 10.0

    fit_pois = cr.smc(
        sim["cases"][0],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=64,
        dispersion=0.0,
        r0=1.3,
        seed=5,
    )
    assert fit_pois.spec.dispersion == 0.0

    fit2_nb = cr.smc2(
        sim["cases"][0],
        gi=sim["gi"],
        delay=sim["delay"],
        n_particles=40,
        max_particles=40,
        n_param_particles=12,
        n_rejuvenate=1,
        r0=1.3,
        seed=6,
    )
    assert np.all(fit2_nb.theta_draws[3, :] >= 2.0)
    assert np.all(fit2_nb.theta_draws[3, :] <= 50.0)
    assert fit2_nb.spec.dispersion > 0.0
