from __future__ import annotations

import numpy as np
import pytest

import composablerecurrences as cr


def _draw_nb(
    rng: np.random.Generator, mu: np.ndarray, size: float = 15.0
) -> np.ndarray:
    safe_mu = np.where(np.isfinite(mu) & (mu > 0.0), mu, 0.0)
    p = size / (size + np.maximum(safe_mu, 1e-12))
    draws = rng.negative_binomial(size, p).astype(np.float64)
    return np.where(safe_mu > 0.0, draws, 0.0)


def _simulate_two_strata(
    seed: int = 42, n_days: int = 28, dispersion: float = 15.0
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
    cases = _draw_nb(rng, rep, size=dispersion)

    tri_exp = np.stack(
        [cr.contributions(inf[s], delay, stop=n_days) for s in range(2)], axis=0
    )
    tri_obs = np.where(
        np.isnan(tri_exp),
        np.nan,
        _draw_nb(
            rng, np.where(np.isnan(tri_exp), 0.0, tri_exp), size=dispersion
        ),
    ).astype(np.float64)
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
    assert fit1.final_log_rt.shape == (1, 1, 64)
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
        prior_lower=[0.01, 0.01, 0.85, 5.0],
        prior_upper=[0.12, 0.12, 1.00, 35.0],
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
        prior_lower=[0.01, 0.01, 0.90, 5.0],
        prior_upper=[0.15, 0.20, 1.00, 30.0],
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


def test_smc_input_validation_and_negbin_only() -> None:
    gi = [0.5, 0.5]
    delay = [0.5, 0.5]
    with pytest.raises(ValueError, match="non-negative"):
        cr.smc([-1.0, 2.0], gi=gi, delay=delay)
    with pytest.raises(ValueError, match="phi"):
        cr.smc([1.0, 2.0], gi=gi, delay=delay, phi=1.5)
    with pytest.raises(ValueError, match="dispersion"):
        cr.smc([1.0, 2.0], gi=gi, delay=delay, dispersion=0.0)
    with pytest.raises(ValueError, match="dispersion"):
        cr.smc([1.0, 2.0], gi=gi, delay=delay, dispersion=-2.0)
    with pytest.raises(ValueError, match="n_param_particles"):
        cr.smc2([1.0, 2.0], gi=gi, delay=delay, n_param_particles=2)
    with pytest.raises(ValueError, match="dispersion"):
        cr.smc2(
            [1.0, 2.0],
            gi=gi,
            delay=delay,
            prior_lower=[0.01, 0.0, 0.9, 0.0],
            prior_upper=[0.1, 0.1, 1.0, 10.0],
        )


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


def test_delay_chains_cases_and_triangle() -> None:
    sim = _simulate_two_strata(seed=105, n_days=22)
    d1 = np.array([0.3, 0.5, 0.2])
    d2 = sim["delay"]

    fit_cases = cr.smc(
        sim["cases"],
        gi=sim["gi"],
        delay=[d1, d2],
        n_particles=48,
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["seed"],
        seed=15,
    )
    assert np.isfinite(fit_cases.log_likelihood)
    assert fit_cases.spec.pre_delay_w is not None
    upd = fit_cases.update(sim["cases"][:, -4:], seed=16)
    assert upd.n_times == 26

    fit_tri = cr.smc(
        sim["tri"],
        gi=sim["gi"],
        delay=[d1, d2],
        obs_type="triangle",
        n_particles=48,
        mixing=sim["mix"],
        r0=[1.45, 1.25],
        history=sim["seed"],
        nowcast_draws=16,
        seed=17,
    )
    assert fit_tri.nowcast_draws is not None
    assert fit_tri.nowcast_draws.shape == (2, 22, 16)
    assert np.all(np.isfinite(fit_tri.nowcast_draws))


def test_case_right_truncation_nowcasting_and_triangle_error() -> None:
    sim = _simulate_two_strata(seed=123, n_days=20)
    trunc_pmf = np.array([0.35, 0.35, 0.20, 0.10])
    cum_q = np.cumsum(trunc_pmf)
    obs = sim["cases"][0].copy()
    for age in range(1, trunc_pmf.size + 1):
        obs[-age] = np.floor(obs[-age] * cum_q[age - 1])

    fit = cr.smc(
        obs,
        gi=sim["gi"],
        delay=sim["delay"],
        truncation=trunc_pmf,
        n_particles=64,
        r0=1.35,
        nowcast_draws=24,
        seed=23,
    )
    assert fit.nowcast_draws is not None
    assert fit.nowcast_draws.shape == (1, 20, 24)
    assert np.all(np.isfinite(fit.nowcast_draws))
    assert np.mean(fit.nowcast_draws[0, -1, :]) >= obs[-1]

    with pytest.raises(ValueError, match="truncation"):
        cr.smc(
            sim["tri"],
            gi=sim["gi"],
            delay=sim["delay"],
            obs_type="triangle",
            truncation=trunc_pmf,
            n_particles=32,
        )


def test_general_arp_smc_and_smc2() -> None:
    sim = _simulate_two_strata(seed=201, n_days=20)
    fit = cr.smc(
        sim["cases"],
        gi=sim["gi"],
        delay=sim["delay"],
        phi=[1.2, -0.25],
        n_particles=48,
        mixing=sim["mix"],
        r0=[1.4, 1.2],
        seed=33,
    )
    assert fit.final_log_rt.shape == (2, 2, 48)
    assert np.isfinite(fit.log_likelihood)

    with pytest.raises(ValueError, match="phi"):
        cr.smc(
            sim["cases"][0], gi=sim["gi"], delay=sim["delay"], phi=[1.5, -0.3]
        )

    fit2 = cr.smc2(
        sim["cases"][0],
        gi=sim["gi"],
        delay=sim["delay"],
        ar_order=2,
        n_particles=48,
        max_particles=48,
        n_param_particles=12,
        n_rejuvenate=1,
        prior_lower=[0.01, 0.01, 0.9, -0.4, 4.0],
        prior_upper=[0.12, 0.12, 1.4, 0.1, 30.0],
        r0=1.3,
        seed=34,
    )
    assert fit2.theta_draws.shape == (5, 12)
    assert fit2.final_log_rt.shape == (1, 2, 48)
    s2 = fit2.summary()
    assert set(s2["theta"]) == {
        "sigma_global",
        "sigma_local",
        "phi_1",
        "phi_2",
        "dispersion",
    }


def test_dow_fixed_update_modulo_and_smc2_week_effect() -> None:
    sim = _simulate_two_strata(seed=301, n_days=21)
    dow_w = np.array([1.2, 1.1, 1.0, 1.0, 1.0, 0.9, 0.8])
    fit = cr.smc(
        sim["cases"][0, :14],
        gi=sim["gi"],
        delay=sim["delay"],
        dow_effect=dow_w,
        start_dow=2,
        n_particles=48,
        r0=1.35,
        seed=41,
    )
    assert np.isfinite(fit.log_likelihood)
    assert fit.spec.start_dow == 2
    assert fit.spec.dow_w is not None
    upd = fit.update(sim["cases"][0, 14:21], seed=42)
    assert upd.n_times == 21
    assert upd.spec.start_dow == 2

    fit2 = cr.smc2(
        sim["cases"][0],
        gi=sim["gi"],
        delay=sim["delay"],
        week_effect=True,
        week_length=7,
        dow_prior_sd=0.35,
        start_dow=1,
        n_particles=48,
        max_particles=48,
        n_param_particles=12,
        n_rejuvenate=1,
        r0=1.35,
        seed=43,
    )
    assert fit2.dow_draws is not None
    assert fit2.dow_draws.shape == (7, 12)
    np.testing.assert_allclose(fit2.dow_draws.mean(axis=0), 1.0, rtol=1e-9)
    s2 = fit2.summary()
    assert "dow" in s2
    assert "dow_mean" in s2
    assert s2["dow"].shape == (5, 7)


def test_smc2_proposal_modes() -> None:
    sim = _simulate_two_strata(seed=401, n_days=18)
    for mode in ("rw_cov", "independent", "rw_diag"):
        kw: dict[str, object] = {}
        if mode == "rw_cov":
            kw["proposal_scale"] = 1.2
        elif mode == "rw_diag":
            kw["proposal_sd"] = [0.02, 0.02, 0.02, 5.0]
        fit2 = cr.smc2(
            sim["cases"][0],
            gi=sim["gi"],
            delay=sim["delay"],
            proposal=mode,  # type: ignore[arg-type]
            n_particles=40,
            max_particles=40,
            n_param_particles=12,
            n_rejuvenate=1,
            r0=1.3,
            seed=51,
            **kw,  # type: ignore[arg-type]
        )
        assert np.isfinite(fit2.log_evidence)

    with pytest.raises(ValueError, match="proposal"):
        cr.smc2(
            sim["cases"][0],
            gi=sim["gi"],
            delay=sim["delay"],
            proposal="unknown",  # type: ignore[arg-type]
        )


def test_update_single_step_validation_and_spec_replace() -> None:
    sim = _simulate_two_strata(seed=501, n_days=16)
    trunc_pmf = np.array([0.5, 0.5])
    fit = cr.smc(
        sim["cases"][:, :12],
        gi=sim["gi"],
        delay=sim["delay"],
        truncation=trunc_pmf,
        n_particles=48,
        mixing=sim["mix"],
        r0=[1.4, 1.2],
        history=sim["seed"],
        nowcast_draws=12,
        seed=61,
    )
    with pytest.raises(ValueError, match="cases"):
        fit.update(sim["tri"][:, :, :4], obs_type="triangle")

    # 1D length-S single-step update when S > 1
    new_trunc = np.array([0.4, 0.4, 0.2])
    upd1 = fit.update(
        sim["cases"][:, 12],
        truncation=new_trunc,
        nowcast_draws=8,
        seed=62,
    )
    assert upd1.n_times == 13
    assert upd1.obs_tri is None
    assert upd1.spec.nowcast_draws == 8
    assert upd1.spec.trunc_w is not None
    np.testing.assert_allclose(upd1.spec.trunc_w, new_trunc)

    upd2 = upd1.update(sim["cases"][:, 13:15], truncation=None, seed=63)
    assert upd2.n_times == 15
    assert upd2.spec.trunc_w is None

    # Updating a triangle fit clears obs_tri and keeps obs_mode=0
    fit_tri = cr.smc(
        sim["tri"][:, :, :12],
        gi=sim["gi"],
        delay=sim["delay"],
        obs_type="triangle",
        n_particles=48,
        mixing=sim["mix"],
        r0=[1.4, 1.2],
        history=sim["seed"],
        seed=64,
    )
    upd_tri = fit_tri.update(sim["cases"][:, 12:14], seed=65)
    assert upd_tri.obs_mode == 0
    assert upd_tri.obs_tri is None


def test_delay_spec_tuple_array_list_and_ambiguous_nested_list() -> None:
    sim = _simulate_two_strata(seed=601, n_days=14)
    d1 = [0.3, 0.7]
    d2 = [0.5, 0.5]

    fit_tuple = cr.smc(
        sim["cases"],
        gi=sim["gi"],
        delay=(d1, d2),
        n_particles=32,
        mixing=sim["mix"],
        r0=[1.4, 1.2],
        seed=71,
    )
    assert fit_tuple.spec.pre_delay_w is not None

    fit_arr_list = cr.smc(
        sim["cases"],
        gi=sim["gi"],
        delay=[np.array(d1), np.array(d2)],
        n_particles=32,
        mixing=sim["mix"],
        r0=[1.4, 1.2],
        seed=72,
    )
    assert fit_arr_list.spec.pre_delay_w is not None

    fit_unequal = cr.smc(
        sim["cases"],
        gi=sim["gi"],
        delay=[[0.2, 0.5, 0.3], d2],
        n_particles=32,
        mixing=sim["mix"],
        r0=[1.4, 1.2],
        seed=73,
    )
    assert fit_unequal.spec.pre_delay_w is not None

    fit_mat = cr.smc(
        sim["cases"],
        gi=sim["gi"],
        delay=np.array([d1, d2]),
        n_particles=32,
        mixing=sim["mix"],
        r0=[1.4, 1.2],
        seed=74,
    )
    assert fit_mat.spec.pre_delay_w is None

    with pytest.raises(ValueError, match="Ambiguous 2D list delay"):
        cr.smc(
            sim["cases"],
            gi=sim["gi"],
            delay=[d1, d2],
            n_particles=32,
            mixing=sim["mix"],
            r0=[1.4, 1.2],
            seed=75,
        )


def test_dow_non_multiple_updates_smc2_week_effect_and_theta_fallback() -> None:
    sim = _simulate_two_strata(seed=701, n_days=20)
    dow_w = np.array([1.2, 1.1, 1.0, 1.0, 1.0, 0.9, 0.8])
    fit = cr.smc(
        sim["cases"][0, :10],
        gi=sim["gi"],
        delay=sim["delay"],
        dow_effect=dow_w,
        start_dow=3,
        n_particles=40,
        r0=1.35,
        seed=81,
    )
    upd1 = fit.update(sim["cases"][0, 10:15], seed=82)
    upd2 = upd1.update(sim["cases"][0, 15:20], seed=83)
    assert upd2.n_times == 20
    assert upd2.spec.start_dow == 3

    fit2 = cr.smc2(
        sim["cases"][:, :15],
        gi=sim["gi"],
        delay=sim["delay"],
        week_effect=True,
        week_length=5,
        start_dow=2,
        n_particles=40,
        max_particles=40,
        n_param_particles=12,
        n_rejuvenate=1,
        mixing=sim["mix"],
        r0=[1.4, 1.2],
        seed=84,
    )
    assert fit2.spec.dow_w is not None
    upd_w = fit2.update(sim["cases"][:, 15:19], seed=85)
    assert upd_w.n_times == 19
    assert np.isfinite(upd_w.log_likelihood)

    from composablerecurrences.smc import _sample_theta_init

    rng = np.random.default_rng(1)
    lo = np.array([0.01, 0.0, -0.95, -0.95, -0.95, -0.95, 2.0])
    hi = np.array([0.1, 0.1, 0.95, 0.95, 0.95, 0.95, 10.0])
    th = _sample_theta_init(rng, lo, hi, ar_order=4, m_outer=8)
    assert th.shape == (7, 8)
