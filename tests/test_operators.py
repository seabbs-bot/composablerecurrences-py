from __future__ import annotations

import numpy as np
import pytest

import composablerecurrences as cr


def test_mixing_matrix_modes() -> None:
    ind = cr.mixing_matrix(3, "independent")
    np.testing.assert_allclose(ind, np.eye(3))

    uni = cr.mixing_matrix(3, "uniform")
    np.testing.assert_allclose(uni, np.full((3, 3), 1.0 / 3.0))

    assort = cr.mixing_matrix(3, "assortative", epsilon=0.2)
    np.testing.assert_allclose(assort.sum(axis=1), np.ones(3))
    np.testing.assert_allclose(np.diag(assort), np.full(3, 0.8))

    pop = cr.mixing_matrix(2, "population", weights=[300.0, 100.0])
    np.testing.assert_allclose(pop[0], [0.75, 0.25])
    np.testing.assert_allclose(pop[1], [0.75, 0.25])


def test_recurrence_simple_matches_hand_calculation() -> None:
    gi = np.array([0.3, 0.5, 0.2])
    hist = np.array([10.0, 12.0, 15.0])
    rt = np.array([1.2, 1.1, 0.9, 1.0])
    out = cr.recurrence_simple(gi, rt, history=hist)

    expected = np.empty_like(rt)
    buf = list(hist)
    for t in range(rt.size):
        val = rt[t] * (0.3 * buf[-1] + 0.5 * buf[-2] + 0.2 * buf[-3])
        expected[t] = val
        buf.append(val)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_recurrence_depletion_bounds_and_state() -> None:
    gi = np.array([0.4, 0.4, 0.2])
    rt = np.full(20, 2.2)
    res = cr.recurrence_depletion(
        gi, rt, population=500.0, history=[10.0, 12.0, 15.0], form="hazard"
    )
    assert res["values"].shape == (20,)
    assert res["final_pool"].shape == (1,)
    assert np.all(res["values"] >= 0.0)
    assert float(res["values"].sum()) <= 500.0 + 1e-6


def test_composable_modifiers_and_multipool_flow() -> None:
    gi = cr.Kernel(np.array([0.4, 0.4, 0.2]), per_stratum=False)
    coup = cr.mixing_matrix(2, "assortative", epsilon=0.1)
    depl = cr.ModDepletion(
        population=[1000.0, 800.0],
        form="hazard",
        n_pools=2,
        into_pool=0,
        flows=[cr.Flow(from_pool=1, to_pool=2, demand=0.05, form="share")],
        init_pools=np.array([[990.0, 0.0], [790.0, 0.0]]),
    )
    redist = cr.ModRedistribute(
        matrix=np.array([[0.9, 0.1], [0.2, 0.8]]),
        intensity=0.5,
    )
    alloc = cr.ModAllocate(strata_groups=[[0, 1]], totals=250.0)
    clamp = cr.ModScaleClamp(scale=1.0, clamp_lo=0.0, clamp_hi=120.0)
    rec = cr.ModRecentExp(weights=[0.5, 0.3, 0.2], coeff=-0.002)

    st_len, tr_rows = cr.recurrence_sizes(
        gi, modifiers=[depl, redist, alloc, clamp, rec], n_strata=2
    )
    assert st_len > 0
    assert tr_rows > 0

    out = cr.recurrence(
        gi,
        gain=np.full((2, 12), 1.6),
        history=np.array([[5.0, 7.0, 10.0], [4.0, 5.0, 6.0]]),
        coupling=coup,
        modifiers=[depl, redist, alloc, clamp, rec],
        return_state=True,
    )
    assert out["values"].shape == (2, 12)
    assert np.all(out["values"] <= 120.0 + 1e-9)
    assert out["state"].shape == (st_len,)


def test_step_particles_matches_deterministic_single_trajectory() -> None:
    gi = np.array([0.25, 0.5, 0.25])
    rt = np.full((1, 8), 1.3)
    det = cr.recurrence_simple(gi, rt[0], history=[8.0, 10.0, 12.0])

    # Run 4 particles with identical gains across particles
    gains = np.full((1, 1, 4), 1.3, order="F")
    state = None
    hist: np.ndarray | None = np.array([[8.0, 10.0, 12.0]], order="F")
    stepped = []
    for t in range(8):
        res = cr.step_particles(
            gi,
            gain=gains,
            history=hist,
            state=state,
            start=t + 1,
            n_particles=4,
            n_strata=1,
            return_state=True,
        )
        stepped.append(res["values"][0, 0, :])
        state = res["state"]
        hist = None
    step_arr = np.column_stack(stepped)
    for p in range(4):
        np.testing.assert_allclose(step_arr[p], det, rtol=1e-12)


def test_convolve_contributions_and_table_truncation() -> None:
    x = np.array([10.0, 20.0, 40.0, 30.0, 25.0])
    delay = np.array([0.2, 0.5, 0.3])

    rep = cr.convolve(x, delay)
    ref = np.convolve(x, delay)[: x.size]
    np.testing.assert_allclose(rep, ref, rtol=1e-12)

    tri_trunc = cr.contributions(x, delay, stop=5, indexing="primary")
    assert tri_trunc.shape == (3, 5)
    np.testing.assert_allclose(
        tri_trunc.sum(axis=0), [10.0, 20.0, 40.0, 21.0, 5.0], rtol=1e-12
    )

    tri_full = cr.contributions(
        x, delay, stop=x.size + delay.size - 1, indexing="primary"
    )
    assert tri_full.shape == (3, 5)
    np.testing.assert_allclose(tri_full.sum(axis=0), x, rtol=1e-12)

    trunc = cr.table_contributions(tri_full, start=1, stop=4)
    assert trunc.shape == (3, 4)
    assert trunc[1, 3] == pytest.approx(0.0)
    assert trunc[2, 2] == pytest.approx(0.0)
    assert trunc[0, 3] == pytest.approx(tri_full[0, 3])

    tri_3d = np.stack([tri_full, tri_full * 2.0], axis=0)
    trunc_3d = cr.table_contributions(tri_3d, start=1, stop=4)
    assert trunc_3d.shape == (2, 3, 4)
    assert trunc_3d[1, 0, 3] == pytest.approx(2.0 * tri_full[0, 3])

    # Transpose operator adjoint identity <Ax, y> == <x, A^T y>
    y = np.array([1.0, 2.0, 1.5, 0.5, 3.0])
    adj = cr.convolve(y, delay, transpose=True)
    assert np.dot(rep, y) == pytest.approx(np.dot(x, adj), rel=1e-12)


def test_window_sums_and_growth_solver() -> None:
    x = np.arange(1.0, 11.0)
    ws = cr.window_sums(x, ends=[3, 7, 10], firsts=[1, 4, 8])
    np.testing.assert_allclose(ws, [6.0, 22.0, 27.0])

    gi = np.array([0.2, 0.5, 0.3])
    g = cr.growth(
        gi,
        r0=[1.4, 1.2],
        coupling=cr.mixing_matrix(2, "assortative", epsilon=0.1),
        initial_infections=50.0,
        n_history=5,
    )
    assert float(g["rate"]) > 0.0
    assert g["history"].shape == (2, 5)
    np.testing.assert_allclose(g["profile"].sum(), 1.0, rtol=1e-12)


def test_compose_delays_1d_chain_and_multistrata() -> None:
    d1 = np.array([0.2, 0.5, 0.3])
    d2 = np.array([0.1, 0.6, 0.3])
    d3 = np.array([0.5, 0.5])

    comp2 = cr.compose_delays([d1, d2])
    assert comp2.shape == (d1.size + d2.size - 1,)
    np.testing.assert_allclose(comp2, np.convolve(d1, d2), rtol=1e-12)
    assert comp2.sum() == pytest.approx(1.0)

    comp3 = cr.compose_delays([d1, d2, d3])
    np.testing.assert_allclose(
        comp3, np.convolve(np.convolve(d1, d2), d3), rtol=1e-12
    )

    d1_2s = np.array([[0.2, 0.8], [0.6, 0.4]], order="F")
    d2_2s = np.array([0.25, 0.75])
    comp_2s = cr.compose_delays([d1_2s, d2_2s], n_strata=2)
    assert comp_2s.shape == (2, 3)
    np.testing.assert_allclose(
        comp_2s[0], np.convolve(d1_2s[0], d2_2s), rtol=1e-12
    )
    np.testing.assert_allclose(
        comp_2s[1], np.convolve(d1_2s[1], d2_2s), rtol=1e-12
    )


def test_preallocated_out_buffers_across_operators() -> None:
    gi = np.array([0.3, 0.5, 0.2])
    hist = np.array([10.0, 12.0, 15.0])
    rt = np.full(8, 1.2)

    out_rec = np.empty(8, dtype=np.float64, order="F")
    res_rec = cr.recurrence_simple(gi, rt, history=hist, out=out_rec)
    assert res_rec is out_rec

    out_dep = np.empty(8, dtype=np.float64, order="F")
    out_fp = np.empty(1, dtype=np.float64, order="F")
    res_dep = cr.recurrence_depletion(
        gi,
        rt,
        population=500.0,
        history=hist,
        out=out_dep,
        final_pool_out=out_fp,
    )
    assert res_dep["values"] is out_dep
    assert res_dep["final_pool"] is out_fp

    delay = np.array([0.2, 0.5, 0.3])
    out_conv = np.empty(8, dtype=np.float64, order="F")
    res_conv = cr.convolve(out_rec, delay, out=out_conv)
    assert res_conv is out_conv
    np.testing.assert_allclose(
        res_conv, np.convolve(out_rec, delay)[:8], rtol=1e-12
    )

    out_contrib = np.empty((3, 8), dtype=np.float64, order="F")
    res_contrib = cr.contributions(
        out_rec, delay, stop=8, indexing="primary", out=out_contrib
    )
    assert res_contrib is out_contrib

    gains = np.full((1, 2, 4), 1.2, order="F")
    out_sp = np.empty((1, 2, 4), dtype=np.float64, order="F")
    res_sp = cr.step_particles(
        gi,
        gain=gains,
        history=hist,
        n_times=2,
        n_particles=4,
        n_strata=1,
        out=out_sp,
    )
    assert res_sp["values"] is out_sp

    out_cd = np.empty((2, 3), dtype=np.float64, order="F")
    res_cd = cr.compose_delays([[0.5, 0.5], [0.4, 0.6]], n_strata=2, out=out_cd)
    assert res_cd is out_cd

    bad_c_order = np.empty((2, 8), dtype=np.float64, order="C")
    with pytest.raises(ValueError, match="Fortran"):
        cr.convolve(np.ones((2, 8), order="F"), delay, out=bad_c_order)
    with pytest.raises(ValueError, match="shape"):
        cr.convolve(
            out_rec, delay, out=np.empty(4, dtype=np.float64, order="F")
        )


def test_mod_redistribute_kernel_and_matrix_modes() -> None:
    gi = np.array([1.0])
    hist = np.array([[10.0], [20.0]], order="F")
    kern = np.array([[0.0, 0.4], [0.2, 0.0]], order="F")
    res_k = cr.recurrence(
        gi,
        gain=np.ones((2, 1), order="F"),
        history=hist,
        modifiers=[cr.ModRedistribute(matrix=kern, intensity=0.5)],
    )
    # j=0 stays 1 - 0.5*0.2 = 0.9, sends 0.5*0.2 = 0.1 to 1
    # j=1 stays 1 - 0.5*0.4 = 0.8, sends 0.5*0.4 = 0.2 to 0
    expected = np.array([[0.9 * 10.0 + 0.2 * 20.0], [0.1 * 10.0 + 0.8 * 20.0]])
    np.testing.assert_allclose(res_k["values"], expected, rtol=1e-12)

    res_def = cr.recurrence(
        gi,
        gain=np.ones((2, 1), order="F"),
        history=hist,
        modifiers=[cr.ModRedistribute(matrix=kern, is_kernel=True)],
    )
    expected_def = np.array(
        [[0.8 * 10.0 + 0.4 * 20.0], [0.2 * 10.0 + 0.6 * 20.0]]
    )
    np.testing.assert_allclose(res_def["values"], expected_def, rtol=1e-12)

    mat = np.array([[0.85, 0.25], [0.15, 0.75]], order="F")
    res_m = cr.recurrence(
        gi,
        gain=np.ones((2, 1), order="F"),
        history=hist,
        modifiers=[cr.ModRedistribute(matrix=mat)],
    )
    np.testing.assert_allclose(
        res_m["values"], (mat @ hist[:, 0]).reshape(2, 1), rtol=1e-12
    )

    with pytest.raises(ValueError, match="is_kernel=False"):
        cr.ModRedistribute(matrix=kern, intensity=0.5, is_kernel=False)


def test_mod_depletion_none_and_sparse_tv_operators() -> None:
    gi = np.array([0.5, 0.5])
    hist = np.array([[10.0, 10.0], [20.0, 20.0]], order="F")
    depl_none = cr.ModDepletion(
        population=[100.0, 100.0],
        form="none",
        n_pools=2,
        flows=[cr.Flow(from_pool=1, to_pool=2, demand=0.1, form="share")],
        init_pools=np.array([[100.0, 0.0], [100.0, 0.0]]),
    )
    res_none = cr.recurrence(
        gi,
        gain=1.0,
        add=np.zeros((2, 3), order="F"),
        history=hist,
        modifiers=[depl_none],
        return_trace=True,
    )
    np.testing.assert_allclose(
        res_none["values"], np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
    )
    assert res_none["trace"].shape[1] == 3

    class SimpleCsc:
        format = "csc"
        shape = (2, 2)
        indptr = np.array([0, 2, 4], dtype=np.int32)
        indices = np.array([0, 1, 0, 1], dtype=np.int32)
        data = np.array([0.9, 0.1, 0.2, 0.8], dtype=np.float64)

    dense_c = np.array([[0.9, 0.2], [0.1, 0.8]], order="F")
    res_csc = cr.recurrence(
        gi, gain=np.full((2, 4), 1.2), history=hist, coupling=SimpleCsc()
    )
    res_dense = cr.recurrence(
        gi, gain=np.full((2, 4), 1.2), history=hist, coupling=dense_c
    )
    np.testing.assert_allclose(
        res_csc["values"], res_dense["values"], rtol=1e-12
    )

    tv_coup = np.stack([dense_c, dense_c, dense_c], axis=2)
    tv_kern = cr.Kernel(
        np.array([[0.5, 0.6, 0.7], [0.5, 0.4, 0.3]], order="F"),
        time_varying=True,
        indexing="secondary",
    )
    res_tv = cr.recurrence(
        tv_kern, gain=np.full((2, 3), 1.1), history=hist, coupling=tv_coup
    )
    assert res_tv["values"].shape == (2, 3)

    # step_particles infers S=2 from 2D gain even when state is provided
    st_len, _ = cr.recurrence_sizes(gi, n_strata=2)
    st0 = np.ones((st_len, 3), dtype=np.float64, order="F") * 5.0
    sp = cr.step_particles(
        gi,
        gain=np.full((2, 3), 1.1, order="F"),
        state=st0,
        n_times=2,
        return_state=True,
    )
    assert sp["values"].shape == (2, 2, 3)
    assert sp["state"].shape == (st_len, 3)


def test_gain_none_and_validation_error_paths() -> None:
    x = np.array([10.0, 20.0, 30.0, 40.0])
    delay = np.array([0.3, 0.5, 0.2])
    np.testing.assert_allclose(
        cr.convolve(x, delay, gain=None), cr.convolve(x, delay, gain=1.0)
    )
    np.testing.assert_allclose(
        cr.contributions(x, delay, gain=None),
        cr.contributions(x, delay, gain=1.0),
    )

    with pytest.raises(ValueError, match="start"):
        cr.contributions(x, delay, start=0)
    with pytest.raises(ValueError, match="stop"):
        cr.contributions(x, delay, start=3, stop=2)
    with pytest.raises(ValueError, match="start"):
        cr.contributions(x, delay, start=5, stop=5)

    tri = np.ones((3, 4), dtype=np.float64, order="F")
    with pytest.raises(ValueError, match="start"):
        cr.table_contributions(tri, start=0)
    with pytest.raises(ValueError, match="stop"):
        cr.table_contributions(tri, start=3, stop=2)
    with pytest.raises(ValueError, match="start"):
        cr.table_contributions(tri, start=5, stop=5)

    with pytest.raises(ValueError, match="finite positive"):
        cr.mixing_matrix(2, "assortative", epsilon=0.1, weights=[1.0, np.nan])
    with pytest.raises(ValueError, match="finite positive"):
        cr.mixing_matrix(2, "population", weights=[1.0, np.inf])

    ro_out = np.empty(4, dtype=np.float64, order="F")
    ro_out.setflags(write=False)
    with pytest.raises(ValueError, match="writable"):
        cr.convolve(x, delay, out=ro_out)
    with pytest.raises(ValueError, match="float64"):
        cr.convolve(
            x,
            delay,
            out=np.empty(4, dtype=np.float32, order="F"),  # type: ignore[arg-type]
        )

    from composablerecurrences import _smc

    with pytest.raises(TypeError, match="Fortran-contiguous"):
        _smc.convolve_fixed(
            np.array(0.0),
            np.ones((1, 4), order="F"),
            delay,
            0,
            1.0,
            None,
            0,
            1,
            1,
            4,
            0,
        )
    with pytest.raises(ValueError, match="Buffer too small"):
        _smc.convolve_fixed(
            np.ones((1, 2), order="F"),
            np.ones((1, 4), order="F"),
            delay,
            0,
            1.0,
            None,
            0,
            1,
            1,
            4,
            0,
        )
