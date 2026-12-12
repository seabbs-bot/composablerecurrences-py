"""Recurrence, convolution, delay-composition, and growth-rate operators."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

import composablerecurrences._smc as _smc

from ._loader import check_status, get_lib
from .modifiers import (
    CouplingLike,
    IndexingKind,
    Kernel,
    Modifier,
    _dbl_ptr,
    _form_code,
    _i32_ptr,
    as_f64,
    pack_coupling,
    pack_kernel,
    pack_modifiers,
    pack_param,
)


def _coupling_n_strata(coupling: CouplingLike) -> int:
    shape = getattr(coupling, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    return int(np.asarray(coupling).shape[0])


def _infer_strata_history(
    history: ArrayLike | None, n_strata: int
) -> tuple[NDArray[np.float64] | None, int]:
    if history is None:
        return None, 0
    arr = as_f64(history)
    if arr.ndim == 1:
        mat = np.asfortranarray(arr.reshape(1, -1))
        if n_strata != 1:
            mat = np.asfortranarray(np.tile(mat, (n_strata, 1)))
        return mat, int(mat.shape[1])
    if arr.ndim == 2:
        if arr.shape[0] != n_strata:
            raise ValueError(f"history rows ({arr.shape[0]}) != S ({n_strata})")
        return arr, int(arr.shape[1])
    raise ValueError(f"history must be 1D or 2D, got shape {arr.shape}")


def _prepare_out(
    out: NDArray[np.float64] | None,
    expected_shape: tuple[int, ...],
    buf_shape: tuple[int, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if out is None:
        buf = np.empty(buf_shape, dtype=np.float64, order="F")
        ret = buf if expected_shape == buf_shape else buf[0]
        return buf, ret
    if not isinstance(out, np.ndarray):
        raise TypeError("out must be a numpy.ndarray")
    if out.dtype != np.float64:
        raise ValueError(f"out dtype must be float64, got {out.dtype}")
    if not out.flags.f_contiguous:
        raise ValueError("out must be Fortran-contiguous")
    if not out.flags.writeable:
        raise ValueError("out must be writable")
    if out.shape != expected_shape:
        raise ValueError(f"out shape {out.shape} != expected {expected_shape}")
    buf = (
        out
        if expected_shape == buf_shape
        else out.reshape(buf_shape, order="F")
    )
    return buf, out


def mixing_matrix(
    n_strata: int,
    mixing: Literal["independent", "assortative", "uniform", "population"] = (
        "independent"
    ),
    epsilon: float = 0.0,
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Construct a row-normalised ``S x S`` between-strata coupling matrix."""
    if n_strata < 1:
        raise ValueError("n_strata must be >= 1")
    if mixing == "independent" or n_strata == 1:
        return np.eye(n_strata, dtype=np.float64, order="F")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError("epsilon must lie in [0, 1]")
    if mixing == "assortative":
        if weights is None:
            off = np.full(
                (n_strata, n_strata),
                1.0 / (n_strata - 1),
                dtype=np.float64,
            )
            np.fill_diagonal(off, 0.0)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if (
                w.shape != (n_strata,)
                or np.any(~np.isfinite(w))
                or np.any(w <= 0.0)
            ):
                raise ValueError("weights must have finite positive length S")
            off = np.tile(w, (n_strata, 1))
            np.fill_diagonal(off, 0.0)
            off = off / off.sum(axis=1, keepdims=True)
        k = (1.0 - epsilon) * np.eye(n_strata) + epsilon * off
        return np.asfortranarray(k)
    if mixing == "uniform":
        return np.asfortranarray(
            np.full((n_strata, n_strata), 1.0 / n_strata, dtype=np.float64)
        )
    if mixing == "population":
        if weights is None:
            raise ValueError("weights are required for mixing='population'")
        w = np.asarray(weights, dtype=np.float64)
        if (
            w.shape != (n_strata,)
            or np.any(~np.isfinite(w))
            or np.any(w <= 0.0)
        ):
            raise ValueError("weights must have finite positive length S")
        w = w / w.sum()
        return np.asfortranarray(np.tile(w, (n_strata, 1)))
    raise ValueError(f"Unknown mixing mode: {mixing!r}")


def compose_delays(
    delays: Sequence[ArrayLike],
    n_strata: int | None = None,
    *,
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compose a sequence of discrete delay PMFs into a single PMF."""
    get_lib()
    items = list(delays)
    if not items:
        raise ValueError("delays must contain at least one PMF")

    raw_arrays = [as_f64(d) for d in items]
    if n_strata is None:
        s_inferred = 1
        for arr in raw_arrays:
            if arr.ndim == 2:
                s_inferred = int(arr.shape[0])
                break
        S = s_inferred
    else:
        S = int(n_strata)
    if S < 1:
        raise ValueError("n_strata must be >= 1")

    all_1d = (
        n_strata is None
        and all(arr.ndim == 1 for arr in raw_arrays)
        and (out is None or out.ndim == 1)
    )
    mats: list[NDArray[np.float64]] = []
    lens: list[int] = []
    for arr in raw_arrays:
        if arr.ndim == 1:
            if arr.size < 1:
                raise ValueError("Each delay PMF must be non-empty")
            mat = np.asfortranarray(np.tile(arr.reshape(1, -1), (S, 1)))
        elif arr.ndim == 2:
            if arr.shape[0] != S or arr.shape[1] < 1:
                raise ValueError(
                    f"Delay shape {arr.shape} incompatible with S={S}"
                )
            mat = arr
        else:
            raise ValueError(f"Each delay must be 1D or 2D, got {arr.ndim}D")
        mats.append(mat)
        lens.append(int(mat.shape[1]))

    tot_in = sum(lens)
    out_len = tot_in - len(mats) + 1
    delays_flat = np.empty(S * tot_in, dtype=np.float64)
    offset = 0
    for mat in mats:
        n_el = mat.size
        delays_flat[offset : offset + n_el] = mat.ravel(order="F")
        offset += n_el
    lens_arr = np.array(lens, dtype=np.int32)

    exp_shape = (out_len,) if all_1d else (S, out_len)
    buf, ret = _prepare_out(out, exp_shape, (S, out_len))
    _smc.compose_delays(buf, delays_flat, lens_arr, len(mats), S)
    return ret


def recurrence_sizes(
    kernel: Kernel | ArrayLike,
    modifiers: tuple[Modifier, ...] | list[Modifier] = (),
    n_strata: int = 1,
) -> tuple[int, int]:
    """Return ``(state_len, trace_rows)`` for a recurrence pipeline."""
    lib = get_lib()
    keep: list[Any] = []
    ck = pack_kernel(kernel, n_strata, keep)
    cm, n_mods = pack_modifiers(modifiers, n_strata, 1, keep)
    st_len = ctypes.c_int32(0)
    tr_rows = ctypes.c_int32(0)
    st = int(
        lib.cr_recurrence_sizes(
            ctypes.byref(st_len),
            ctypes.byref(tr_rows),
            ctypes.byref(ck),
            n_mods,
            cm,
            int(n_strata),
        )
    )
    check_status(st, "cr_recurrence_sizes")
    return int(st_len.value), int(tr_rows.value)


def recurrence_simple(
    gi: ArrayLike,
    rt: ArrayLike,
    history: ArrayLike | None = None,
    coupling: CouplingLike = None,
    add: ArrayLike | None = None,
    *,
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Run a linear or densely coupled fixed-GI renewal recurrence."""
    get_lib()
    gi_arr = as_f64(gi).ravel()
    rt_arr = as_f64(rt)
    is_1d = rt_arr.ndim == 1
    if is_1d:
        rt_mat = as_f64(rt_arr.reshape(1, -1))
    elif rt_arr.ndim == 2:
        rt_mat = rt_arr
    else:
        raise ValueError(f"rt must be 1D or 2D, got {rt_arr.shape}")
    S, T = rt_mat.shape

    c_arr: NDArray[np.float64] | None = None
    if coupling is not None:
        c_arr = as_f64(coupling)
        if c_arr.shape != (S, S):
            raise ValueError(f"coupling shape {c_arr.shape} != ({S}, {S})")

    add_mat: NDArray[np.float64] | None = None
    if add is not None:
        add_arr = as_f64(add)
        add_mat = (
            as_f64(add_arr.reshape(1, -1)) if add_arr.ndim == 1 else add_arr
        )
        if add_mat.shape != (S, T):
            raise ValueError(f"add shape {add_mat.shape} != ({S}, {T})")

    hist_mat, n_hist = _infer_strata_history(history, S)
    exp_shape = (T,) if is_1d else (S, T)
    buf, ret = _prepare_out(out, exp_shape, (S, T))
    _smc.recurrence_simple(
        buf, gi_arr, c_arr, rt_mat, add_mat, hist_mat, n_hist, S, T
    )
    return ret


def recurrence_depletion(
    gi: ArrayLike,
    rt: ArrayLike,
    population: ArrayLike | float,
    history: ArrayLike | None = None,
    coupling: CouplingLike = None,
    add: ArrayLike | None = None,
    form: Literal["hazard", "floor", "truncate"] = "hazard",
    form_param: float = 1.0,
    *,
    out: NDArray[np.float64] | None = None,
    final_pool_out: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Run a single-pool susceptible depletion recurrence.

    Returns ``{"values": ..., "final_pool": ...}``.
    """
    get_lib()
    gi_arr = as_f64(gi).ravel()
    rt_arr = as_f64(rt)
    is_1d = rt_arr.ndim == 1
    rt_mat = as_f64(rt_arr.reshape(1, -1)) if is_1d else rt_arr
    if rt_mat.ndim != 2:
        raise ValueError(f"rt must be 1D or 2D, got {rt_arr.shape}")
    S, T = rt_mat.shape

    pop_arr = as_f64(np.atleast_1d(population)).ravel()
    if pop_arr.size == 1:
        pop_ps = 0
    elif pop_arr.size == S:
        pop_ps = 1
    else:
        raise ValueError(f"population length {pop_arr.size} != 1 or S={S}")

    c_arr: NDArray[np.float64] | None = None
    if coupling is not None:
        c_arr = as_f64(coupling)
        if c_arr.shape != (S, S):
            raise ValueError(f"coupling shape {c_arr.shape} != ({S}, {S})")

    add_mat: NDArray[np.float64] | None = None
    if add is not None:
        add_arr = as_f64(add)
        add_mat = (
            as_f64(add_arr.reshape(1, -1)) if add_arr.ndim == 1 else add_arr
        )
        if add_mat.shape != (S, T):
            raise ValueError(f"add shape {add_mat.shape} != ({S}, {T})")

    hist_mat, n_hist = _infer_strata_history(history, S)
    exp_shape = (T,) if is_1d else (S, T)
    buf, ret = _prepare_out(out, exp_shape, (S, T))
    fp_buf, fp_ret = _prepare_out(final_pool_out, (S,), (S,))
    _smc.recurrence_depletion(
        buf,
        fp_buf,
        gi_arr,
        c_arr,
        pop_arr,
        pop_ps,
        _form_code(form),
        float(form_param),
        rt_mat,
        add_mat,
        hist_mat,
        n_hist,
        S,
        T,
    )
    return {"values": ret, "final_pool": fp_ret}


def recurrence(
    kernel: Kernel | ArrayLike,
    gain: ArrayLike | float | None = 1.0,
    *,
    add: ArrayLike | float | None = None,
    history: ArrayLike | None = None,
    state: ArrayLike | None = None,
    coupling: CouplingLike = None,
    modifiers: tuple[Modifier, ...] | list[Modifier] = (),
    start: int = 1,
    n_times: int | None = None,
    n_strata: int | None = None,
    return_state: bool = False,
    return_pressure: bool = False,
    return_trace: bool = False,
) -> dict[str, NDArray[np.float64]]:
    """Run a composable recurrence pipeline with optional state resumption."""
    lib = get_lib()
    keep: list[Any] = []
    if n_strata is None:
        if gain is not None and np.ndim(gain) == 2:
            n_strata = int(np.asarray(gain).shape[0])
        elif add is not None and np.ndim(add) == 2:
            n_strata = int(np.asarray(add).shape[0])
        elif history is not None and np.ndim(history) == 2:
            n_strata = int(np.asarray(history).shape[0])
        elif coupling is not None:
            n_strata = _coupling_n_strata(coupling)
        else:
            n_strata = 1
    S = int(n_strata)

    if n_times is None:
        if gain is not None and np.ndim(gain) == 2:
            T = int(np.asarray(gain).shape[1]) - int(start) + 1
        elif gain is not None and np.ndim(gain) == 1 and S == 1:
            T = int(np.asarray(gain).shape[0]) - int(start) + 1
        elif add is not None and np.ndim(add) >= 1:
            T = int(np.asarray(add).shape[-1]) - int(start) + 1
        else:
            raise ValueError("Specify n_times when gain/add has no time axis")
    else:
        T = int(n_times)

    ck = pack_kernel(kernel, S, keep)
    cc = pack_coupling(coupling, S, keep)
    cm, n_mods = pack_modifiers(modifiers, S, int(start) + T - 1, keep)
    c_gain = pack_param(gain, S, int(start) + T - 1, keep=keep)
    c_add_val = (
        pack_param(add, S, int(start) + T - 1, keep=keep)
        if add is not None
        else None
    )
    hist_mat, n_hist = _infer_strata_history(history, S)
    st_in = as_f64(state).ravel() if state is not None else None
    st_len, tr_rows = recurrence_sizes(kernel, modifiers, S)
    if st_in is not None and st_in.size != st_len:
        raise ValueError(
            f"state length ({st_in.size}) != expected state_len ({st_len})"
        )

    out = np.empty((S, T), dtype=np.float64, order="F")
    st_out = (
        np.empty(st_len, dtype=np.float64, order="F") if return_state else None
    )
    pr_out = (
        np.empty((S, T), dtype=np.float64, order="F")
        if return_pressure
        else None
    )
    tr_out = (
        np.empty((tr_rows, T), dtype=np.float64, order="F")
        if (return_trace and tr_rows > 0)
        else None
    )

    st = int(
        lib.cr_recurrence_run(
            _dbl_ptr(out, keep),
            _dbl_ptr(st_out, keep),
            _dbl_ptr(pr_out, keep),
            _dbl_ptr(tr_out, keep),
            ctypes.byref(ck),
            ctypes.byref(cc),
            n_mods,
            cm,
            ctypes.byref(c_gain),
            ctypes.byref(c_add_val) if c_add_val is not None else None,
            _dbl_ptr(hist_mat, keep),
            n_hist,
            _dbl_ptr(st_in, keep),
            int(start),
            S,
            T,
        )
    )
    check_status(st, "cr_recurrence_run")
    res: dict[str, NDArray[np.float64]] = {"values": out}
    if st_out is not None:
        res["state"] = st_out
    if pr_out is not None:
        res["pressure"] = pr_out
    if tr_out is not None:
        res["trace"] = tr_out
    return res


def step_particles(
    kernel: Kernel | ArrayLike,
    gain: ArrayLike | float | None = 1.0,
    *,
    add: ArrayLike | float | None = None,
    history: ArrayLike | None = None,
    state: ArrayLike | None = None,
    coupling: CouplingLike = None,
    modifiers: tuple[Modifier, ...] | list[Modifier] = (),
    start: int = 1,
    n_times: int = 1,
    n_strata: int | None = None,
    n_particles: int | None = None,
    return_state: bool = False,
    return_pressure: bool = False,
    return_trace: bool = False,
    out: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Advance ``P`` particle trajectories in C with shared operator setup."""
    get_lib()
    keep: list[Any] = []
    if n_strata is None:
        if history is not None and np.ndim(history) >= 2:
            n_strata = int(np.asarray(history).shape[0])
        elif coupling is not None:
            n_strata = _coupling_n_strata(coupling)
        elif gain is not None and np.ndim(gain) >= 2:
            n_strata = int(np.asarray(gain).shape[0])
        elif add is not None and np.ndim(add) >= 2:
            n_strata = int(np.asarray(add).shape[0])
        else:
            n_strata = 1
    S = int(n_strata)
    T = int(n_times)

    if n_particles is None:
        if state is not None and np.ndim(state) == 2:
            n_particles = int(np.asarray(state).shape[1])
        elif history is not None and np.ndim(history) == 3:
            n_particles = int(np.asarray(history).shape[2])
        elif gain is not None and np.ndim(gain) >= 1:
            n_particles = int(np.asarray(gain).shape[-1])
        elif add is not None and np.ndim(add) >= 1:
            n_particles = int(np.asarray(add).shape[-1])
        else:
            raise ValueError(
                "Specify n_particles when gain/state is not particle-indexed"
            )
    P = int(n_particles)

    stop_t = int(start) + T - 1
    ck = pack_kernel(kernel, S, keep)
    cc = pack_coupling(coupling, S, keep)
    cm, n_mods = pack_modifiers(modifiers, S, stop_t, keep)
    c_gain = pack_param(
        gain, S, stop_t, batch_times=T, n_particles=P, keep=keep
    )
    c_add_val = (
        pack_param(add, S, stop_t, batch_times=T, n_particles=P, keep=keep)
        if add is not None
        else None
    )

    hist_per_p = 0
    if history is None:
        hist_arr = None
        n_hist = 0
    else:
        h_raw = as_f64(history)
        if h_raw.ndim == 3:
            if h_raw.shape[0] != S or h_raw.shape[2] != P:
                raise ValueError(
                    f"3D history shape {h_raw.shape} != ({S}, n_hist, {P})"
                )
            hist_per_p = 1
            hist_arr = h_raw
            n_hist = int(h_raw.shape[1])
        else:
            hist_arr, n_hist = _infer_strata_history(h_raw, S)

    st_in = as_f64(state) if state is not None else None
    st_len, tr_rows = recurrence_sizes(kernel, modifiers, S)
    if st_in is not None and st_in.shape != (st_len, P):
        raise ValueError(
            f"state shape {st_in.shape} != expected ({st_len}, {P})"
        )

    out_buf, out_ret = _prepare_out(out, (S, T, P), (S, T, P))
    st_out = (
        np.empty((st_len, P), dtype=np.float64, order="F")
        if return_state
        else None
    )
    pr_out = (
        np.empty((S, T, P), dtype=np.float64, order="F")
        if return_pressure
        else None
    )
    tr_out = (
        np.empty((tr_rows, T, P), dtype=np.float64, order="F")
        if (return_trace and tr_rows > 0)
        else None
    )

    m_addr = (
        int(ctypes.cast(cm, ctypes.c_void_p).value or 0) if n_mods > 0 else 0
    )
    add_addr = ctypes.addressof(c_add_val) if c_add_val is not None else 0
    _smc.step_particles(
        ctypes.addressof(ck),
        ctypes.addressof(cc),
        m_addr,
        n_mods,
        ctypes.addressof(c_gain),
        add_addr,
        out_buf,
        st_out,
        pr_out,
        tr_out,
        hist_arr,
        n_hist,
        hist_per_p,
        st_in,
        int(start),
        S,
        T,
        P,
        st_len,
        tr_rows,
    )
    res: dict[str, NDArray[np.float64]] = {"values": out_ret}
    if st_out is not None:
        res["state"] = st_out
    if pr_out is not None:
        res["pressure"] = pr_out
    if tr_out is not None:
        res["trace"] = tr_out
    return res


def convolve(
    x: ArrayLike,
    kernel: Kernel | ArrayLike,
    gain: ArrayLike | float | None = 1.0,
    history: ArrayLike | None = None,
    start: int = 1,
    n_times: int | None = None,
    transpose: bool = False,
    *,
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute discrete delay convolution (lag 0 first) or its transpose."""
    lib = get_lib()
    x_arr = as_f64(x)
    is_1d = x_arr.ndim == 1
    x_mat = as_f64(x_arr.reshape(1, -1)) if is_1d else x_arr
    if x_mat.ndim != 2:
        raise ValueError(f"x must be 1D or 2D, got shape {x_arr.shape}")
    S, n_in = x_mat.shape
    T = (n_in - int(start) + 1) if n_times is None else int(n_times)
    if T < 1 or int(start) < 1 or int(start) + T - 1 > n_in:
        raise ValueError(
            f"convolve window start={start}, n_times={T} "
            f"exceeds input length {n_in}"
        )

    hist_mat, n_hist = _infer_strata_history(history, S)
    exp_shape = (T,) if is_1d else (S, T)
    buf, ret = _prepare_out(out, exp_shape, (S, T))

    is_fixed = (
        not kernel.time_varying
        if isinstance(kernel, Kernel)
        else np.ndim(kernel) == 1
    )
    if is_fixed and gain is not None and np.ndim(gain) == 0:
        if isinstance(kernel, Kernel):
            k_arr = as_f64(kernel.weights)
            ps = 1 if kernel.per_stratum else 0
            if ps and (k_arr.ndim != 2 or k_arr.shape[0] != S):
                raise ValueError(
                    f"Per-stratum fixed kernel must be ({S}, L), "
                    f"got {k_arr.shape}"
                )
            if not ps and k_arr.ndim != 1:
                raise ValueError(
                    f"Fixed kernel must be 1D, got shape {k_arr.shape}"
                )
        else:
            k_arr = as_f64(kernel)
            ps = 0
        g_val = float(np.asarray(gain).item())
        _smc.convolve_fixed(
            buf,
            x_mat,
            k_arr,
            ps,
            g_val,
            hist_mat,
            n_hist,
            int(start),
            S,
            T,
            1 if transpose else 0,
        )
        return ret

    keep: list[Any] = []
    ck = pack_kernel(kernel, S, keep)
    c_gain = pack_param(gain, S, int(start) + T - 1, keep=keep)
    st = int(
        lib.cr_convolve(
            _dbl_ptr(buf, keep),
            _dbl_ptr(x_mat, keep),
            ctypes.byref(ck),
            ctypes.byref(c_gain),
            _dbl_ptr(hist_mat, keep),
            n_hist,
            int(start),
            S,
            T,
            1 if transpose else 0,
        )
    )
    check_status(st, "cr_convolve")
    return ret


def contributions(
    x: ArrayLike,
    kernel: Kernel | ArrayLike,
    gain: ArrayLike | float | None = 1.0,
    history: ArrayLike | None = None,
    start: int = 1,
    stop: int | None = None,
    indexing: IndexingKind = "primary",
    *,
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute lag-by-lag reporting triangles or output-time contributions."""
    lib = get_lib()
    x_arr = as_f64(x)
    is_1d = x_arr.ndim == 1
    x_mat = as_f64(x_arr.reshape(1, -1)) if is_1d else x_arr
    if x_mat.ndim != 2:
        raise ValueError(f"x must be 1D or 2D, got shape {x_arr.shape}")
    S, n_in = x_mat.shape
    start_i = int(start)
    stop_i = n_in if stop is None else int(stop)
    if n_in < 1:
        raise ValueError("x must be non-empty")
    if start_i < 1:
        raise ValueError(f"start must be >= 1, got {start_i}")
    if stop_i < start_i:
        raise ValueError(f"stop ({stop_i}) must be >= start ({start_i})")
    if indexing not in ("primary", "secondary"):
        raise ValueError(
            f"indexing must be 'primary' or 'secondary', got {indexing!r}"
        )
    is_pri = 1 if indexing == "primary" else 0
    if is_pri and n_in < start_i:
        raise ValueError(
            f"x length ({n_in}) must be >= start ({start_i}) for primary "
            "indexing"
        )

    hist_mat, n_hist = _infer_strata_history(history, S)
    ncols = (
        (min(stop_i, n_in) - start_i + 1) if is_pri else (stop_i - start_i + 1)
    )

    is_fixed = (
        not kernel.time_varying
        if isinstance(kernel, Kernel)
        else np.ndim(kernel) == 1
    )
    if is_fixed and gain is not None and np.ndim(gain) == 0:
        if isinstance(kernel, Kernel):
            k_arr = as_f64(kernel.weights)
            ps = 1 if kernel.per_stratum else 0
            if ps and (k_arr.ndim != 2 or k_arr.shape[0] != S):
                raise ValueError(
                    f"Per-stratum fixed kernel must be ({S}, L), "
                    f"got {k_arr.shape}"
                )
            if not ps and k_arr.ndim != 1:
                raise ValueError(
                    f"Fixed kernel must be 1D, got shape {k_arr.shape}"
                )
            n_lags = int(k_arr.shape[1] if ps else k_arr.shape[0])
        else:
            k_arr = as_f64(kernel)
            ps = 0
            n_lags = int(k_arr.shape[0])
        exp_shape = (n_lags, ncols) if is_1d else (S, n_lags, ncols)
        buf, ret = _prepare_out(out, exp_shape, (S, n_lags, ncols))
        g_val = float(np.asarray(gain).item())
        _smc.contributions_fixed(
            buf,
            x_mat,
            n_in,
            k_arr,
            ps,
            g_val,
            hist_mat,
            n_hist,
            int(start),
            stop_i,
            S,
            is_pri,
        )
        return ret

    keep: list[Any] = []
    ck = pack_kernel(kernel, S, keep)
    c_gain = pack_param(gain, S, stop_i, keep=keep)
    exp_shape = (ck.n_lags, ncols) if is_1d else (S, ck.n_lags, ncols)
    buf, ret = _prepare_out(out, exp_shape, (S, ck.n_lags, ncols))
    st = int(
        lib.cr_contributions(
            _dbl_ptr(buf, keep),
            _dbl_ptr(x_mat, keep),
            n_in,
            ctypes.byref(ck),
            ctypes.byref(c_gain),
            _dbl_ptr(hist_mat, keep),
            n_hist,
            int(start),
            stop_i,
            S,
            is_pri,
        )
    )
    check_status(st, "cr_contributions")
    return ret


def table_contributions(
    table: ArrayLike,
    start: int = 1,
    stop: int | None = None,
) -> NDArray[np.float64]:
    """Truncate a reporting triangle at assessment time ``stop``."""
    lib = get_lib()
    keep: list[Any] = []
    t_arr = as_f64(table)
    is_2d = t_arr.ndim == 2
    t_3d = (
        as_f64(t_arr.reshape(1, t_arr.shape[0], t_arr.shape[1]))
        if is_2d
        else t_arr
    )
    if t_3d.ndim != 3:
        raise ValueError(f"table must be 2D or 3D, got shape {t_arr.shape}")
    S, n_lags, n_in = t_3d.shape
    start_i = int(start)
    stop_i = n_in if stop is None else int(stop)
    if n_lags < 1 or n_in < 1:
        raise ValueError("table must have positive lag and time dimensions")
    if start_i < 1:
        raise ValueError(f"start must be >= 1, got {start_i}")
    if stop_i < start_i:
        raise ValueError(f"stop ({stop_i}) must be >= start ({start_i})")
    if n_in < start_i:
        raise ValueError(
            f"table time dimension ({n_in}) must be >= start ({start_i})"
        )
    ncols = min(stop_i, n_in) - start_i + 1

    out = np.empty((S, n_lags, ncols), dtype=np.float64, order="F")
    st = int(
        lib.cr_table_contributions(
            _dbl_ptr(out, keep),
            _dbl_ptr(t_3d, keep),
            n_lags,
            n_in,
            int(start),
            stop_i,
            S,
        )
    )
    check_status(st, "cr_table_contributions")
    return out[0] if is_2d else out


def window_sums(
    x: ArrayLike,
    ends: ArrayLike,
    firsts: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Sum ``x`` over inclusive windows defined by ``ends`` and ``firsts``."""
    lib = get_lib()
    keep: list[Any] = []
    x_arr = as_f64(x)
    is_1d = x_arr.ndim == 1
    x_mat = as_f64(x_arr.reshape(1, -1)) if is_1d else x_arr
    if x_mat.ndim != 2:
        raise ValueError(f"x must be 1D or 2D, got shape {x_arr.shape}")
    S, T = x_mat.shape

    ends_arr = np.asfortranarray(ends, dtype=np.int32).ravel()
    firsts_arr = (
        np.asfortranarray(firsts, dtype=np.int32).ravel()
        if firsts is not None
        else None
    )
    n_win = int(ends_arr.size)
    if firsts_arr is not None and firsts_arr.size != n_win:
        raise ValueError(
            f"firsts length ({firsts_arr.size}) != ends length ({n_win})"
        )

    out = np.empty((S, n_win), dtype=np.float64, order="F")
    st = int(
        lib.cr_window_sums(
            _dbl_ptr(out, keep),
            _dbl_ptr(x_mat, keep),
            _i32_ptr(firsts_arr, keep),
            _i32_ptr(ends_arr, keep),
            n_win,
            S,
            T,
        )
    )
    check_status(st, "cr_window_sums")
    return out[0] if is_1d else out


def growth(
    gi: ArrayLike,
    r0: ArrayLike | float = 1.0,
    *,
    coupling: CouplingLike = None,
    initial_infections: float = 1.0,
    n_history: int | None = None,
) -> dict[str, Any]:
    """Solve the Euler-Lotka growth rate and optional seed history."""
    lib = get_lib()
    keep: list[Any] = []
    gi_arr = as_f64(gi).ravel()
    n_lags = int(gi_arr.size)
    n_hist = n_lags if n_history is None else int(n_history)

    r0_arr = as_f64(np.atleast_1d(r0)).ravel()
    if coupling is not None:
        c_arr = as_f64(coupling)
        if c_arr.ndim != 2 or c_arr.shape[0] != c_arr.shape[1]:
            raise ValueError("coupling must be a square S x S matrix")
        S = int(c_arr.shape[0])
        if r0_arr.size == 1:
            r0_vec = np.full(S, float(r0_arr[0]), dtype=np.float64)
        elif r0_arr.size == S:
            r0_vec = r0_arr
        else:
            raise ValueError(f"r0 length {r0_arr.size} != 1 or S={S}")
        rate_out = np.empty(1, dtype=np.float64, order="F")
        prof_out: NDArray[np.float64] | None = np.empty(
            S, dtype=np.float64, order="F"
        )
        coup_ptr = _dbl_ptr(c_arr, keep)
    else:
        S = int(r0_arr.size)
        r0_vec = r0_arr
        rate_out = np.empty(S, dtype=np.float64, order="F")
        prof_out = None
        coup_ptr = ctypes.POINTER(ctypes.c_double)()

    hist_out = (
        np.empty((S, n_hist), dtype=np.float64, order="F")
        if n_hist > 0
        else None
    )
    st = int(
        lib.cr_growth(
            _dbl_ptr(rate_out, keep),
            _dbl_ptr(prof_out, keep),
            _dbl_ptr(hist_out, keep),
            _dbl_ptr(gi_arr, keep),
            n_lags,
            coup_ptr,
            _dbl_ptr(r0_vec, keep),
            float(initial_infections),
            n_hist,
            S,
        )
    )
    check_status(st, "cr_growth")
    res: dict[str, Any] = {
        "rate": float(rate_out[0]) if rate_out.size == 1 else rate_out
    }
    if prof_out is not None:
        res["profile"] = prof_out
    if hist_out is not None:
        res["history"] = (
            hist_out[0] if (S == 1 and coupling is None) else hist_out
        )
    return res
