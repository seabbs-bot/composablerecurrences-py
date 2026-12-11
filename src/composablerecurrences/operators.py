from __future__ import annotations

import ctypes
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
            if w.shape != (n_strata,) or np.any(w <= 0.0):
                raise ValueError("weights must have positive length n_strata")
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
        if w.shape != (n_strata,) or np.any(w <= 0.0):
            raise ValueError("weights must have positive length n_strata")
        w = w / w.sum()
        return np.asfortranarray(np.tile(w, (n_strata, 1)))
    raise ValueError(f"Unknown mixing mode: {mixing!r}")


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
) -> NDArray[np.float64]:
    """Run a linear or densely coupled fixed-GI renewal recurrence."""
    lib = get_lib()
    keep: list[Any] = []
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

    coup_ptr = ctypes.POINTER(ctypes.c_double)()
    if coupling is not None:
        c_arr = as_f64(coupling)
        if c_arr.shape != (S, S):
            raise ValueError(f"coupling shape {c_arr.shape} != ({S}, {S})")
        coup_ptr = _dbl_ptr(c_arr, keep)

    add_ptr = ctypes.POINTER(ctypes.c_double)()
    if add is not None:
        add_arr = as_f64(add)
        add_mat = (
            as_f64(add_arr.reshape(1, -1)) if add_arr.ndim == 1 else add_arr
        )
        if add_mat.shape != (S, T):
            raise ValueError(f"add shape {add_mat.shape} != ({S}, {T})")
        add_ptr = _dbl_ptr(add_mat, keep)

    hist_mat, n_hist = _infer_strata_history(history, S)
    out = np.empty((S, T), dtype=np.float64, order="F")
    st = int(
        lib.cr_recurrence_simple(
            _dbl_ptr(out, keep),
            _dbl_ptr(gi_arr, keep),
            int(gi_arr.size),
            coup_ptr,
            _dbl_ptr(rt_mat, keep),
            add_ptr,
            _dbl_ptr(hist_mat, keep),
            n_hist,
            S,
            T,
        )
    )
    check_status(st, "cr_recurrence_simple")
    return out[0] if is_1d else out


def recurrence_depletion(
    gi: ArrayLike,
    rt: ArrayLike,
    population: ArrayLike | float,
    history: ArrayLike | None = None,
    coupling: CouplingLike = None,
    add: ArrayLike | None = None,
    form: Literal["hazard", "floor", "truncate"] = "hazard",
    form_param: float = 1.0,
) -> dict[str, NDArray[np.float64]]:
    """Run a single-pool susceptible depletion recurrence.

    Returns ``{"values": ..., "final_pool": ...}``.
    """
    lib = get_lib()
    keep: list[Any] = []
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

    coup_ptr = ctypes.POINTER(ctypes.c_double)()
    if coupling is not None:
        c_arr = as_f64(coupling)
        if c_arr.shape != (S, S):
            raise ValueError(f"coupling shape {c_arr.shape} != ({S}, {S})")
        coup_ptr = _dbl_ptr(c_arr, keep)

    add_ptr = ctypes.POINTER(ctypes.c_double)()
    if add is not None:
        add_arr = as_f64(add)
        add_mat = (
            as_f64(add_arr.reshape(1, -1)) if add_arr.ndim == 1 else add_arr
        )
        if add_mat.shape != (S, T):
            raise ValueError(f"add shape {add_mat.shape} != ({S}, {T})")
        add_ptr = _dbl_ptr(add_mat, keep)

    hist_mat, n_hist = _infer_strata_history(history, S)
    out = np.empty((S, T), dtype=np.float64, order="F")
    final_pool = np.empty(S, dtype=np.float64, order="F")
    st = int(
        lib.cr_recurrence_depletion(
            _dbl_ptr(out, keep),
            _dbl_ptr(final_pool, keep),
            _dbl_ptr(gi_arr, keep),
            int(gi_arr.size),
            coup_ptr,
            _dbl_ptr(pop_arr, keep),
            pop_ps,
            _form_code(form),
            float(form_param),
            _dbl_ptr(rt_mat, keep),
            add_ptr,
            _dbl_ptr(hist_mat, keep),
            n_hist,
            S,
            T,
        )
    )
    check_status(st, "cr_recurrence_depletion")
    return {
        "values": out[0] if is_1d else out,
        "final_pool": final_pool,
    }


def recurrence(
    kernel: Kernel | ArrayLike,
    gain: ArrayLike | float = 1.0,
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
        if history is not None and np.ndim(history) == 2:
            n_strata = int(np.asarray(history).shape[0])
        elif np.ndim(gain) == 2:
            n_strata = int(np.asarray(gain).shape[0])
        elif coupling is not None:
            n_strata = _coupling_n_strata(coupling)
        else:
            n_strata = 1
    S = int(n_strata)

    if n_times is None:
        if np.ndim(gain) == 2:
            T = int(np.asarray(gain).shape[1]) - int(start) + 1
        elif np.ndim(gain) == 1 and S == 1:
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
    gain: ArrayLike | float = 1.0,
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
) -> dict[str, NDArray[np.float64]]:
    """Advance ``P`` particle trajectories in C with shared operator setup."""
    lib = get_lib()
    keep: list[Any] = []
    if n_strata is None:
        if state is not None and np.ndim(state) == 2:
            n_strata = 1 if coupling is None else _coupling_n_strata(coupling)
        elif np.ndim(gain) >= 2:
            n_strata = int(np.asarray(gain).shape[0])
        elif coupling is not None:
            n_strata = _coupling_n_strata(coupling)
        else:
            n_strata = 1
    S = int(n_strata)
    T = int(n_times)

    if n_particles is None:
        if state is not None and np.ndim(state) == 2:
            n_particles = int(np.asarray(state).shape[1])
        elif np.ndim(gain) >= 1:
            n_particles = int(np.asarray(gain).shape[-1])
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

    out = np.empty((S, T, P), dtype=np.float64, order="F")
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

    st = int(
        lib.cr_recurrence_step_particles(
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
            _dbl_ptr(hist_arr, keep),
            n_hist,
            hist_per_p,
            _dbl_ptr(st_in, keep),
            int(start),
            S,
            T,
            P,
        )
    )
    check_status(st, "cr_recurrence_step_particles")
    res: dict[str, NDArray[np.float64]] = {"values": out}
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
    gain: ArrayLike | float = 1.0,
    history: ArrayLike | None = None,
    start: int = 1,
    n_times: int | None = None,
    transpose: bool = False,
) -> NDArray[np.float64]:
    """Discrete delay convolution (lag 0 first) or forward-reading transpose."""
    lib = get_lib()
    keep: list[Any] = []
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

    ck = pack_kernel(kernel, S, keep)
    c_gain = pack_param(gain, S, int(start) + T - 1, keep=keep)
    hist_mat, n_hist = _infer_strata_history(history, S)

    out = np.empty((S, T), dtype=np.float64, order="F")
    st = int(
        lib.cr_convolve(
            _dbl_ptr(out, keep),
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
    return out[0] if is_1d else out


def contributions(
    x: ArrayLike,
    kernel: Kernel | ArrayLike,
    gain: ArrayLike | float = 1.0,
    history: ArrayLike | None = None,
    start: int = 1,
    stop: int | None = None,
    indexing: IndexingKind = "primary",
) -> NDArray[np.float64]:
    """Lag-by-lag expected reporting triangle or output-time contributions."""
    lib = get_lib()
    keep: list[Any] = []
    x_arr = as_f64(x)
    is_1d = x_arr.ndim == 1
    x_mat = as_f64(x_arr.reshape(1, -1)) if is_1d else x_arr
    if x_mat.ndim != 2:
        raise ValueError(f"x must be 1D or 2D, got shape {x_arr.shape}")
    S, n_in = x_mat.shape
    stop_i = n_in if stop is None else int(stop)

    ck = pack_kernel(kernel, S, keep)
    c_gain = pack_param(gain, S, stop_i, keep=keep)
    hist_mat, n_hist = _infer_strata_history(history, S)
    is_pri = 1 if indexing == "primary" else 0
    ncols = (
        (min(stop_i, n_in) - int(start) + 1)
        if is_pri
        else (stop_i - int(start) + 1)
    )

    out = np.empty((S, ck.n_lags, ncols), dtype=np.float64, order="F")
    st = int(
        lib.cr_contributions(
            _dbl_ptr(out, keep),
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
    return out[0] if is_1d else out


def table_contributions(
    table: ArrayLike,
    start: int = 1,
    stop: int | None = None,
) -> NDArray[np.float64]:
    """Right-truncate a reporting triangle at assessment time ``stop``."""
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
    stop_i = n_in if stop is None else int(stop)
    ncols = min(stop_i, n_in) - int(start) + 1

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
