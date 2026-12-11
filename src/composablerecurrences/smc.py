from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

import composablerecurrences._smc as _smc

from ._loader import get_lib
from .modifiers import (
    ModDepletion,
    Modifier,
    as_f64,
    pack_coupling,
    pack_kernel,
    pack_modifiers,
)
from .operators import growth, mixing_matrix, recurrence_sizes

THETA_NAMES: tuple[str, str, str, str] = (
    "sigma_global",
    "sigma_local",
    "phi",
    "dispersion",
)


@dataclass(frozen=True)
class SmcSpec:
    """Internal specification retained on a fit for online updates."""

    gi: NDArray[np.float64]
    delay_w: NDArray[np.float64]
    coupling: NDArray[np.float64]
    population: NDArray[np.float64] | None
    sigma_global: float
    sigma_local: float
    phi: float
    r0: NDArray[np.float64]
    init_sd: float
    dispersion: float
    rho: NDArray[np.float64]
    ess_threshold: float
    nowcast_draws: int
    seed: int


@dataclass
class SmcFit:
    """Result from sequential Monte Carlo filtering via :func:`smc`."""

    log_likelihood: float
    ess: NDArray[np.float64]
    rt_draws: NDArray[np.float64]
    infections_draws: NDArray[np.float64]
    reported_draws: NDArray[np.float64]
    nowcast_draws: NDArray[np.float64] | None
    final_state: NDArray[np.float64] | None
    final_log_rt: NDArray[np.float64]
    final_delay_tail: NDArray[np.float64] | None
    n_strata: int
    n_times: int
    n_particles: int
    obs_mode: int
    obs_cases: NDArray[np.float64] | None
    obs_tri: NDArray[np.float64] | None
    spec: SmcSpec = field(repr=False)

    def summary(
        self, quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
    ) -> dict[str, Any]:
        """Summarise posterior trajectories across particles.

        Parameters
        ----------
        quantiles
            Quantile levels in ``[0, 1]`` computed across particles.

        Returns
        -------
        dict[str, Any]
            Dictionary with ``rt``, ``infections``, ``reported``, and (when
            available) ``nowcast`` arrays of shape ``(len(quantiles), S, T)``,
            plus ``ess`` and ``log_likelihood``.
        """
        q = np.asarray(quantiles, dtype=np.float64)
        out: dict[str, Any] = {
            "rt": np.quantile(self.rt_draws, q, axis=2),
            "infections": np.quantile(self.infections_draws, q, axis=2),
            "reported": np.quantile(self.reported_draws, q, axis=2),
            "ess": self.ess.copy(),
            "log_likelihood": np.array([self.log_likelihood], dtype=np.float64),
        }
        if self.nowcast_draws is not None and self.nowcast_draws.size > 0:
            out["nowcast"] = np.quantile(self.nowcast_draws, q, axis=2)
        return out

    def update(
        self,
        new_observations: ArrayLike,
        *,
        obs_type: Literal["cases", "triangle"] = "cases",
        imports: ArrayLike | None = None,
        nowcast_draws: int | None = None,
        seed: int | None = None,
    ) -> SmcFit:
        """Advance an existing fit with newly observed data.

        See :func:`update` for details.
        """
        return update(
            self,
            new_observations,
            obs_type=obs_type,
            imports=imports,
            nowcast_draws=nowcast_draws,
            seed=seed,
        )


@dataclass
class Smc2Fit(SmcFit):
    """Result from SMC2 parameter and trajectory inference via :func:`smc2`."""

    log_evidence: float = 0.0
    outer_ess: float = 0.0
    accept_rate: float = float("nan")
    theta_draws: NDArray[np.float64] = field(
        default_factory=lambda: np.empty((4, 0), dtype=np.float64)
    )
    particle_log_likelihood: NDArray[np.float64] = field(
        default_factory=lambda: np.empty((0,), dtype=np.float64)
    )
    initial_n_particles: int = 0
    n_expansions: int = 0

    def summary(
        self, quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
    ) -> dict[str, Any]:
        """Summarise SMC2 parameter posteriors and state trajectories."""
        base = super().summary(quantiles=quantiles)
        q = np.asarray(quantiles, dtype=np.float64)
        theta_q = np.quantile(self.theta_draws, q, axis=1)
        base["theta"] = {
            name: theta_q[:, idx] for idx, name in enumerate(THETA_NAMES)
        }
        base["theta_mean"] = {
            name: float(np.mean(self.theta_draws[idx, :]))
            for idx, name in enumerate(THETA_NAMES)
        }
        base["log_evidence"] = float(self.log_evidence)
        base["outer_ess"] = float(self.outer_ess)
        base["accept_rate"] = float(self.accept_rate)
        base["n_expansions"] = int(self.n_expansions)
        return base


def _validate_nonneg_nan_ok(arr: NDArray[np.float64], name: str) -> None:
    finite = np.isfinite(arr)
    if np.any(~finite & ~np.isnan(arr)):
        raise ValueError(f"{name} contains infinite values")
    if np.any(arr[finite] < 0.0):
        raise ValueError(f"{name} must be non-negative")


def _parse_observations(
    observations: ArrayLike, obs_type: Literal["cases", "triangle"]
) -> tuple[
    int, int, int, NDArray[np.float64] | None, NDArray[np.float64] | None
]:
    arr = as_f64(observations)
    _validate_nonneg_nan_ok(arr, "observations")
    if obs_type == "cases":
        if arr.ndim == 1:
            if arr.size < 1:
                raise ValueError("Case observations must be non-empty")
            mat = np.asfortranarray(arr.reshape(1, -1))
            return 0, 1, int(mat.shape[1]), mat, None
        if arr.ndim == 2:
            if arr.shape[0] < 1 or arr.shape[1] < 1:
                raise ValueError("Case observations must have shape >= (1, 1)")
            return 0, int(arr.shape[0]), int(arr.shape[1]), arr, None
        raise ValueError(f"Case observations must be 1D or 2D, got {arr.ndim}D")
    if obs_type == "triangle":
        if arr.ndim == 2:
            if arr.shape[0] < 1 or arr.shape[1] < 1:
                raise ValueError("Triangle observations must have dims >= 1")
            tri = np.asfortranarray(arr.reshape(1, arr.shape[0], arr.shape[1]))
            return 1, 1, int(tri.shape[2]), None, tri
        if arr.ndim == 3:
            if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 1:
                raise ValueError("Triangle observations must have dims >= 1")
            return 1, int(arr.shape[0]), int(arr.shape[2]), None, arr
        raise ValueError(
            f"Triangle observations must be 2D or 3D, got {arr.ndim}D"
        )
    raise ValueError(f"Unsupported obs_type: {obs_type!r}")


def _parse_delay(
    delay: ArrayLike,
    n_strata: int,
    obs_mode: int,
    obs_tri: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    arr = np.asarray(delay, dtype=np.float64)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("delay must contain finite non-negative weights")
    if arr.ndim == 1:
        if arr.size < 1:
            raise ValueError("delay must be non-empty")
        mat = np.asfortranarray(np.tile(arr.reshape(1, -1), (n_strata, 1)))
    elif arr.ndim == 2:
        if arr.shape[0] != n_strata or arr.shape[1] < 1:
            raise ValueError(
                f"delay rows ({arr.shape[0]}) must match S ({n_strata})"
            )
        mat = np.asfortranarray(arr)
    else:
        raise ValueError(f"delay must be 1D or 2D, got {arr.ndim}D")
    if np.any(np.sum(mat, axis=1) <= 0.0):
        raise ValueError("Each row of delay must sum to a positive value")
    if (
        obs_mode == 1
        and obs_tri is not None
        and obs_tri.shape[1] != mat.shape[1]
    ):
        raise ValueError(
            f"Triangle lag dimension ({obs_tri.shape[1]}) must match "
            f"delay length ({mat.shape[1]})"
        )
    return mat


def _expand_stratum(
    val: ArrayLike, n_strata: int, name: str, *, upper: float = np.inf
) -> NDArray[np.float64]:
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.size == 1:
        arr = np.full(n_strata, float(arr[0]), dtype=np.float64)
    elif arr.size != n_strata:
        raise ValueError(
            f"{name} length ({arr.size}) must be 1 or S ({n_strata})"
        )
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0) or np.any(arr > upper):
        raise ValueError(f"{name} must lie in (0, {upper}]")
    return np.asfortranarray(arr)


def _estimate_seed_scale(
    obs_mode: int,
    obs_cases: NDArray[np.float64] | None,
    obs_tri: NDArray[np.float64] | None,
    rho: NDArray[np.float64],
) -> NDArray[np.float64]:
    if obs_mode == 0 and obs_cases is not None:
        w = min(5, obs_cases.shape[1])
        win = obs_cases[:, :w]
        cnt = np.sum(np.isfinite(win), axis=1)
        tot = np.nansum(win, axis=1)
        m = np.where(cnt > 0, tot / np.maximum(cnt, 1), 1.0)
    elif obs_tri is not None:
        w = min(5, obs_tri.shape[2])
        col_sums = np.nansum(obs_tri[:, :, :w], axis=1)
        m = np.mean(col_sums, axis=1)
    else:
        m = np.ones(rho.shape[0], dtype=np.float64)
    bad = ~np.isfinite(m) | (m <= 0.0)
    m = np.where(bad, 1.0, m)
    return np.maximum(m / rho, 1.0)


def _prepare_history(
    history: ArrayLike | None,
    n_strata: int,
    obs_mode: int,
    obs_cases: NDArray[np.float64] | None,
    obs_tri: NDArray[np.float64] | None,
    rho: NDArray[np.float64],
    gi: NDArray[np.float64],
    l_delay: int,
    r0: NDArray[np.float64],
    coupling: NDArray[np.float64],
    init_state: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64] | None, int]:
    if init_state is not None:
        return None, 0
    if history is None:
        init_tot = _estimate_seed_scale(obs_mode, obs_cases, obs_tri, rho)
        n_seed = max(int(gi.size), int(l_delay) - 1)
        gr = growth(
            gi=gi,
            r0=r0,
            coupling=coupling,
            initial_infections=float(np.sum(init_tot)),
            n_history=n_seed,
        )
        hist = np.asfortranarray(gr["history"], dtype=np.float64)
        if hist.ndim == 1:
            hist = np.asfortranarray(hist.reshape(1, -1))
        return hist, int(hist.shape[1])
    arr = as_f64(history)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("history must contain finite non-negative values")
    if arr.ndim == 1:
        if arr.size < 1:
            raise ValueError("history must be non-empty")
        hist = np.asfortranarray(np.tile(arr.reshape(1, -1), (n_strata, 1)))
    elif arr.ndim == 2:
        if arr.shape[0] != n_strata or arr.shape[1] < 1:
            raise ValueError(
                f"history shape {arr.shape} invalid for S={n_strata}"
            )
        hist = arr
    else:
        raise ValueError(f"history must be 1D or 2D, got {arr.ndim}D")
    return hist, int(hist.shape[1])


def _prepare_imports(
    imports: ArrayLike | None,
    n_strata: int,
    start_time: int,
    n_times: int,
) -> NDArray[np.float64] | None:
    if imports is None:
        return None
    arr = as_f64(imports)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("imports must contain finite non-negative values")
    if arr.ndim == 1:
        imp = np.asfortranarray(np.tile(arr.reshape(1, -1), (n_strata, 1)))
    elif arr.ndim == 2:
        if arr.shape[0] != n_strata:
            raise ValueError(
                f"imports rows ({arr.shape[0]}) must match S ({n_strata})"
            )
        imp = arr
    else:
        raise ValueError(f"imports must be 1D or 2D, got {arr.ndim}D")
    req_cols = start_time + n_times - 1
    if imp.shape[1] < req_cols:
        raise ValueError(
            f"imports must have at least {req_cols} columns, got {imp.shape[1]}"
        )
    return imp


def _resolve_coupling(
    mixing: str | ArrayLike, n_strata: int
) -> NDArray[np.float64]:
    if isinstance(mixing, str):
        aliases: dict[str, Literal["independent", "assortative", "uniform"]] = {
            "homogeneous": "uniform",
            "uniform": "uniform",
            "isolated": "independent",
            "independent": "independent",
            "assortative": "assortative",
        }
        kind = aliases.get(mixing.lower())
        if kind is None:
            raise ValueError(f"Unknown mixing preset: {mixing!r}")
        return mixing_matrix(n_strata, mixing=kind)
    mat = as_f64(mixing)
    if mat.ndim != 2 or mat.shape != (n_strata, n_strata):
        raise ValueError(
            f"Custom mixing matrix must have shape ({n_strata}, {n_strata}), "
            f"got {mat.shape}"
        )
    return mat


def _fn_ptrs() -> tuple[int, int, int]:
    lib = get_lib()
    return (
        int(ctypes.cast(lib.cr_recurrence_sizes, ctypes.c_void_p).value or 0),
        int(
            ctypes.cast(lib.cr_recurrence_step_particles, ctypes.c_void_p).value
            or 0
        ),
        int(ctypes.cast(lib.cr_contributions, ctypes.c_void_p).value or 0),
    )


def _resolve_delay_tail(
    init_dtail: NDArray[np.float64] | None,
    obs_mode: int,
    l_delay: int,
    n_init_hist: int,
) -> int:
    if init_dtail is not None:
        return int(init_dtail.shape[1])
    if obs_mode == 0:
        return min(max(l_delay - 1, 0), n_init_hist)
    return 0


def _pad_triangle_for_tail(
    obs_tri: NDArray[np.float64] | None,
    n_delay_tail: int,
) -> NDArray[np.float64] | None:
    if obs_tri is None or n_delay_tail <= 0:
        return obs_tri
    pad = np.full(
        (obs_tri.shape[0], obs_tri.shape[1], n_delay_tail),
        np.nan,
        dtype=np.float64,
        order="F",
    )
    return np.asfortranarray(np.concatenate((pad, obs_tri), axis=2))


def _prepare_pf_inputs(
    observations: ArrayLike,
    gi: ArrayLike,
    delay: ArrayLike,
    obs_type: Literal["cases", "triangle"],
    n_particles: int,
    mixing: str | ArrayLike,
    population: ArrayLike | None,
    r0: ArrayLike,
    ascertainment: ArrayLike,
    history: ArrayLike | None,
    imports: ArrayLike | None,
    ess_threshold: float,
    start_time: int,
    init_state: NDArray[np.float64] | None,
    init_lrt: NDArray[np.float64] | None,
    init_dtail: NDArray[np.float64] | None,
) -> dict[str, Any]:
    gi_arr = np.asarray(gi, dtype=np.float64).ravel()
    if gi_arr.size < 1 or np.any(~np.isfinite(gi_arr)) or np.any(gi_arr < 0.0):
        raise ValueError("gi must be non-empty finite non-negative weights")
    if not (np.sum(gi_arr) > 0.0):
        raise ValueError("gi must have positive sum")

    obs_mode, n_strata, n_times, obs_cases, obs_tri_raw = _parse_observations(
        observations, obs_type
    )
    delay_w = _parse_delay(delay, n_strata, obs_mode, obs_tri_raw)
    l_delay = int(delay_w.shape[1])
    coup_mat = _resolve_coupling(mixing, n_strata)

    if n_particles < 2:
        raise ValueError(f"n_particles must be >= 2, got {n_particles}")
    if not (0.0 <= ess_threshold <= 1.0):
        raise ValueError(
            f"ess_threshold must lie in [0, 1], got {ess_threshold}"
        )

    r0_vec = _expand_stratum(r0, n_strata, "r0")
    mu_log_r = np.asfortranarray(np.log(r0_vec), dtype=np.float64)
    rho_vec = _expand_stratum(
        ascertainment, n_strata, "ascertainment", upper=1.0
    )

    pop_vec: NDArray[np.float64] | None = None
    mods: list[Modifier] = []
    if population is not None:
        pop_vec = _expand_stratum(population, n_strata, "population")
        mods.append(ModDepletion(population=pop_vec))

    hist_mat, n_init_hist = _prepare_history(
        history,
        n_strata,
        obs_mode,
        obs_cases,
        obs_tri_raw,
        rho_vec,
        gi_arr,
        l_delay,
        r0_vec,
        coup_mat,
        init_state,
    )
    n_delay_tail = _resolve_delay_tail(
        init_dtail, obs_mode, l_delay, n_init_hist
    )
    obs_tri = _pad_triangle_for_tail(obs_tri_raw, n_delay_tail)
    imp_mat = _prepare_imports(imports, n_strata, start_time, n_times)

    state_len, _ = recurrence_sizes(gi_arr, modifiers=mods, n_strata=n_strata)
    keep_tail = min(max(l_delay - 1, 0), n_delay_tail + n_times)
    if init_state is not None and init_state.shape != (
        state_len,
        int(n_particles),
    ):
        raise ValueError(
            f"init_state shape {init_state.shape} != "
            f"({state_len}, {n_particles})"
        )
    if init_lrt is not None and init_lrt.shape != (
        n_strata,
        int(n_particles),
    ):
        raise ValueError(
            f"init_lrt shape {init_lrt.shape} != ({n_strata}, {n_particles})"
        )
    if init_dtail is not None and init_dtail.shape != (
        n_strata,
        n_delay_tail,
        int(n_particles),
    ):
        raise ValueError(
            f"init_dtail shape {init_dtail.shape} != "
            f"({n_strata}, {n_delay_tail}, {n_particles})"
        )

    return {
        "S": n_strata,
        "T": n_times,
        "P": int(n_particles),
        "L_d": l_delay,
        "state_len": int(state_len),
        "keep_tail": int(keep_tail),
        "start_time": int(start_time),
        "n_init_hist": int(n_init_hist),
        "n_delay_tail": int(n_delay_tail),
        "obs_mode": int(obs_mode),
        "gi": gi_arr,
        "delay_w": delay_w,
        "coup_mat": coup_mat,
        "pop_vec": pop_vec,
        "mods": mods,
        "r0_vec": r0_vec,
        "rho_vec": rho_vec,
        "obs_cases": obs_cases,
        "obs_tri": obs_tri,
        "obs_tri_raw": obs_tri_raw,
        "imp_mat": imp_mat,
        "hist_mat": hist_mat,
        "mu_log_r": mu_log_r,
    }


def _alloc_pf_outputs(
    prep: dict[str, Any], n_nc: int, n_alloc_p: int | None = None
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64],
    NDArray[np.float64] | None,
]:
    n_strata = prep["S"]
    n_times = prep["T"]
    n_particles = prep["P"] if n_alloc_p is None else int(n_alloc_p)
    state_len = prep["state_len"]
    keep_tail = prep["keep_tail"]

    ess = np.empty((n_times,), dtype=np.float64, order="F")
    rt_draws = np.empty(
        (n_strata, n_times, n_particles), dtype=np.float64, order="F"
    )
    inf_draws = np.empty(
        (n_strata, n_times, n_particles), dtype=np.float64, order="F"
    )
    rep_draws = np.empty(
        (n_strata, n_times, n_particles), dtype=np.float64, order="F"
    )
    n_nc_eff = min(int(n_nc), n_particles) if n_nc > 0 and n_times > 0 else 0
    nc_draws = (
        np.empty((n_strata, n_times, n_nc_eff), dtype=np.float64, order="F")
        if n_nc_eff > 0
        else None
    )
    final_state = (
        np.empty((state_len, n_particles), dtype=np.float64, order="F")
        if state_len > 0
        else None
    )
    final_lrt = np.empty((n_strata, n_particles), dtype=np.float64, order="F")
    final_dtail = (
        np.empty(
            (n_strata, keep_tail, n_particles), dtype=np.float64, order="F"
        )
        if keep_tail > 0
        else None
    )
    return (
        ess,
        rt_draws,
        inf_draws,
        rep_draws,
        nc_draws,
        final_state,
        final_lrt,
        final_dtail,
    )


def _pack_spec_and_in(
    prep: dict[str, Any],
    init_state: NDArray[np.float64] | None,
    init_lrt: NDArray[np.float64] | None,
    init_dtail: NDArray[np.float64] | None,
    n_nc: int,
    seed: int,
    keep: list[Any],
) -> tuple[
    tuple[int, ...],
    tuple[NDArray[np.float64] | None, ...],
]:
    c_gi = pack_kernel(prep["gi"], prep["S"], keep)
    c_coup = pack_coupling(prep["coup_mat"], prep["S"], keep)
    c_mods, n_mods = pack_modifiers(prep["mods"], prep["S"], prep["T"], keep)
    keep.extend((c_gi, c_coup))
    if c_mods is not None:
        keep.append(c_mods)

    k_addr = ctypes.addressof(c_gi)
    c_addr = ctypes.addressof(c_coup)
    m_addr = (
        int(ctypes.cast(c_mods, ctypes.c_void_p).value or 0)
        if n_mods > 0
        else 0
    )

    spec_ints = (
        k_addr,
        c_addr,
        m_addr,
        int(n_mods),
        prep["S"],
        prep["T"],
        prep["P"],
        prep["L_d"],
        prep["start_time"],
        prep["n_init_hist"],
        prep["n_delay_tail"],
        prep["obs_mode"],
        int(n_nc),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
    )
    in_bufs = (
        prep["obs_cases"],
        prep["obs_tri"],
        prep["delay_w"],
        prep["rho_vec"],
        prep["imp_mat"],
        prep["hist_mat"],
        init_state,
        init_lrt,
        init_dtail,
        prep["mu_log_r"],
    )
    return spec_ints, in_bufs


def smc(
    observations: ArrayLike,
    gi: ArrayLike,
    delay: ArrayLike,
    *,
    obs_type: Literal["cases", "triangle"] = "cases",
    n_particles: int = 256,
    sigma_global: float = 0.05,
    sigma_local: float = 0.05,
    phi: float = 0.98,
    dispersion: float = 10.0,
    mixing: str | ArrayLike = "homogeneous",
    population: ArrayLike | None = None,
    r0: ArrayLike = 1.0,
    ascertainment: ArrayLike = 1.0,
    history: ArrayLike | None = None,
    imports: ArrayLike | None = None,
    ess_threshold: float = 0.5,
    init_sd: float = 0.25,
    nowcast_draws: int = 0,
    seed: int = 1,
) -> SmcFit:
    """Filter multi-strata latent ``R_t`` and infections via bootstrap SMC.

    Parameters
    ----------
    observations
        Observed daily cases (shape ``(T,)`` or ``(S, T)``) when
        ``obs_type="cases"``, or right-truncated reporting triangle (shape
        ``(L_d, T)`` or ``(S, L_d, T)``) when ``obs_type="triangle"``. Missing
        or unobserved future entries may be ``np.nan``.
    gi
        Generation-interval probability weights.
    delay
        Reporting-delay weights of length ``L_d`` or shape ``(S, L_d)``.
    obs_type
        ``"cases"`` for daily case totals or ``"triangle"`` for reporting-delay
        triangles.
    n_particles
        Number of state particles ``P``.
    sigma_global
        Shared log-``R_t`` random-walk innovation SD across strata.
    sigma_local
        Independent stratum-level log-``R_t`` innovation SD.
    phi
        AR(1) persistence parameter in ``[0, 1]`` around ``log(r0)``.
    dispersion
        Negative Binomial dispersion (``10.0`` by default; ``0.0`` selects
        Poisson likelihood).
    mixing
        Coupling preset (``"homogeneous"``, ``"assortative"``, ``"isolated"``)
        or explicit ``(S, S)`` coupling matrix.
    population
        Optional finite susceptible pool sizes of length ``1`` or ``S``; adds
        a discrete-time :class:`ModDepletion` modifier.
    r0
        Mean reproduction number(s) around which ``log(R_t)`` mean-reverts.
    ascertainment
        Reporting probability(ies) in ``(0, 1]``.
    history
        Optional pre-observation infection history. When omitted, seeded using
        :func:`growth`.
    imports
        Optional exogenous infections per stratum and time.
    ess_threshold
        Systematic resampling threshold in ``[0, 1]`` as a fraction of ``P``.
    init_sd
        Initial shared log-``R_t`` SD across particles.
    nowcast_draws
        Number of posterior reporting-nowcast draws to generate.
    seed
        64-bit RNG seed for the C particle filter.

    Returns
    -------
    SmcFit
        Filtered particle trajectories, marginal log-likelihood, and terminal
        filter states for sequential :func:`update` calls.
    """
    if sigma_global < 0.0 or not np.isfinite(sigma_global):
        raise ValueError("sigma_global must be finite and >= 0")
    if sigma_local < 0.0 or not np.isfinite(sigma_local):
        raise ValueError("sigma_local must be finite and >= 0")
    if not (0.0 <= phi <= 1.0):
        raise ValueError("phi must lie in [0, 1]")
    if dispersion < 0.0 or not np.isfinite(dispersion):
        raise ValueError("dispersion must be finite and >= 0")
    if init_sd < 0.0 or not np.isfinite(init_sd):
        raise ValueError("init_sd must be finite and >= 0")
    if nowcast_draws < 0:
        raise ValueError("nowcast_draws must be >= 0")

    prep = _prepare_pf_inputs(
        observations=observations,
        gi=gi,
        delay=delay,
        obs_type=obs_type,
        n_particles=n_particles,
        mixing=mixing,
        population=population,
        r0=r0,
        ascertainment=ascertainment,
        history=history,
        imports=imports,
        ess_threshold=ess_threshold,
        start_time=1,
        init_state=None,
        init_lrt=None,
        init_dtail=None,
    )
    out_bufs = _alloc_pf_outputs(prep, nowcast_draws)
    keep: list[Any] = []
    spec_ints, in_bufs = _pack_spec_and_in(
        prep, None, None, None, nowcast_draws, seed, keep
    )
    pf_params = (
        float(sigma_global),
        float(sigma_local),
        float(phi),
        float(dispersion),
        float(init_sd),
        float(ess_threshold),
    )
    ll = _smc.smc_run(_fn_ptrs(), spec_ints, pf_params, in_bufs, out_bufs)

    spec = SmcSpec(
        gi=prep["gi"],
        delay_w=prep["delay_w"],
        coupling=prep["coup_mat"],
        population=prep["pop_vec"],
        sigma_global=float(sigma_global),
        sigma_local=float(sigma_local),
        phi=float(phi),
        r0=prep["r0_vec"],
        init_sd=float(init_sd),
        dispersion=float(dispersion),
        rho=prep["rho_vec"],
        ess_threshold=float(ess_threshold),
        nowcast_draws=int(nowcast_draws),
        seed=int(seed),
    )
    return SmcFit(
        log_likelihood=float(ll),
        ess=out_bufs[0],
        rt_draws=out_bufs[1],
        infections_draws=out_bufs[2],
        reported_draws=out_bufs[3],
        nowcast_draws=out_bufs[4],
        final_state=out_bufs[5],
        final_log_rt=out_bufs[6],
        final_delay_tail=out_bufs[7],
        n_strata=prep["S"],
        n_times=prep["T"],
        n_particles=prep["P"],
        obs_mode=prep["obs_mode"],
        obs_cases=prep["obs_cases"],
        obs_tri=prep["obs_tri_raw"],
        spec=spec,
    )


def _expand_prior(
    prior_lower: ArrayLike, prior_upper: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lo = np.asarray(prior_lower, dtype=np.float64).ravel()
    hi = np.asarray(prior_upper, dtype=np.float64).ravel()
    if lo.size != 4 or hi.size != 4:
        raise ValueError("prior_lower and prior_upper must have length 4")
    if np.any(~np.isfinite(lo)) or np.any(~np.isfinite(hi)):
        raise ValueError("Prior bounds must be finite")
    if np.any(hi < lo):
        raise ValueError("prior_upper must be >= prior_lower elementwise")
    if lo[0] < 0.0 or lo[1] < 0.0 or lo[3] < 0.0:
        raise ValueError(
            "sigma_global, sigma_local, and dispersion priors must be >= 0"
        )
    if lo[2] < 0.0 or hi[2] > 1.0:
        raise ValueError("phi prior must lie inside [0, 1]")
    return np.asfortranarray(lo), np.asfortranarray(hi)


def smc2(
    observations: ArrayLike,
    gi: ArrayLike,
    delay: ArrayLike,
    *,
    obs_type: Literal["cases", "triangle"] = "cases",
    n_particles: int = 128,
    max_particles: int | None = None,
    min_accept_rate: float = 0.2,
    n_param_particles: int = 48,
    n_rejuvenate: int = 2,
    prior_lower: ArrayLike = (0.01, 0.0, 0.90, 2.0),
    prior_upper: ArrayLike = (0.15, 0.15, 1.00, 50.0),
    proposal_sd: ArrayLike | None = None,
    mixing: str | ArrayLike = "homogeneous",
    population: ArrayLike | None = None,
    r0: ArrayLike = 1.0,
    ascertainment: ArrayLike = 1.0,
    history: ArrayLike | None = None,
    imports: ArrayLike | None = None,
    ess_threshold: float = 0.5,
    init_sd: float = 0.25,
    nowcast_draws: int = 0,
    seed: int = 1,
) -> Smc2Fit:
    """Jointly infer static hyperparameters and latent trajectories via SMC2.

    Runs sequential Monte Carlo squared in compiled C99 over outer
    hyperparameter particles ``theta = (sigma_global, sigma_local, phi,
    dispersion)`` with inner particle-filter marginal likelihoods and PMMH
    rejuvenation sweeps. Defaults estimate a Negative Binomial dispersion in
    ``[2.0, 50.0]`` (set both fourth bounds to ``0.0`` for Poisson). When
    rejuvenation acceptance drops below ``min_accept_rate``, the inner particle
    ensemble doubles up to ``max_particles`` using an exchange importance
    reweighting step.
    """
    p_max = (
        4 * int(n_particles) if max_particles is None else int(max_particles)
    )
    if p_max < int(n_particles):
        raise ValueError("max_particles must be >= n_particles")
    if not (0.0 <= min_accept_rate <= 1.0) or not np.isfinite(min_accept_rate):
        raise ValueError("min_accept_rate must lie in [0, 1]")
    if n_param_particles < 4:
        raise ValueError("n_param_particles must be >= 4")
    if n_rejuvenate < 0:
        raise ValueError("n_rejuvenate must be >= 0")
    if init_sd < 0.0 or not np.isfinite(init_sd):
        raise ValueError("init_sd must be finite and >= 0")
    if nowcast_draws < 0:
        raise ValueError("nowcast_draws must be >= 0")

    lo, hi = _expand_prior(prior_lower, prior_upper)
    if proposal_sd is None:
        prop = np.asfortranarray(0.18 * (hi - lo), dtype=np.float64)
    else:
        prop_arr = np.asarray(proposal_sd, dtype=np.float64).ravel()
        if (
            prop_arr.size != 4
            or np.any(~np.isfinite(prop_arr))
            or np.any(prop_arr < 0.0)
        ):
            raise ValueError(
                "proposal_sd must have 4 finite non-negative values"
            )
        prop = np.asfortranarray(prop_arr, dtype=np.float64)

    m_outer = int(n_param_particles)
    rng = np.random.default_rng(seed)
    th_init = np.asfortranarray(
        lo[:, None] + rng.random((4, m_outer)) * (hi - lo)[:, None],
        dtype=np.float64,
    )
    th_out = np.empty((4, m_outer), dtype=np.float64, order="F")
    ll_m_out = np.empty((m_outer,), dtype=np.float64, order="F")

    prep = _prepare_pf_inputs(
        observations=observations,
        gi=gi,
        delay=delay,
        obs_type=obs_type,
        n_particles=n_particles,
        mixing=mixing,
        population=population,
        r0=r0,
        ascertainment=ascertainment,
        history=history,
        imports=imports,
        ess_threshold=ess_threshold,
        start_time=1,
        init_state=None,
        init_lrt=None,
        init_dtail=None,
    )
    pf_outs = _alloc_pf_outputs(prep, nowcast_draws, n_alloc_p=p_max)
    out_bufs = (*pf_outs, th_out, ll_m_out)

    keep: list[Any] = []
    spec_ints, in_bufs = _pack_spec_and_in(
        prep, None, None, None, nowcast_draws, seed + 1, keep
    )
    smc2_params = (
        m_outer,
        int(n_rejuvenate),
        th_init,
        lo,
        hi,
        prop,
        float(init_sd),
        float(ess_threshold),
        p_max,
        float(min_accept_rate),
    )
    ref_ll, log_ev, outer_ess, acc_rate, final_p, n_exp = _smc.smc2_run(
        _fn_ptrs(), spec_ints, smc2_params, in_bufs, out_bufs
    )

    rt_out = np.asfortranarray(pf_outs[1][:, :, :final_p])
    inf_out = np.asfortranarray(pf_outs[2][:, :, :final_p])
    rep_out = np.asfortranarray(pf_outs[3][:, :, :final_p])
    n_nc_eff = min(int(nowcast_draws), int(final_p))
    nc_out = (
        np.asfortranarray(pf_outs[4][:, :, :n_nc_eff])
        if pf_outs[4] is not None and n_nc_eff > 0
        else None
    )
    st_out = (
        np.asfortranarray(pf_outs[5][:, :final_p])
        if pf_outs[5] is not None
        else None
    )
    lrt_out = np.asfortranarray(pf_outs[6][:, :final_p])
    dtail_out = (
        np.asfortranarray(pf_outs[7][:, :, :final_p])
        if pf_outs[7] is not None
        else None
    )

    th_med = np.median(th_out, axis=1)
    spec = SmcSpec(
        gi=prep["gi"],
        delay_w=prep["delay_w"],
        coupling=prep["coup_mat"],
        population=prep["pop_vec"],
        sigma_global=float(th_med[0]),
        sigma_local=float(th_med[1]),
        phi=float(th_med[2]),
        r0=prep["r0_vec"],
        init_sd=float(init_sd),
        dispersion=float(th_med[3]),
        rho=prep["rho_vec"],
        ess_threshold=float(ess_threshold),
        nowcast_draws=int(nowcast_draws),
        seed=int(seed),
    )
    return Smc2Fit(
        log_likelihood=float(ref_ll),
        ess=pf_outs[0],
        rt_draws=rt_out,
        infections_draws=inf_out,
        reported_draws=rep_out,
        nowcast_draws=nc_out,
        final_state=st_out,
        final_log_rt=lrt_out,
        final_delay_tail=dtail_out,
        n_strata=prep["S"],
        n_times=prep["T"],
        n_particles=int(final_p),
        obs_mode=prep["obs_mode"],
        obs_cases=prep["obs_cases"],
        obs_tri=prep["obs_tri_raw"],
        spec=spec,
        log_evidence=float(log_ev),
        outer_ess=float(outer_ess),
        accept_rate=float(acc_rate),
        theta_draws=th_out,
        particle_log_likelihood=ll_m_out,
        initial_n_particles=prep["P"],
        n_expansions=int(n_exp),
    )


def update(
    fit: SmcFit,
    new_observations: ArrayLike,
    *,
    obs_type: Literal["cases", "triangle"] = "cases",
    imports: ArrayLike | None = None,
    nowcast_draws: int | None = None,
    seed: int | None = None,
) -> SmcFit:
    """Update an existing :class:`SmcFit` or :class:`Smc2Fit` sequentially.

    Continues the particle filter from ``fit.final_state``, ``fit.final_log_rt``
    and ``fit.final_delay_tail`` without replaying earlier time steps, then
    concatenates the extended trajectories onto a new :class:`SmcFit`.
    """
    if not isinstance(fit, SmcFit):
        raise TypeError("fit must be an SmcFit instance")
    ms = fit.spec
    n_nc = ms.nowcast_draws if nowcast_draws is None else int(nowcast_draws)
    if n_nc < 0:
        raise ValueError("nowcast_draws must be >= 0")

    obs_mode, n_strata, t_new, new_cases, new_tri = _parse_observations(
        new_observations, obs_type
    )
    if n_strata != fit.n_strata:
        raise ValueError(
            f"new_observations has {n_strata} strata, expected {fit.n_strata}"
        )

    start_next = fit.n_times + 1
    imp_pad: NDArray[np.float64] | None = None
    if imports is not None:
        imp_new = _prepare_imports(imports, n_strata, 1, t_new)
        assert imp_new is not None
        zeros = np.zeros(
            (n_strata, start_next - 1), dtype=np.float64, order="F"
        )
        imp_pad = np.asfortranarray(np.concatenate((zeros, imp_new), axis=1))

    obs_arg: NDArray[np.float64] = (
        new_cases if obs_mode == 0 else new_tri  # type: ignore[assignment]
    )
    prep = _prepare_pf_inputs(
        observations=obs_arg,
        gi=ms.gi,
        delay=ms.delay_w,
        obs_type=obs_type,
        n_particles=fit.n_particles,
        mixing=ms.coupling,
        population=ms.population,
        r0=ms.r0,
        ascertainment=ms.rho,
        history=None,
        imports=imp_pad,
        ess_threshold=ms.ess_threshold,
        start_time=start_next,
        init_state=fit.final_state,
        init_lrt=fit.final_log_rt,
        init_dtail=fit.final_delay_tail,
    )
    out_bufs = _alloc_pf_outputs(prep, n_nc)
    keep: list[Any] = []
    use_seed = (ms.seed + start_next) if seed is None else int(seed)
    spec_ints, in_bufs = _pack_spec_and_in(
        prep,
        fit.final_state,
        fit.final_log_rt,
        fit.final_delay_tail,
        n_nc,
        use_seed,
        keep,
    )
    pf_params = (
        ms.sigma_global,
        ms.sigma_local,
        ms.phi,
        ms.dispersion,
        ms.init_sd,
        ms.ess_threshold,
    )
    step_ll = _smc.smc_run(_fn_ptrs(), spec_ints, pf_params, in_bufs, out_bufs)

    comb_rt = np.asfortranarray(
        np.concatenate((fit.rt_draws, out_bufs[1]), axis=1)
    )
    comb_inf = np.asfortranarray(
        np.concatenate((fit.infections_draws, out_bufs[2]), axis=1)
    )
    comb_rep = np.asfortranarray(
        np.concatenate((fit.reported_draws, out_bufs[3]), axis=1)
    )
    comb_ess = np.concatenate((fit.ess, out_bufs[0]))
    if fit.obs_cases is not None and new_cases is not None:
        comb_cases: NDArray[np.float64] | None = np.asfortranarray(
            np.concatenate((fit.obs_cases, new_cases), axis=1)
        )
    else:
        comb_cases = fit.obs_cases

    return SmcFit(
        log_likelihood=float(fit.log_likelihood + step_ll),
        ess=comb_ess,
        rt_draws=comb_rt,
        infections_draws=comb_inf,
        reported_draws=comb_rep,
        nowcast_draws=out_bufs[4],
        final_state=out_bufs[5],
        final_log_rt=out_bufs[6],
        final_delay_tail=out_bufs[7],
        n_strata=fit.n_strata,
        n_times=fit.n_times + t_new,
        n_particles=fit.n_particles,
        obs_mode=obs_mode,
        obs_cases=comb_cases,
        obs_tri=new_tri if obs_mode == 1 else fit.obs_tri,
        spec=ms,
    )
