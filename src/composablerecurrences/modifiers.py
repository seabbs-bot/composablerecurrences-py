"""Modifier descriptors and ctypes packing helpers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._loader import (
    CR_COUPLING_CSC,
    CR_COUPLING_DENSE,
    CR_COUPLING_DENSE_TIME,
    CR_COUPLING_DIAGONAL,
    CR_COUPLING_IDENTITY,
    CR_FORM_FLOOR,
    CR_FORM_HAZARD,
    CR_FORM_NONE,
    CR_FORM_SHARE,
    CR_FORM_TRUNCATE,
    CR_KERNEL_FIXED,
    CR_KERNEL_TIME_PRIMARY,
    CR_KERNEL_TIME_SECONDARY,
    CR_MOD_ALLOCATE,
    CR_MOD_DEPLETION,
    CR_MOD_RECENT_EXP,
    CR_MOD_REDISTRIBUTE,
    CR_MOD_SCALE_CLAMP,
    CR_PARAM_PARTICLE_SCALAR,
    CR_PARAM_PARTICLE_STRATA,
    CR_PARAM_PARTICLE_STRATA_TIME,
    CR_PARAM_PER_STRATUM,
    CR_PARAM_SCALAR,
    CR_PARAM_STRATA_TIME,
    CR_PARAM_TIME_VARYING,
    CrCoupling,
    CrFlow,
    CrKernel,
    CrModifier,
    CrParam,
)

FormKind = Literal["hazard", "floor", "truncate", "share", "none"]
IndexingKind = Literal["secondary", "primary"]


@runtime_checkable
class CscMatrixLike(Protocol):
    """Structural type for sparse CSC matrices compatible with coupling."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Matrix dimensions ``(S, S)``."""
        ...

    @property
    def indptr(self) -> Any:
        """CSC column-pointer array."""
        ...

    @property
    def indices(self) -> Any:
        """CSC row-index array."""
        ...

    @property
    def data(self) -> Any:
        """CSC non-zero value array."""
        ...


CouplingLike = ArrayLike | CscMatrixLike | None


def _form_code(form: str) -> int:
    codes = {
        "none": CR_FORM_NONE,
        "hazard": CR_FORM_HAZARD,
        "floor": CR_FORM_FLOOR,
        "truncate": CR_FORM_TRUNCATE,
        "share": CR_FORM_SHARE,
    }
    key = form.lower()
    if key not in codes:
        raise ValueError(
            f"Unknown form '{form}'; expected one of {list(codes)}"
        )
    return codes[key]


def as_f64(arr: ArrayLike) -> NDArray[np.float64]:
    """Return a Fortran-contiguous float64 NumPy array copy/view."""
    return np.asfortranarray(arr, dtype=np.float64)


def _dbl_ptr(arr: NDArray[np.float64] | None, keep: list[Any]) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_double)()
    keep.append(arr)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i32_ptr(arr: NDArray[np.int32] | None, keep: list[Any]) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int32)()
    keep.append(arr)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


@dataclass(frozen=True)
class Kernel:
    """Delay or generation-interval kernel wrapper.

    Parameters
    ----------
    weights:
        1D vector ``(L,)``, 2D ``(S, L)`` for ``per_stratum=True`` fixed,
        2D ``(L, T)`` for ``time_varying=True``, or 3D ``(S, L, T)`` for
        both ``time_varying=True`` and ``per_stratum=True``.
    time_varying:
        Whether weights vary along the trailing time axis.
    per_stratum:
        Whether the leading axis indexes strata.
    indexing:
        ``"secondary"`` (report/output time) or ``"primary"`` (onset time).
    """

    weights: ArrayLike
    time_varying: bool = False
    per_stratum: bool = False
    indexing: IndexingKind = "secondary"

    def __post_init__(self) -> None:
        """Validate indexing mode and coerce weights to Fortran float64."""
        arr = as_f64(self.weights)
        if self.indexing not in ("secondary", "primary"):
            raise ValueError(
                f"indexing must be 'secondary' or 'primary', "
                f"got {self.indexing!r}"
            )
        object.__setattr__(self, "weights", arr)


@dataclass(frozen=True)
class Flow:
    """Inter-pool transition flow inside a multi-pool :class:`ModDepletion`.

    Pool indices use 1-based indexing (`from_pool >= 1`), with `to_pool = 0`
    representing removal outside tracked pools.
    """

    from_pool: int
    to_pool: int
    demand: ArrayLike | float
    form: Literal["hazard", "share", "truncate"] = "share"
    kappa: float = 0.0


@dataclass(frozen=True)
class ModDepletion:
    """Susceptible pool depletion modifier."""

    population: ArrayLike | float
    form: Literal["hazard", "floor", "truncate", "none"] = "hazard"
    form_param: float = 1.0
    n_pools: int = 1
    into_pool: int = 0
    queue_overflow: bool = False
    weights: ArrayLike | None = None
    init_pools: ArrayLike | None = None
    flows: tuple[Flow, ...] | list[Flow] = ()


@dataclass(frozen=True)
class ModRedistribute:
    """Post-draw redistribution modifier using a movement matrix or kernel."""

    matrix: ArrayLike
    intensity: ArrayLike | float | None = None
    is_kernel: bool | None = None

    def __post_init__(self) -> None:
        """Validate intensity and kernel-mode consistency."""
        if self.is_kernel is False and self.intensity is not None:
            raise ValueError(
                "intensity cannot be provided when is_kernel=False"
            )
        isk = (
            self.is_kernel
            if self.is_kernel is not None
            else (self.intensity is not None)
        )
        object.__setattr__(self, "is_kernel", bool(isk))
        if isk and self.intensity is None:
            object.__setattr__(self, "intensity", 1.0)


@dataclass(frozen=True)
class ModAllocate:
    """Group-constrained allocation modifier with 0-based stratum indices."""

    strata_groups: list[list[int]]
    totals: ArrayLike | float


@dataclass(frozen=True)
class ModScaleClamp:
    """Affine or saturating scale-and-clamp modifier."""

    scale: ArrayLike | float = 1.0
    shift: ArrayLike | float = 0.0
    clamp_lo: float = float("-inf")
    clamp_hi: float = float("inf")
    saturation_cap: float = 0.0


@dataclass(frozen=True)
class ModRecentExp:
    """Behavioural exponential feedback on weighted recent outputs."""

    weights: ArrayLike
    coeff: ArrayLike | float


Modifier = (
    ModDepletion | ModRedistribute | ModAllocate | ModScaleClamp | ModRecentExp
)


def pack_param(
    val: ArrayLike | float | None,
    n_strata: int,
    n_times: int,
    *,
    batch_times: int | None = None,
    per_stratum: bool | None = None,
    n_particles: int | None = None,
    default: float = 1.0,
    keep: list[Any],
) -> CrParam:
    """Encode a scalar, vector, 2D, or 3D particle parameter into CrParam."""
    if val is None:
        return CrParam(CR_PARAM_SCALAR, 0, float(default), None)
    if np.ndim(val) == 0:
        return CrParam(CR_PARAM_SCALAR, 0, float(np.asarray(val).item()), None)
    arr = as_f64(val)
    if n_particles is not None:
        if arr.ndim == 1 and arr.shape[0] == n_particles:
            return CrParam(
                CR_PARAM_PARTICLE_SCALAR, 0, 0.0, _dbl_ptr(arr, keep)
            )
        if arr.ndim == 2 and arr.shape == (n_strata, n_particles):
            return CrParam(
                CR_PARAM_PARTICLE_STRATA, 0, 0.0, _dbl_ptr(arr, keep)
            )
        p_times = n_times if batch_times is None else int(batch_times)
        if arr.ndim == 3 and arr.shape == (n_strata, p_times, n_particles):
            return CrParam(
                CR_PARAM_PARTICLE_STRATA_TIME, 0, 0.0, _dbl_ptr(arr, keep)
            )
    if arr.ndim == 1:
        if per_stratum is True:
            if arr.shape[0] != n_strata:
                raise ValueError(
                    f"Per-stratum length {arr.shape[0]} != S={n_strata}"
                )
            return CrParam(CR_PARAM_PER_STRATUM, 0, 0.0, _dbl_ptr(arr, keep))
        if per_stratum is None and n_strata > 1 and arr.shape[0] == n_strata:
            return CrParam(CR_PARAM_PER_STRATUM, 0, 0.0, _dbl_ptr(arr, keep))
        if arr.shape[0] >= n_times:
            return CrParam(CR_PARAM_TIME_VARYING, 0, 0.0, _dbl_ptr(arr, keep))
        if per_stratum is None and arr.shape[0] == n_strata:
            return CrParam(CR_PARAM_PER_STRATUM, 0, 0.0, _dbl_ptr(arr, keep))
        raise ValueError(
            f"Time-varying parameter length {arr.shape[0]} < T={n_times}"
        )
    if arr.ndim == 2:
        if arr.shape[0] != n_strata or arr.shape[1] < n_times:
            raise ValueError(
                f"2D parameter shape {arr.shape} invalid for "
                f"S={n_strata}, T={n_times}"
            )
        return CrParam(CR_PARAM_STRATA_TIME, 0, 0.0, _dbl_ptr(arr, keep))
    raise ValueError(f"Unsupported parameter shape {arr.shape}")


def pack_kernel(
    kernel: Kernel | ArrayLike,
    n_strata: int,
    keep: list[Any],
) -> CrKernel:
    """Encode a Kernel or array into a C CrKernel struct."""
    if isinstance(kernel, Kernel):
        arr = as_f64(kernel.weights)
        tv = kernel.time_varying
        ps = kernel.per_stratum
        ix = kernel.indexing
    else:
        arr = as_f64(kernel)
        tv = arr.ndim >= 2
        ps = False
        ix = "secondary"

    if not tv and not ps:
        if arr.ndim != 1:
            raise ValueError(f"Fixed kernel must be 1D, got shape {arr.shape}")
        return CrKernel(
            CR_KERNEL_FIXED, arr.shape[0], 0, 0, _dbl_ptr(arr, keep)
        )
    if not tv and ps:
        if arr.ndim != 2 or arr.shape[0] != n_strata:
            raise ValueError(
                f"Per-stratum fixed kernel must be ({n_strata}, L), "
                f"got {arr.shape}"
            )
        return CrKernel(
            CR_KERNEL_FIXED, arr.shape[1], 0, 1, _dbl_ptr(arr, keep)
        )

    kind = (
        CR_KERNEL_TIME_PRIMARY if ix == "primary" else CR_KERNEL_TIME_SECONDARY
    )
    if tv and not ps:
        if arr.ndim != 2:
            raise ValueError(
                f"Time-varying kernel must be (L, T), got {arr.shape}"
            )
        return CrKernel(
            kind, arr.shape[0], arr.shape[1], 0, _dbl_ptr(arr, keep)
        )
    if arr.ndim != 3 or arr.shape[0] != n_strata:
        raise ValueError(
            f"Per-stratum TV kernel must be ({n_strata}, L, T), got {arr.shape}"
        )
    return CrKernel(kind, arr.shape[1], arr.shape[2], 1, _dbl_ptr(arr, keep))


def pack_coupling(
    coupling: CouplingLike,
    n_strata: int,
    keep: list[Any],
) -> CrCoupling:
    """Encode None (identity), 1D diagonal, 2D matrix, or 3D coupling array."""
    if coupling is None:
        return CrCoupling(CR_COUPLING_IDENTITY, 0, 0, 0, None, None, None)
    # Optional scipy.sparse CSC support without runtime dependency on scipy
    if isinstance(coupling, CscMatrixLike):
        fmt = getattr(coupling, "format", "csc")
        if fmt != "csc":
            raise ValueError(
                f"Sparse coupling must use CSC format, got {fmt!r}"
            )
        if coupling.shape != (n_strata, n_strata):
            raise ValueError(
                f"Sparse coupling shape {coupling.shape} != "
                f"({n_strata}, {n_strata})"
            )
        indptr = np.asarray(coupling.indptr, dtype=np.int32)
        if indptr.size != n_strata + 1:
            raise ValueError(
                f"CSC indptr length {indptr.size} != S + 1 ({n_strata + 1})"
            )
        indices = np.asarray(coupling.indices, dtype=np.int32)
        data = as_f64(coupling.data)
        return CrCoupling(
            CR_COUPLING_CSC,
            0,
            int(data.size),
            0,
            _dbl_ptr(data, keep),
            _i32_ptr(indptr, keep),
            _i32_ptr(indices, keep),
        )
    arr = as_f64(coupling)
    if arr.ndim == 1:
        if arr.shape[0] != n_strata:
            raise ValueError(
                f"Diagonal coupling length {arr.shape[0]} != S={n_strata}"
            )
        return CrCoupling(
            CR_COUPLING_DIAGONAL, 0, 0, 0, _dbl_ptr(arr, keep), None, None
        )
    if arr.ndim == 2:
        if arr.shape != (n_strata, n_strata):
            raise ValueError(
                f"Coupling matrix shape {arr.shape} != ({n_strata}, {n_strata})"
            )
        return CrCoupling(
            CR_COUPLING_DENSE, 0, 0, 0, _dbl_ptr(arr, keep), None, None
        )
    if arr.ndim == 3:
        if arr.shape[:2] != (n_strata, n_strata):
            raise ValueError(
                f"TV coupling shape {arr.shape} incompatible with S={n_strata}"
            )
        return CrCoupling(
            CR_COUPLING_DENSE_TIME,
            arr.shape[2],
            0,
            0,
            _dbl_ptr(arr, keep),
            None,
            None,
        )
    raise ValueError(f"Unsupported coupling shape {arr.shape}")


def pack_modifiers(
    modifiers: tuple[Modifier, ...] | list[Modifier],
    n_strata: int,
    n_times: int,
    keep: list[Any],
) -> tuple[Any, int]:
    """Encode Python modifier descriptors into a contiguous CrModifier array."""
    n_mods = len(modifiers)
    if n_mods == 0:
        return ctypes.POINTER(CrModifier)(), 0
    c_mods = (CrModifier * n_mods)()
    for idx, mod in enumerate(modifiers):
        if isinstance(mod, ModDepletion):
            p1 = pack_param(mod.population, n_strata, n_times, keep=keep)
            w_arr = (
                as_f64(mod.weights).ravel() if mod.weights is not None else None
            )
            if w_arr is not None and w_arr.size != int(mod.n_pools):
                raise ValueError(
                    f"Depletion weights length {w_arr.size} != "
                    f"n_pools={mod.n_pools}"
                )
            w_ptr = _dbl_ptr(w_arr, keep) if w_arr is not None else None
            ip_arr = (
                as_f64(mod.init_pools) if mod.init_pools is not None else None
            )
            if ip_arr is not None and ip_arr.shape != (
                n_strata,
                int(mod.n_pools),
            ):
                raise ValueError(
                    f"Depletion init_pools shape {ip_arr.shape} != "
                    f"({n_strata}, {mod.n_pools})"
                )
            ip_ptr = _dbl_ptr(ip_arr, keep) if ip_arr is not None else None
            n_fl = len(mod.flows)
            if n_fl > 0:
                c_fl = (CrFlow * n_fl)()
                for f_i, fl in enumerate(mod.flows):
                    c_fl[f_i] = CrFlow(
                        int(fl.from_pool),
                        int(fl.to_pool),
                        _form_code(fl.form),
                        0,
                        float(fl.kappa),
                        pack_param(fl.demand, n_strata, n_times, keep=keep),
                    )
                keep.append(c_fl)
                fl_ptr = ctypes.cast(c_fl, ctypes.POINTER(CrFlow))
            else:
                fl_ptr = ctypes.POINTER(CrFlow)()
            c_mods[idx] = CrModifier(
                kind=CR_MOD_DEPLETION,
                n_pools=int(mod.n_pools),
                draw_form=_form_code(mod.form),
                into_pool=int(mod.into_pool),
                queue_overflow=1 if mod.queue_overflow else 0,
                n_flows=n_fl,
                n_groups=0,
                is_kernel=0,
                form_param=float(mod.form_param),
                param1=p1,
                param2=CrParam(CR_PARAM_SCALAR, 0, 0.0, None),
                clamp_lo=float("-inf"),
                clamp_hi=float("inf"),
                weights=w_ptr,
                init_pools=ip_ptr,
                matrix=None,
                flows=fl_ptr,
                group_offsets=None,
                group_strata=None,
            )
        elif isinstance(mod, ModRedistribute):
            mat = as_f64(mod.matrix)
            if mat.shape != (n_strata, n_strata):
                raise ValueError(
                    f"Redistribute matrix shape {mat.shape} != "
                    f"({n_strata}, {n_strata})"
                )
            isk = bool(mod.is_kernel) or (mod.intensity is not None)
            if isk:
                intensity = 1.0 if mod.intensity is None else mod.intensity
                p1 = pack_param(intensity, n_strata, n_times, keep=keep)
            else:
                p1 = CrParam(CR_PARAM_SCALAR, 0, 0.0, None)
            c_mods[idx] = CrModifier(
                kind=CR_MOD_REDISTRIBUTE,
                n_pools=0,
                draw_form=0,
                into_pool=0,
                queue_overflow=0,
                n_flows=0,
                n_groups=0,
                is_kernel=1 if isk else 0,
                form_param=0.0,
                param1=p1,
                param2=CrParam(CR_PARAM_SCALAR, 0, 0.0, None),
                clamp_lo=float("-inf"),
                clamp_hi=float("inf"),
                weights=None,
                init_pools=None,
                matrix=_dbl_ptr(mat, keep),
                flows=None,
                group_offsets=None,
                group_strata=None,
            )
        elif isinstance(mod, ModAllocate):
            offsets = [0]
            flat_strata: list[int] = []
            for grp in mod.strata_groups:
                flat_strata.extend(int(s) for s in grp)
                offsets.append(len(flat_strata))
            off_arr = np.asarray(offsets, dtype=np.int32)
            st_arr = np.asarray(flat_strata, dtype=np.int32)
            n_grp = len(mod.strata_groups)
            p1 = pack_param(mod.totals, n_grp, n_times, keep=keep)
            c_mods[idx] = CrModifier(
                kind=CR_MOD_ALLOCATE,
                n_pools=0,
                draw_form=0,
                into_pool=0,
                queue_overflow=0,
                n_flows=0,
                n_groups=n_grp,
                is_kernel=0,
                form_param=0.0,
                param1=p1,
                param2=CrParam(CR_PARAM_SCALAR, 0, 0.0, None),
                clamp_lo=float("-inf"),
                clamp_hi=float("inf"),
                weights=None,
                init_pools=None,
                matrix=None,
                flows=None,
                group_offsets=_i32_ptr(off_arr, keep),
                group_strata=_i32_ptr(st_arr, keep),
            )
        elif isinstance(mod, ModScaleClamp):
            p1 = pack_param(mod.scale, n_strata, n_times, keep=keep)
            p2 = pack_param(
                mod.shift, n_strata, n_times, default=0.0, keep=keep
            )
            c_mods[idx] = CrModifier(
                kind=CR_MOD_SCALE_CLAMP,
                n_pools=0,
                draw_form=0,
                into_pool=0,
                queue_overflow=0,
                n_flows=0,
                n_groups=0,
                is_kernel=0,
                form_param=float(mod.saturation_cap),
                param1=p1,
                param2=p2,
                clamp_lo=float(mod.clamp_lo),
                clamp_hi=float(mod.clamp_hi),
                weights=None,
                init_pools=None,
                matrix=None,
                flows=None,
                group_offsets=None,
                group_strata=None,
            )
        elif isinstance(mod, ModRecentExp):
            w = as_f64(mod.weights)
            p1 = pack_param(
                mod.coeff, n_strata, n_times, default=0.0, keep=keep
            )
            c_mods[idx] = CrModifier(
                kind=CR_MOD_RECENT_EXP,
                n_pools=0,
                draw_form=0,
                into_pool=0,
                queue_overflow=0,
                n_flows=0,
                n_groups=int(w.size),
                is_kernel=0,
                form_param=0.0,
                param1=p1,
                param2=CrParam(CR_PARAM_SCALAR, 0, 0.0, None),
                clamp_lo=float("-inf"),
                clamp_hi=float("inf"),
                weights=_dbl_ptr(w, keep),
                init_pools=None,
                matrix=None,
                flows=None,
                group_offsets=None,
                group_strata=None,
            )
        else:
            raise TypeError(f"Unsupported modifier type: {type(mod)!r}")
    keep.append(c_mods)
    return ctypes.cast(c_mods, ctypes.POINTER(CrModifier)), n_mods
