from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

def init_api(ptr_dict: dict[str, int]) -> None: ...
def compose_delays(
    out: NDArray[np.float64],
    delays: NDArray[np.float64],
    lens: NDArray[np.int32],
    n_delays: int,
    n_strata: int,
) -> None: ...
def recurrence_simple(
    out: NDArray[np.float64],
    gi: NDArray[np.float64],
    coupling: NDArray[np.float64] | None,
    rt: NDArray[np.float64],
    add: NDArray[np.float64] | None,
    history: NDArray[np.float64] | None,
    n_hist: int,
    n_strata: int,
    n_times: int,
) -> None: ...
def recurrence_depletion(
    out: NDArray[np.float64],
    final_pool: NDArray[np.float64] | None,
    gi: NDArray[np.float64],
    coupling: NDArray[np.float64] | None,
    pop: NDArray[np.float64],
    pop_per_stratum: int,
    draw_form: int,
    form_param: float,
    rt: NDArray[np.float64],
    add: NDArray[np.float64] | None,
    history: NDArray[np.float64] | None,
    n_hist: int,
    n_strata: int,
    n_times: int,
) -> None: ...
def convolve_fixed(
    out: NDArray[np.float64],
    input_arr: NDArray[np.float64],
    kernel: NDArray[np.float64],
    per_stratum: int,
    gain_scalar: float,
    history: NDArray[np.float64] | None,
    n_hist: int,
    start_time: int,
    n_strata: int,
    n_times: int,
    transpose: int,
) -> None: ...
def contributions_fixed(
    out: NDArray[np.float64],
    input_arr: NDArray[np.float64],
    n_input_times: int,
    kernel: NDArray[np.float64],
    per_stratum: int,
    gain_scalar: float,
    history: NDArray[np.float64] | None,
    n_hist: int,
    start_time: int,
    stop_time: int,
    n_strata: int,
    primary_indexing: int,
) -> None: ...
def step_particles(
    k_addr: int,
    c_addr: int,
    m_addr: int,
    n_mods: int,
    gain_addr: int,
    add_addr: int,
    out: NDArray[np.float64],
    state_out: NDArray[np.float64] | None,
    pressure_out: NDArray[np.float64] | None,
    trace_out: NDArray[np.float64] | None,
    history: NDArray[np.float64] | None,
    n_hist: int,
    hist_per_p: int,
    state_in: NDArray[np.float64] | None,
    start_time: int,
    n_strata: int,
    n_times: int,
    n_particles: int,
    state_len: int,
    trace_rows: int,
) -> None: ...
def run_smc(
    spec_ints: tuple[int, ...],
    pf_params: tuple[float, ...],
    in_bufs: tuple[NDArray[np.float64] | None, ...],
    out_bufs: tuple[NDArray[np.float64] | None, ...],
) -> tuple[float, int]: ...
def run_smc2(
    spec_ints: tuple[int, ...],
    pf_params: tuple[float, ...],
    smc2_params: tuple[Any, ...],
    in_bufs: tuple[NDArray[np.float64] | None, ...],
    out_bufs: tuple[NDArray[np.float64] | None, ...],
) -> tuple[float, int, float, float, float, int, int]: ...
