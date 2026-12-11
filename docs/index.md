# composablerecurrences

![composablerecurrences logo](assets/logo.svg){ align=right width=140 }

`composablerecurrences` brings compiled renewal recurrences, multi-strata coupling, right-truncated reporting triangles, and sequential Monte Carlo inference from Julia (`ComposableRecurrences.jl`) to Python.

Install the package with `pip` or `uv` and run inference right away with zero manual Julia setup.
On first call, the loader verifies the SHA-256 checksum of the matching prebuilt shared library from GitHub Releases and caches it locally.
A C99 extension (`_smc`) executes particle filters and SMC2 parameter estimation without dropping back into Python loops.

![Real-time two-stratum SMC2 preview](assets/smc-preview.png)

## Key capabilities

- Linear, coupled, time-varying, and modifier-composed epidemiological recurrences (`recurrence_simple`, `recurrence_depletion`, `recurrence`, `step_particles`).
- Multi-pool susceptible depletion, inter-pool transitions (`Flow`), post-draw movement (`ModRedistribute`), group allocation (`ModAllocate`), saturation (`ModScaleClamp`), and behavioural feedback (`ModRecentExp`).
- Exact discrete convolutions, adjoint transposes, and right-truncated reporting triangles (`convolve`, `contributions`, `table_contributions`, `window_sums`).
- Multi-strata bootstrap particle filtering (`smc`), sequential $O(1)$ daily updating (`update`), and joint PMMH parameter learning with nowcasts (`smc2`).

<details>
<summary>Click to expand for installation with uv or pip</summary>

```bash
uv add composablerecurrences
# or from source in development mode
uv sync --all-groups
```

</details>
