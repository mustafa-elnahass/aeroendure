# Integrating third-party libraries into AeroEndure

AeroEndure's core needs only numpy / pandas / scipy / matplotlib. Everything
else is an *optional adapter*. The design rule that keeps the project one
package with one GUI:

> Third-party code enters ONLY through the existing duck-typed contracts, as a
> new adapter class. The GUI talks to the registry, never to the library.

## The four contract seams

| Seam | Contract | Built-in models |
|---|---|---|
| Environment | `update_state(t, position) -> dict` with `wind_vec`, `air_density`, `irradiance`, `temperature` | Base/Windy/Turbulent/Urban, `SunEnvironment` |
| Vehicle | `power_profile(v, env)` or `eval_power(v, env, load_factor)` or `thrust_and_power(Va, env)` | Fixed_Wing, Multirotor, Hybrid_VTOL, Flapping, Glider |
| Power system | `soc_trajectory_from_power(P, dt, env_states) -> (SOC, E_seg, E_cum)` | Lithium, OCV-1RC, H2 (fixed/polarized), Solar, Hybrid, Custom |
| Optimizer | `optimize(evaluator, distance_m, v_baseline, v_bounds)` | L-BFGS-B, SLSQP, MPC, GA, Multi-obj, Altitude |

## How to add an adapter (example: PyBaMM battery)

```python
# my_adapters.py
import pybamm

class PyBaMMAdapter:
    """Wraps a PyBaMM simulation behind AeroEndure's power-system contract."""
    def __init__(self, model="DFN", V_nom=22.2, Q_nom_Ah=10.0):
        ...
    def soc_trajectory_from_power(self, P_demand_W, dt_s, env_states=None):
        # run/interpolate the PyBaMM sim, return (SOC, E_seg, E_cum)
        ...
```

Register it so the GUI can see it (optional, for front ends):

```python
from aeroendure import registry
registry.ENERGY_SYSTEMS["PyBaMM_DFN"] = PyBaMMAdapter
```

Then `AeroEndureFramework(env, mission, uav, PyBaMMAdapter(...))` works with
zero changes anywhere else -- optimizers, reports, the GUI, Monte-Carlo.

## Recommended adapters (status in v2)

| Library | Purpose | v2 status |
|---|---|---|
| pvlib | high-fidelity sun position / irradiance | adapter slot open; v2 ships a dependency-free NOAA + Haurwitz implementation in `aeroendure/solar.py` |
| PyBaMM | electrochemical battery (DFN/SPM) | adapter slot open behind `soc_trajectory_from_power` |
| NeuralFoil / AeroSandbox | real airfoil polars | adapter slot open behind `coff` / `eval_power` |
| CasADi / dymos | true direct-collocation optimal control | adapter slot open behind `optimize(...)` |
| gpxpy / pyproj | precise geo parsing / distances | v2 ships stdlib parsers in `aeroendure/gpx.py` (equirectangular) |
| streamlit | zero-install browser demo | optional extra `pip install aeroendure[web]`; adapter slot open |

Check what is installed right now with:

```python
from aeroendure.registry import available_integrations
print(available_integrations())
```

## Rules for maintainers (keeping one GUI)

1. Lazy-import the third-party library inside the adapter, never at module top.
2. The adapter MUST satisfy the contract table above -- no new interfaces.
3. Optional dependencies go into `pyproject.toml` extras, never core.
4. New capabilities appear in the GUI only through `registry.py` entries.
5. Ship a pytest test with every adapter (contract test: shapes, monotone SOC).
