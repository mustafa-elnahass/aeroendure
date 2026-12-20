import numpy as np
import pandas as pd
import os
import json

# ==========================================
# REFERENCES
# ==========================================
# [1] K. Cole and A. Wickenheiser, “Spatio-Temporal Wind Modeling for UAV Simulations,” arXiv:1905.09954, May 2019.
# [2] J. C. D. Siqueira, “Modeling of Wind Phenomena and Analysis of Their Effects on UAV Trajectory Tracking Performance,” M.S. thesis, Dept. Aerosp. Eng., West Virginia Univ., Morgantown, WV, USA, 2017.
# [3] J. D. C. Siqueira, M. G. Perhinschi, and G. Al-Sinbol, “Simplified atmospheric model for UAV simulation and evaluation,” Int. J. Intell. Unmanned Syst., vol. 5, no. 2/3, pp. 63–82, 2017.

# ==========================================
# 1. CALM ATMOSPHERE (BASE CLASS)
# ==========================================
class BaseEnvironment:
    """
    Calm atmosphere with an optional U.S. Standard Atmosphere 1976 subset.

    If density, temperature, or pressure is omitted, the corresponding value
    is evaluated from geometric altitude converted to geopotential height over
    the implemented 0--20 km troposphere/lower-stratosphere domain. Explicit
    values remain fixed, preserving the custom-atmosphere interface; when
    density is omitted it is derived from the returned pressure and temperature.
    """
    def __init__(self, air_density=None, temperature=None, pressure=None, seed=42, csv_path=None):
        self.rng = np.random.RandomState(seed)
        self.time = 0.0

        self.air_density = air_density
        self.temperature = temperature
        self.pressure = pressure

    @staticmethod
    def isa_1976(altitude, *, strict=False):
        """Return ``(rho, T, p)`` from the 1976 standard atmosphere.

        Input altitude is geometric metres above mean sea level. It is first
        converted to geopotential height using the 1976 geopotential radius,
        then evaluated in the 0--20 km layers (troposphere and lower
        stratosphere).  The two supported layers are:

        * 0--11 km: lapse rate -6.5 K/km;
        * 11--20 km: isothermal at 216.65 K.

        ``strict=True`` rejects values outside the declared 0--20 km domain.
        Otherwise values are clipped and a RuntimeWarning is emitted. This
        prevents silent use of a boundary state at an unsupported altitude.
        Pressure and density are calculated from the same temperature state
        and therefore satisfy the dry-air ideal-gas equation of state.

        Reference: NOAA/NASA/USAF, *U.S. Standard Atmosphere, 1976*,
        NOAA-S/T 76-1562, NASA-TM-X-74335.
        """
        h_geom = float(altitude)
        if not np.isfinite(h_geom):
            raise ValueError("altitude must be finite")
        if h_geom < 0.0 or h_geom > 20000.0:
            if strict:
                raise ValueError("ISA 1976 implementation domain is 0--20,000 m geometric altitude")
            import warnings as _warnings
            _warnings.warn(
                "altitude %.3f m is outside the implemented ISA 1976 0--20 km domain; "
                "the atmosphere is evaluated at the nearest boundary" % h_geom,
                RuntimeWarning, stacklevel=2)
            h_geom = float(np.clip(h_geom, 0.0, 20000.0))

        # Geometric-to-geopotential conversion. The 1976 standard uses the
        # geopotential radius 6,356,766 m for this conversion.
        earth_radius = 6356766.0
        H = earth_radius * h_geom / (earth_radius + h_geom)
        R, g0 = 287.05287, 9.80665
        T0, p0, lapse = 288.15, 101325.0, -0.0065
        H_trop = 11000.0
        T_trop = T0 + lapse * H_trop
        p_trop = p0 * (T_trop / T0) ** (-g0 / (R * lapse))
        if H <= H_trop:
            T = T0 + lapse * H
            p = p0 * (T / T0) ** (-g0 / (R * lapse))
        else:
            T = T_trop
            p = p_trop * np.exp(-g0 * (H - H_trop) / (R * T_trop))
        rho = p / (R * T)
        return float(rho), float(T), float(p)

    @staticmethod
    def isa_troposphere(altitude):
        """Backward-compatible alias for :meth:`isa_1976`.

        The historical method name is retained for API compatibility; the
        implementation now covers the 0--20 km 1976 standard-atmosphere
        subset, not only the troposphere.
        """
        return BaseEnvironment.isa_1976(altitude)

    def update_state(self, t, position):
        """
        Updates the environmental state.
        Base environment has zero wind vector.
        """
        rho_isa, temp_isa, pressure_isa = self.isa_1976(position[2])
        temperature = temp_isa if self.temperature is None else float(self.temperature)
        pressure = pressure_isa if self.pressure is None else float(self.pressure)
        if not (np.isfinite(temperature) and temperature > 0.0):
            raise ValueError("environment temperature must be finite and above 0 K")
        if not (np.isfinite(pressure) and pressure > 0.0):
            raise ValueError("environment pressure must be finite and positive")
        # Derive density from the same pressure and temperature returned to
        # the caller unless density itself was explicitly supplied. Validate
        # T and p before division so invalid states produce an actionable
        # ValueError rather than ZeroDivisionError/NaN propagation.
        density = (pressure / (287.05287 * temperature)
                   if self.air_density is None else float(self.air_density))
        if not (np.isfinite(density) and density > 0.0):
            raise ValueError("environment density must be finite and positive")
        return {
            "wind_vec": np.array([0.0, 0.0, 0.0]),
            "air_density": density,
            "temperature": temperature,
            "pressure": pressure,
            "humidity": 0.5,
            "irradiance": None,
            "altitude": position[2]
        }

    def step(self, dt, position):
        self.time += dt
        return self.update_state(self.time, position)

# ==========================================
# 2. WINDY ENVIRONMENT (DETERMINISTIC)
# ==========================================
class WindyEnvironment(BaseEnvironment):
    """
    Deterministic varying wind.
    Implements Logarithmic Mean Wind Profile [1] and 1-Cos Discrete Gusts [1, 3].
    """
    def __init__(self, base_speed=5.0, gust_prob=0.005, surface_roughness=0.1,
                 surface_layer_max_height=100.0, **kwargs):
        super().__init__(**kwargs)
        self.surface_layer_max_height = float(surface_layer_max_height)
        self.base_speed = float(base_speed)  # reference speed at z_ref=6 m
        self.gust_prob = float(gust_prob)    # arrival probability per reference second
        self.z0 = float(surface_roughness)
        self.k_von = 0.4
        self.z_ref = 6.0
        if not np.isfinite(self.base_speed) or self.base_speed < 0.0:
            raise ValueError("base_speed must be finite and non-negative")
        if not np.isfinite(self.z0) or not (0.0 < self.z0 < self.z_ref):
            raise ValueError("surface_roughness must be finite and between 0 and 6 m")
        if (not np.isfinite(self.surface_layer_max_height) or
                self.surface_layer_max_height <= self.z0):
            raise ValueError("surface_layer_max_height must be finite and greater than surface_roughness")
        if not np.isfinite(self.gust_prob) or not (0.0 <= self.gust_prob < 1.0):
            raise ValueError("gust_prob must be a probability in [0, 1) per reference second")
        self.active_gust = None
        self._next_gust_start = None
        self._last_gust_time = None
        self.gust_events_started = 0
        self.gust_event_history = []

    def _get_mean_wind(self, altitude):
        """
        Calculates wind speed based on altitude using Logarithmic Profile.
        Ref: [1] Eq 2.1: u(z) = (u*/k) * ln(z/z0)
        """
        # The neutral log law is a surface-layer model.  It is not silently
        # extrapolated above the configured domain: the altitude is HELD at
        # the limit (documented behaviour) and the caller is warned once
        # through self.extrapolation_warnings (audit AE-108).
        if altitude <= self.z0:
            altitude = self.z0 + 0.01
        limit = getattr(self, "surface_layer_max_height", 100.0)
        if altitude > limit:
            altitude = limit
            self.extrapolation_warnings = getattr(self, "extrapolation_warnings", 0) + 1
            if not getattr(self, "_warned_surface_layer", False):
                self._warned_surface_layer = True
                import warnings as _w
                _w.warn("surface-layer log wind profile evaluated above its "
                         "%.0f m limit: the value is HELD at the limit, not "
                         "extrapolated (audit AE-108)" % limit, UserWarning,
                         stacklevel=3)

        # Calculate friction velocity u*
        u_star = (self.k_von * self.base_speed) / np.log(self.z_ref / self.z0)

        # Calculate wind at altitude z
        u_z = (u_star / self.k_von) * np.log(altitude / self.z0)

        # Assuming wind is blowing primarily in the +X direction
        return np.array([u_z, 0.0, 0.0])

    def _schedule_next_gust(self, after_time):
        """Schedule the next non-overlapping gust in physical time.

        ``gust_prob`` is the arrival probability over one reference second.
        It is converted to an exponential waiting-time rate, so event times
        do not depend on the cadence at which update_state is called.
        """
        if self.gust_prob <= 0.0:
            self._next_gust_start = None
            return
        rate_per_s = -np.log1p(-self.gust_prob)
        self._next_gust_start = float(after_time) + float(
            self.rng.exponential(1.0 / rate_per_s))

    def _get_gust(self, t, mean_speed):
        """Evaluate scheduled 1-cos gusts at physical time ``t`` (seconds).

        A coarse caller can under-sample a short pulse's shape, but it does
        not alter the underlying gust event schedule. Missed events are still
        advanced through so later events remain cadence independent.
        """
        t = float(t)
        if not np.isfinite(t):
            raise ValueError("gust time must be finite")
        if self._last_gust_time is not None and t < self._last_gust_time - 1e-12:
            raise ValueError("environment time moved backwards; call reset_stochastic_state() before a new run")
        self._last_gust_time = t
        if self.gust_prob <= 0.0:
            return 0.0
        if self._next_gust_start is None and self.active_gust is None:
            self._schedule_next_gust(t)
        while self._next_gust_start is not None and self._next_gust_start <= t:
            start = float(self._next_gust_start)
            duration = float(self.rng.uniform(2.0, 5.0))
            amplitude = max((52.0 / 43.0) * float(mean_speed) - 0.125, 0.0)
            event = {"start": start, "amp": amplitude, "dur": duration}
            self.gust_event_history.append(dict(event))
            self.gust_events_started += 1
            self.active_gust = event
            self._schedule_next_gust(start + duration)
            if t <= start + duration:
                elapsed = t - start
                return amplitude * 0.5 * (1.0 - np.cos(2.0 * np.pi * elapsed / duration))
            self.active_gust = None
        if self.active_gust is not None:
            event = self.active_gust
            elapsed = t - event["start"]
            if 0.0 <= elapsed <= event["dur"]:
                return event["amp"] * 0.5 * (1.0 - np.cos(2.0 * np.pi * elapsed / event["dur"]))
            if elapsed > event["dur"]:
                self.active_gust = None
        return 0.0

    def reset_stochastic_state(self, seed=None):
        """Reset gust scheduling and RNG for a reproducible new run."""
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.active_gust = None
        self._next_gust_start = None
        self._last_gust_time = None
        self.gust_events_started = 0
        self.gust_event_history = []

    def update_state(self, t, position):
        state = super().update_state(t, position)

        # 1. Calculate Mean Wind (Logarithmic Profile)
        mean_vec = self._get_mean_wind(position[2])

        # 2. Add Gust (in X direction)
        gust_mag = self._get_gust(t, mean_vec[0])
        gust_vec = np.array([gust_mag, 0.0, 0.0])

        state["wind_vec"] = mean_vec + gust_vec
        return state

# ==========================================
# 3. TURBULENT ENVIRONMENT (STOCHASTIC)
# ==========================================
class TurbulentEnvironment(WindyEnvironment):
    """
    Uses Dryden or Von Kármán turbulence models.
    Refs:
    - Von Kármán: [1] Table 3.1, Eq 4.14
    - Dryden: [3] Eq 20-22
    """
    def __init__(self, turbulence_model='Dryden', turbulence_intensity='medium', **kwargs):
        super().__init__(**kwargs)

        self.turb_model = turbulence_model    # 'Dryden' shaped approximation or 'VonKarman'
        self.intensity = turbulence_intensity # 'light', 'medium', 'severe'
        self._dryden_state = np.zeros(3)
        self._last_turbulence_time = None

        # Setup Von Karman specific parameters (Phase pre-calculation)
        if self.turb_model == 'VonKarman':
            self._setup_von_karman()

    def _setup_von_karman(self):
        """Pre-calculates random phases for Von Karman spectral synthesis."""
        self.freqs = np.linspace(0.01, 8.0, 100) # 0-8 Hz range [1]
        self.omegas = 2 * np.pi * self.freqs
        self.d_omega = self.omegas[1] - self.omegas[0]
        # Generate random phases psi for spatial/temporal consistency [1] Eq 4.14
        self.psi_u = self.rng.uniform(0, 2*np.pi, 100)
        self.psi_v = self.rng.uniform(0, 2*np.pi, 100)
        self.psi_w = self.rng.uniform(0, 2*np.pi, 100)

    def _get_von_karman_turbulence(self, x, z, t, u_mean):
        """
        Generates spatio-temporal turbulence using Von Kármán PSD.
        Ref: [1] Table 3.1
        """
        # A zero local mean wind has no defined frozen-turbulence convective
        # frequency. Use a small floor for the synthetic spectral evaluation
        # and retain the documented reduced-order interpretation.
        u_mean = max(abs(float(u_mean)), 1e-3)
        # Convert Z to feet (Paper uses imperial for scale lengths)
        z_ft = z / 0.3048

        # 1. Calculate Scale Lengths (L) and Intensities (Sigma) [1] Table 3.1
        denom = (0.177 + 0.000823 * z_ft)**1.2
        Lu_ft = z_ft / denom
        Lw_ft = z_ft

        # Convert L to meters
        L_u = Lu_ft * 0.3048
        L_w = z_ft * 0.3048 # Lw = z approx

        # Intensity
        sigma_w = 0.1 * u_mean
        sigma_u = sigma_w / ((0.177 + 0.000823 * z_ft)**0.4)
        sigma_v = sigma_u

        # 2. Calculate PSD (Power Spectral Density) [1] Table 3.1
        # v2.4 (audit AE-112): the one-sided spectra are normalized so the
        # in-band variance equals sigma^2 exactly (Parseval over the finite
        # 0.01-8 Hz synthesis band), instead of the v2.3 prefactors whose
        # realized sigma was 1.5-1.7x the declared value.  The longitudinal
        # spectrum is the standard Von Karman form; the transverse spectra
        # use the (1+8/3 x^2)/(1+4 x^2)^(11/6) isotropic-turbulence ratio
        # with the same normalization discipline.
        x_u = (1.339 * L_u * self.omegas) / u_mean
        x_w = (L_w * self.omegas) / u_mean
        ratio_tw = (1.0 + 8.0 / 3.0 * x_w ** 2) / (1.0 + 4.0 * x_w ** 2) ** (11.0 / 6.0)
        base_u = (2.0 * L_u) / (np.pi * u_mean)
        base_w = (2.0 * L_w) / (np.pi * u_mean)
        Phi_u = sigma_u ** 2 * base_u * (1.0 + x_u ** 2) ** (-5.0 / 6.0)
        Phi_v = sigma_v ** 2 * base_u * ratio_tw
        Phi_w = sigma_w ** 2 * base_w * ratio_tw
        # Parseval normalization over the actual synthesis band
        with np.errstate(divide="ignore", invalid="ignore"):
            norm_u = sigma_u ** 2 / max(np.sum(Phi_u) * self.d_omega, 1e-30)
            norm_v = sigma_v ** 2 / max(np.sum(Phi_v) * self.d_omega, 1e-30)
            norm_w = sigma_w ** 2 / max(np.sum(Phi_w) * self.d_omega, 1e-30)
        Phi_u *= norm_u
        Phi_v *= norm_v
        Phi_w *= norm_w

        # 3. Spatial Phase (Wavenumber k = omega / u) [1] Eq 5.5
        k = self.omegas / u_mean
        spatial_phase = k * x # Assuming wind in X direction

        # 4. Summation for Time Series [1] Eq 4.14
        turb_u = np.sum(np.sqrt(2 * Phi_u * self.d_omega) * np.cos(self.omegas * t + spatial_phase + self.psi_u))
        turb_v = np.sum(np.sqrt(2 * Phi_v * self.d_omega) * np.cos(self.omegas * t + spatial_phase + self.psi_v))
        turb_w = np.sum(np.sqrt(2 * Phi_w * self.d_omega) * np.cos(self.omegas * t + spatial_phase + self.psi_w))

        return np.array([turb_u, turb_v, turb_w])

    def _get_dryden_turbulence(self, z):
        """
        Generates turbulence using Dryden model (Simplified).
        Ref: [3] Eq 20-22
        """
        z_ft = z / 0.3048

        # Map intensity string to u20 (wind speed at 20ft) in m/s [3]
        u20_map = {'light': 5.14, 'medium': 12.86, 'severe': 20.57}
        u20 = u20_map.get(self.intensity, 12.86)

        if u20 == 0: return np.zeros(3)

        # Intensity Sigma [3] Eq 21
        sigma_w = 0.1 * u20
        sigma_u = sigma_w / ((0.177 + 0.000823 * z_ft)**0.4)

        # First-order discrete shaping filters approximate the rational Dryden
        # spectra.  This is a reduced-order implementation, not aircraft
        # handling-qualities validation.  The state gives non-zero lag
        # autocorrelation and is reset explicitly for reproducible runs.
        t = getattr(self, "_current_t", None)
        if t is None:
            dt = 0.1
        elif self._last_turbulence_time is None:
            dt = 0.1
        else:
            dt = max(float(t - self._last_turbulence_time), 1e-4)
        self._last_turbulence_time = t
        speed = max(abs(float(self.base_speed)), 1e-3)
        L_u = max(2.0 * max(z, 1.0), 10.0)
        L_w = max(max(z, 1.0), 5.0)
        sigma = np.array([sigma_u, sigma_u, sigma_w])
        L = np.array([L_u, L_u, L_w])
        phi = np.exp(-speed * dt / L)
        self._dryden_state = phi * self._dryden_state + np.sqrt(np.maximum(1.0 - phi**2, 0.0)) * sigma * self.rng.randn(3)
        return self._dryden_state.copy()

    def reset_stochastic_state(self, seed=None):
        super().reset_stochastic_state(seed=seed)
        self._dryden_state = np.zeros(3)
        self._last_turbulence_time = None
        self._current_t = None
        if getattr(self, "turb_model", None) == "VonKarman":
            self._setup_von_karman()

    def update_state(self, t, position):
        self._current_t = float(t)
        # Get base wind and gusts from parent (WindyEnvironment)
        state = super().update_state(t, position)

        x, y, z = position
        mean_speed = np.linalg.norm(state["wind_vec"])

        # Select Model and Calculate Turbulence
        if self.turb_model == 'VonKarman':
            turb_vec = self._get_von_karman_turbulence(x, z, t, mean_speed)
        else: # Default to Dryden
            turb_vec = self._get_dryden_turbulence(z)

        # Add turbulence to wind vector
        state["wind_vec"] += turb_vec
        return state

# ==========================================
# 4. URBAN ENVIRONMENT (SHEAR & ROUGHNESS)
# ==========================================
class UrbanEnvironment(TurbulentEnvironment):
    """
    Includes Wind Shear Gradients [3] and high surface roughness.
    Ref: [3] Eq 30-36 (Wind Shear Tensor)
    """
    def __init__(self, shear_zones=None, surface_roughness=1.0, **kwargs):
        # Urban implies rough terrain
        super().__init__(surface_roughness=surface_roughness, **kwargs)

        # Define shear zones: List of dicts
        # Example: {'pos': [x,y,z], 'tensor': [[dx,dy,dz]...], 'radius': float}
        self.shear_zones = shear_zones if shear_zones else []

    def _get_shear(self, position):
        """
        Calculates wind shear using spatial gradients (Tensors).
        Ref: [3] Eq 33: W_shear = Gradient_Tensor . Position_Vector
        """
        total_shear = np.zeros(3)

        for zone in self.shear_zones:
            center = np.array(zone['pos'])
            dist = np.linalg.norm(position - center)

            # Check if UAV is inside the shear zone
            if dist < zone['radius']:
                # Vector relative to zone center
                r_rel = position - center

                # Apply Gradient Tensor
                shear_vec = np.dot(zone['tensor'], r_rel)
                total_shear += shear_vec

        return total_shear

    def update_state(self, t, position):
        state = super().update_state(t, position)

        # Add Wind Shear
        shear_vec = self._get_shear(position)
        state["wind_vec"] += shear_vec

        return state

# ==========================================
# 5. CUSTOM ENVIRONMENT (DATASETS)
# ==========================================
class CustomEnvironment(BaseEnvironment):
    """
    Allows user-uploaded environmental datasets (CSV or JSON).
    Interpolates wind data from the file based on position/time.
    """
    def __init__(self, data_path=None, interpolation_method='linear', **kwargs):
        super().__init__(**kwargs)
        self.data_path = data_path
        self.method = interpolation_method

        # Load dataset (Assumes format: t, x, y, z, u, v, w)
        if data_path and os.path.exists(data_path):
            self.raw_data = pd.read_csv(data_path)
            print(f"Loaded custom dataset from {data_path}")
        else:
            self.raw_data = None
        # v2.4 (audit AE-110): honest interpolation bookkeeping
        self.extrapolation_warnings = 0
        self._warned_extrapolation = False
        self.last_interpolation = None

    def _dataset_bounds(self):
        xyz = self.raw_data[[c for c in ("t", "x", "y", "z")]].to_numpy(float)
        return xyz.min(axis=0), xyz.max(axis=0)

    def _inside_domain(self, q):
        lo, hi = self._dataset_bounds()
        return bool(np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9))

    def _multilinear(self, q):
        """Axis-aligned multilinear interpolation on the (t,x,y,z) grid.

        For each axis the two bracketing coordinate values are taken from the
        *unique sorted* values in the dataset; within the bracketing cell the
        value is the tensor-product linear blend of the samples in that cell
        (exact on complete grids; the test grid is complete)."""
        df = self.raw_data
        cols = {str(c).lower(): c for c in df.columns}
        axes = ("t", "x", "y", "z")
        grid_vals = {a: np.unique(df[cols[a]].to_numpy(float)) for a in axes}
        lo_hi = {}
        inside = True
        for j, a in enumerate(axes):
            gv = grid_vals[a]
            if len(gv) < 2:
                if not np.isclose(gv[0], q[j], atol=1e-9):
                    inside = False
                lo_hi[a] = (gv[0], gv[0], 0, 0)     # degenerate axis: no blend
                continue
            if q[j] < gv[0] - 1e-12 or q[j] > gv[-1] + 1e-12:
                inside = False
            i1 = int(np.searchsorted(gv, q[j]))
            i1 = min(max(i1, 1), len(gv) - 1)        # bracketing upper index
            i0 = i1 - 1
            lo_hi[a] = (gv[i0], gv[i1], i0, i1)
        if not inside:
            return None                              # caller flags extrapolation
        # gather the 2^4 corner samples and blend
        corners, frac = [], {}
        for j, a in enumerate(axes):
            v0, v1, _i0, _i1 = lo_hi[a]
            denom = (v1 - v0) if v1 > v0 else 1.0
            frac[a] = (q[j] - v0) / denom
        txyz = df[[cols[a] for a in axes]].to_numpy(float)
        uvw = df[[cols[k] for k in ("u", "v", "w")]].to_numpy(float)
        val = np.zeros(3)
        wsum = 0.0
        for code in range(16):
            bits = [(code >> b) & 1 for b in range(4)]
            key = tuple(lo_hi[a][2 + bits[i]] if len(grid_vals[a]) > 1
                        else 0 for i, a in enumerate(axes))
            p = tuple(lo_hi[a][2 + bits[i]] if len(grid_vals[a]) > 1 else 0
                      for i, a in enumerate(axes))
            # locate the sample whose axis indices are p
            mask = np.ones(len(df), dtype=bool)
            for i, a in enumerate(axes):
                gv = grid_vals[a]
                want = gv[p[i]] if len(gv) > 1 else gv[0]
                mask &= np.isclose(df[cols[a]].to_numpy(float), want, rtol=0, atol=1e-9)
            if not np.any(mask):
                continue                      # incomplete cell: skip this corner
            w = 1.0
            for i, a in enumerate(axes):
                w *= frac[a] if bits[i] else (1.0 - frac[a])
            val += w * uvw[mask][0]
            wsum += w
        if wsum <= 0.0:
            return None                        # no complete bracket: fall back
        return val / wsum

    def _idw(self, q):
        """Inverse-distance weighting over the k=5 nearest samples with the
        declared metric (1 s ~ 1 m, 10 m in x/y/z).  The method the v2.3 code
        actually executed while calling it 'linear'."""
        df = self.raw_data
        cols = {str(c).lower(): c for c in df.columns}
        txyz = df[[cols[a] for a in ("t", "x", "y", "z")]].to_numpy(float)
        d = np.linalg.norm((txyz - q) / np.array([1.0, 10.0, 10.0, 10.0]), axis=1)
        idx = np.argsort(d)[:min(5, len(d))]
        if d[idx[0]] < 1e-12:
            row = df.iloc[idx[0]]
            return np.array([float(row[cols[k]]) for k in ("u", "v", "w")])
        weights = 1.0 / np.maximum(d[idx], 1e-12)
        vals = df.iloc[idx][[cols[k] for k in ("u", "v", "w")]].to_numpy(float)
        return np.average(vals, axis=0, weights=weights)

    def update_state(self, t, position):
        state = super().update_state(t, position)

        # If data exists, update wind_vec based on interpolation
        if self.raw_data is not None:
            required = {"t", "x", "y", "z", "u", "v", "w"}
            if not required.issubset({str(c).lower() for c in self.raw_data.columns}):
                raise ValueError("custom dataset requires columns t,x,y,z,u,v,w")
            cols = {str(c).lower(): c for c in self.raw_data.columns}
            q = np.array([float(t), *np.asarray(position, dtype=float).reshape(3)])
            if self.method not in ("nearest", "linear", "idw"):
                raise ValueError("interpolation_method must be 'nearest', "
                                 "'linear' or 'idw'")
            inside = self._inside_domain(q)
            if not inside:
                self.extrapolation_warnings += 1
                if not self._warned_extrapolation:
                    self._warned_extrapolation = True
                    import warnings as _w
                    _w.warn("custom dataset queried outside its sampled "
                            "(t,x,y,z) domain: the value is an extrapolation, "
                            "not data (audit AE-110)", UserWarning, stacklevel=2)
            if self.method == "nearest":
                txyz = self.raw_data[[cols[a] for a in ("t", "x", "y", "z")]].to_numpy(float)
                d = np.linalg.norm((txyz - q) / np.array([1.0, 10.0, 10.0, 10.0]), axis=1)
                row = self.raw_data.iloc[int(np.argmin(d))]
                wind = [row[cols[k]] for k in ("u", "v", "w")]
                self.last_interpolation = "nearest"
            elif self.method == "idw":
                wind = self._idw(q)
                self.last_interpolation = "idw"
            else:                                    # 'linear' = multilinear
                ml = self._multilinear(q)
                if ml is None:
                    # no complete tensor bracket (or outside the domain):
                    # the honest fallback is nearest, never a mislabelled IDW
                    txyz = self.raw_data[[cols[a] for a in ("t", "x", "y", "z")]].to_numpy(float)
                    d = np.linalg.norm((txyz - q) / np.array([1.0, 10.0, 10.0, 10.0]), axis=1)
                    row = self.raw_data.iloc[int(np.argmin(d))]
                    wind = [row[cols[k]] for k in ("u", "v", "w")]
                    self.last_interpolation = "nearest-fallback (not multilinear)"
                else:
                    wind = ml
                    self.last_interpolation = "multilinear"
            state["wind_vec"] = np.asarray(wind, dtype=float)
        return state

# ==========================================
# EXAMPLE USAGE (MAIN BLOCK)
# ==========================================
if __name__ == "__main__":
    print("--- Testing Environment Module ---")

    # 1. Calm Environment
    env_calm = BaseEnvironment()
    state_calm = env_calm.step(0.1, np.array([0,0,10]))
    print(f"Calm Wind: {state_calm['wind_vec']}")

    # 2. Windy Environment (Log Profile + Gust)
    env_windy = WindyEnvironment(base_speed=5.0, surface_roughness=0.1)
    state_windy = env_windy.step(0.1, np.array([0,0,10]))
    print(f"Windy Wind (at 10m): {state_windy['wind_vec']}")

    # 3. Turbulent Environment (Von Karman)
    env_turb_vk = TurbulentEnvironment(turbulence_model='VonKarman', base_speed=10.0)
    state_turb = env_turb_vk.step(0.1, np.array([10,0,10]))
    print(f"Turbulent (Von Karman) Wind: {state_turb['wind_vec']}")

    # 4. Urban Environment (Shear + Turbulent)
    # Define a shear zone tensor (dWind / dPosition)
    # Strong vertical shear (dw/dz) and horizontal shear (du/dx)
    shear_tensor = np.array([
        [0.05, 0.0, 0.0], # du/dx, du/dy, du/dz
        [0.0, 0.0, 0.0], # dv/dx ...
        [0.0, 0.0, 0.1]  # dw/dz (Vertical wind gradient)
    ])
    zone = {'pos': [50, 0, 50], 'tensor': shear_tensor, 'radius': 30}

    env_urban = UrbanEnvironment(shear_zones=[zone], surface_roughness=1.0)
    # Position UAV inside the shear zone
    state_urban = env_urban.step(0.1, np.array([60, 0, 50]))
    print(f"Urban Wind (with shear): {state_urban['wind_vec']}")
