import jsbsim
from header import *
import numpy as np

class State:
       # ---------------------------------------------------------------- 2.1 set-up
    def __init__(self, dt: float = 1 / 120, root: str | Path = PROJECT_ROOT,
                 aircraft: str = "x8", debug_level: int = 0, write_csv: bool = False):

        if not write_csv:
            jsbsim.set_logger(_QuietOutputLogger())
        self.fdm = jsbsim.FGFDMExec(str(root))
        self.fdm.set_debug_level(debug_level)       # 0 = silent, 1 = normal, 2+ = verbose
        self.fdm.load_model(aircraft)
        if not write_csv:                           # x8.xml asks for JSBoutX8.csv; off by default
            self.fdm.set_output_filename(0, os.path.join(tempfile.gettempdir(), "x8_jsbsim_unused.csv"))
            self.fdm.disable_output()
        self.fdm.set_dt(dt)
        self.dt = dt
        self._origin = (0.0, 0.0)                   # (lat_gc_rad, lon_rad) of pn = pe = 0
        self._ground_ft = 0.0

    def init(self, altitude: float = 50.0, airspeed: float = 18.0, heading_deg: float = 0.0,
             pn: float = 0.0, pe: float = 0.0, gamma_deg: float = 0.0, alpha_deg: float | None = None,
             phi_deg: float = 0.0, beta_deg: float = 0.0, pqr=(0.0, 0.0, 0.0),
             ground_elevation: float = 0.0, lat_deg: float = 0.0, lon_deg: float = 0.0,
             controls: dict | None = None):
        """Set initial conditions and call run_ic().

        altitude          height above ground [m]
        airspeed          true airspeed [m/s] (still air)
        heading_deg       psi [deg], 0 = north. For landing put the runway along north.
        pn, pe            start position [m] relative to the origin (lat_deg, lon_deg).
                          Example: pn = -300 means 300 m before the touchdown point.
        gamma_deg         flight path angle [deg]
        alpha_deg         if given, theta = alpha + gamma (wings level). Else JSBSim default.
        ground_elevation  terrain height above sea level [m]
        controls          optional {"elevator":.., "aileron":.., "throttle":..}
        """
        f = self.fdm
        lat0, lon0 = lat_deg * DEG2RAD, lon_deg * DEG2RAD
        R = 20925646.3 * FT2M                       # WGS84 equatorial radius [m] (approximation)
        self._origin = (lat0, lon0)
        self._ground_ft = ground_elevation * M2FT

        f["ic/lat-gc-rad"] = lat0 + pn / R
        f["ic/long-gc-rad"] = lon0 + pe / (R * math.cos(lat0))
        f["ic/terrain-elevation-ft"] = self._ground_ft
        f["ic/h-agl-ft"] = altitude * M2FT
        f["ic/psi-true-deg"] = heading_deg
        f["ic/phi-deg"] = phi_deg
        f["ic/beta-deg"] = beta_deg
        f["ic/p-rad_sec"], f["ic/q-rad_sec"], f["ic/r-rad_sec"] = pqr
        if alpha_deg is None:
            f["ic/vt-fps"] = airspeed * M2FT
            f["ic/gamma-deg"] = gamma_deg
        else:  # set body velocities directly -> exact alpha and gamma (no wind)
            a = alpha_deg * DEG2RAD
            f["ic/u-fps"] = airspeed * math.cos(a) * M2FT
            f["ic/v-fps"] = 0.0
            f["ic/w-fps"] = airspeed * math.sin(a) * M2FT
            f["ic/theta-deg"] = alpha_deg + gamma_deg
        if controls:
            self.set_controls(**controls)
        f.set_sim_time(0.0)                         # run_ic() alone keeps the old clock
        f.run_ic()
        # Use the realised position as the origin reference so pn/pe are exact.
        self._origin = (f["position/lat-gc-rad"] - pn / self._earth_radius(),
                        f["position/long-gc-rad"] - pe / (self._earth_radius() * math.cos(lat0)))

    def reset(self):
        """Return to the last initial condition (same as fdm.reset_to_initial_conditions(0))."""
        self.fdm.reset_to_initial_conditions(0)

    # ---------------------------------------------------------------- 2.2 raw access
    def get(self, path: str) -> float:
        """Read any property, e.g. sim.get('aero/alpha-deg')."""
        return self.fdm[path]

    def set(self, path: str, value: float):
        """Write any property, e.g. sim.set('atmosphere/turb-type', 3)."""
        self.fdm[path] = value

    def catalog(self, filt: str = "") -> list[str]:
        """List live properties containing `filt` (empty string = all ~480 properties)."""
        return [s for s in self.fdm.query_property_catalog(filt).split("\n") if s.strip()]

    # ---------------------------------------------------------------- 2.3 controls
    def set_controls(self, elevator: float | None = None, aileron: float | None = None,
                     throttle: float | None = None):
        """elevator, aileron in [-1, 1] (= +/-30 deg); throttle in [0, 1]. None = unchanged.
        Values outside the range are clipped by the FCS in x8.xml."""
        if elevator is not None:
            self.fdm["fcs/elevator-cmd-norm"] = elevator
        if aileron is not None:
            self.fdm["fcs/aileron-cmd-norm"] = aileron
        if throttle is not None:
            self.fdm["fcs/throttle-cmd-norm"] = throttle

    def get_controls(self) -> dict:
        """Commands and the resulting surface deflections / thrust."""
        f = self.fdm
        return {
            "elevator_cmd": f["fcs/elevator-cmd-norm"],
            "aileron_cmd": f["fcs/aileron-cmd-norm"],
            "throttle_cmd": f["fcs/throttle-cmd-norm"],
            "elevator_rad": f["fcs/elevator-pos-rad"],
            "aileron_rad": f["fcs/effective-aileron-pos"],
            "thrust_N": f["propulsion/x8-thrust-N"],
        }

    # ---------------------------------------------------------------- 2.4 stepping
    def step(self, n: int = 1) -> bool:
        """Advance n time steps of dt. Call the wind models (PART 3) before this."""
        ok = True
        for _ in range(n):
            ok = self.fdm.run()
        return ok

    def run_for(self, seconds: float, callback=None):
        """Run for `seconds`. callback(sim) is called before every step (put a controller there)."""
        for _ in range(int(round(seconds / self.dt))):
            if callback is not None:
                callback(self)
            self.fdm.run()

    @property
    def time(self) -> float:
        return self.fdm.get_sim_time()

    # ---------------------------------------------------------------- 2.5 state output
    def _earth_radius(self) -> float:
        return self.fdm["position/radius-to-vehicle-ft"] * FT2M - self.fdm["position/h-sl-ft"] * FT2M

    def position_ned(self) -> tuple[float, float, float]:
        """(pn, pe, h_agl) in metres relative to the origin set in init()."""
        f = self.fdm
        R = self._earth_radius()
        lat0, lon0 = self._origin
        pn = (f["position/lat-gc-rad"] - lat0) * R
        pe = (f["position/long-gc-rad"] - lon0) * R * math.cos(lat0)
        return pn, pe, f["position/h-agl-ft"] * FT2M

    def get_state(self) -> dict:
        """The full 12-state rigid body state in SI units (see STATE_NAMES)."""
        f = self.fdm
        pn, pe, h = self.position_ned()
        return {
            "pn": pn, "pe": pe, "h": h,
            "u": f["velocities/u-fps"] * FT2M,
            "v": f["velocities/v-fps"] * FT2M,
            "w": f["velocities/w-fps"] * FT2M,
            "phi": f["attitude/phi-rad"],
            "theta": f["attitude/theta-rad"],
            "psi": f["attitude/psi-rad"],
            "p": f["velocities/p-rad_sec"],
            "q": f["velocities/q-rad_sec"],
            "r": f["velocities/r-rad_sec"],
        }

    def state_vector(self) -> np.ndarray:
        """get_state() as a numpy array ordered like STATE_NAMES."""
        s = self.get_state()
        return np.array([s[k] for k in STATE_NAMES])

    def airdata(self) -> dict:
        """Quantities a landing controller usually needs."""
        f = self.fdm
        return {
            "Va": f["velocities/vt-fps"] * FT2M,                 # true airspeed [m/s]
            "Vg": f["velocities/vg-fps"] * FT2M,                 # ground speed [m/s]
            "alpha": f["aero/alpha-rad"],                        # [rad]
            "beta": f["aero/beta-rad"],                          # [rad]
            "gamma": f["flight-path/gamma-rad"],                 # [rad], inertial
            "course": f["flight-path/psi-gt-rad"],               # [rad]
            "climb_rate": f["velocities/h-dot-fps"] * FT2M,      # [m/s], + up
            "sink_rate": f["velocities/v-down-fps"] * FT2M,      # [m/s], + down
            "qbar": f["aero/qbar-psf"] * PSF2PA,                 # [Pa]
            "rho": f["atmosphere/rho-slugs_ft3"] * SLUGFT3_2KGM3,  # [kg/m^3]
            "Nz": f["accelerations/Nz"],                         # [g]
        }

    def forces_moments(self) -> dict:
        """Body-axis forces [N] and moments [N m]."""
        f = self.fdm
        return {
            "Fx_aero": f["forces/fbx-aero-lbs"] * LBF2N,
            "Fy_aero": f["forces/fby-aero-lbs"] * LBF2N,
            "Fz_aero": f["forces/fbz-aero-lbs"] * LBF2N,
            "Lift": f["forces/fwz-aero-lbs"] * LBF2N,          # JSBSim wind-axis forces are
            "Drag": f["forces/fwx-aero-lbs"] * LBF2N,          # reported as +Drag, +Side, +Lift
            "Thrust": f["propulsion/x8-thrust-N"],
            "L": f["moments/l-total-lbsft"] * LBFFT2NM,
            "M": f["moments/m-total-lbsft"] * LBFFT2NM,
            "N": f["moments/n-total-lbsft"] * LBFFT2NM,
        }

    def mass_properties(self) -> dict:
        f = self.fdm
        return {
            "mass": f["inertia/mass-slugs"] * SLUG2KG,
            "Ixx": f["inertia/ixx-slugs_ft2"] * SLUGFT2_2KGM2,
            "Iyy": f["inertia/iyy-slugs_ft2"] * SLUGFT2_2KGM2,
            "Izz": f["inertia/izz-slugs_ft2"] * SLUGFT2_2KGM2,
            "Ixz": f["inertia/ixz-slugs_ft2"] * SLUGFT2_2KGM2,
            "S": f["metrics/Sw-sqft"] * FT2M ** 2,
            "b": f["metrics/bw-ft"] * FT2M,
            "c": f["metrics/cbarw-ft"] * FT2M,
        }

    # ---------------------------------------------------------------- 2.6 wind
    def set_steady_wind(self, north: float = 0.0, east: float = 0.0, down: float = 0.0):
        """Constant wind in NED [m/s]: the direction the air moves TO.
        Headwind for a north-bound landing:  set_steady_wind(north=-5)."""
        self.fdm["atmosphere/wind-north-fps"] = north * M2FT
        self.fdm["atmosphere/wind-east-fps"] = east * M2FT
        self.fdm["atmosphere/wind-down-fps"] = down * M2FT

    def set_wind_from(self, speed: float, from_deg: float):
        """Meteorological convention: wind of `speed` m/s blowing FROM `from_deg`
        (e.g. from_deg = 0 is a north wind = headwind when flying north)."""
        to = (from_deg + 180.0) * DEG2RAD
        self.set_steady_wind(north=speed * math.cos(to), east=speed * math.sin(to))

    def set_turbulence(self, kind: str = "dryden", wind20: float = 7.5, severity: int = 3,
                       seed: int | None = None):
        """Continuous turbulence.
        kind     : "none", "dryden" (MIL-F-8785C, type 3), "tustin" (Dryden w/ Tustin, type 4),
                   "culp" (type 2)
        wind20   : wind speed at 20 ft AGL [m/s]  (drives low-altitude intensity)
                   light ~ 7.5 m/s, moderate ~ 15 m/s, severe ~ 23 m/s
        severity : probability-of-exceedance index 1..7 (high altitude part; 3 = moderate)
        seed     : random seed for reproducibility (set BEFORE the run starts)."""
        types = {"none": 0, "culp": 2, "dryden": 3, "tustin": 4}
        f = self.fdm
        if seed is not None:
            f["atmosphere/randomseed"] = seed
        f["atmosphere/turb-type"] = types[kind]
        f["atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps"] = wind20 * M2FT
        f["atmosphere/turbulence/milspec/severity"] = severity

    def start_cosine_gust(self, magnitude: float, direction=(0.0, 0.0, 1.0), frame: str = "ned",
                          ramp_up: float = 0.5, hold: float = 1.0, ramp_down: float = 0.5):
        """Fire a JSBSim 1-cosine discrete gust NOW.
        magnitude [m/s]; direction vector (normalised by JSBSim); frame "body" | "wind" | "ned".
        Example: vertical downdraft 3 m/s -> start_cosine_gust(3, (0, 0, 1), "ned")."""
        f = self.fdm
        f["atmosphere/cosine-gust/magnitude-ft_sec"] = magnitude * M2FT
        f["atmosphere/cosine-gust/frame"] = {"body": 1, "wind": 2, "ned": 3}[frame]
        f["atmosphere/cosine-gust/X-velocity-ft_sec"] = direction[0]
        f["atmosphere/cosine-gust/Y-velocity-ft_sec"] = direction[1]
        f["atmosphere/cosine-gust/Z-velocity-ft_sec"] = direction[2]
        f["atmosphere/cosine-gust/startup-duration-sec"] = ramp_up
        f["atmosphere/cosine-gust/steady-duration-sec"] = hold
        f["atmosphere/cosine-gust/end-duration-sec"] = ramp_down
        f["atmosphere/cosine-gust/start"] = 1

    def set_gust(self, north: float = 0.0, east: float = 0.0, down: float = 0.0):
        """Extra NED wind [m/s] on top of the steady wind. Overwrite it every step to
        create ANY time/space varying flow (this is what PART 3 wind fields use)."""
        self.fdm["atmosphere/gust-north-fps"] = north * M2FT
        self.fdm["atmosphere/gust-east-fps"] = east * M2FT
        self.fdm["atmosphere/gust-down-fps"] = down * M2FT

    def get_wind(self) -> dict:
        """Wind components in NED [m/s]. 'total' = steady + gust + cosine gust + turbulence.
        Note: 'total' is updated during step(); read it after stepping."""
        f = self.fdm
        g = lambda k: f[k] * FT2M
        return {
            "steady": (g("atmosphere/wind-north-fps"), g("atmosphere/wind-east-fps"), g("atmosphere/wind-down-fps")),
            "gust": (g("atmosphere/gust-north-fps"), g("atmosphere/gust-east-fps"), g("atmosphere/gust-down-fps")),
            "turbulence": (g("atmosphere/turb-north-fps"), g("atmosphere/turb-east-fps"), g("atmosphere/turb-down-fps")),
            "total": (g("atmosphere/total-wind-north-fps"), g("atmosphere/total-wind-east-fps"),
                      g("atmosphere/total-wind-down-fps")),
            "turb_pqr": (f["atmosphere/p-turb-rad_sec"], f["atmosphere/q-turb-rad_sec"], f["atmosphere/r-turb-rad_sec"]),
        }

    def clear_wind(self):
        self.set_steady_wind()
        self.set_gust()
        self.fdm["atmosphere/turb-type"] = 0

    # ---------------------------------------------------------------- 2.7 trim
    def trim(self, airspeed: float = 18.0, gamma_deg: float = 0.0, altitude: float = 50.0,
             heading_deg: float = 0.0, pn: float = 0.0, pe: float = 0.0,
             guess=(3.0, 0.0, 0.4)) -> TrimResult:
        """Wings-level longitudinal trim in still air for a given airspeed and flight path angle.
        Unknowns  : alpha [deg], elevator cmd, throttle cmd
        Residuals : udot, wdot, qdot = 0
        The aircraft is left INITIALISED at the trim point with trim controls applied.
        (fdm.do_trim() does not work for the X8 because its thrust is not a JSBSim engine.)

        gamma_deg < 0 is a steady descent, e.g. a -4 deg glide slope.
        If the requested condition needs throttle < 0 (too steep), the throttle is clipped
        at 0 and success=False is returned.
        """
        from scipy.optimize import least_squares

        f = self.fdm

        def residual(x):
            alpha_deg, de, dt = x
            self.init(altitude=altitude, airspeed=airspeed, heading_deg=heading_deg, pn=pn, pe=pe,
                      gamma_deg=gamma_deg, alpha_deg=alpha_deg,
                      controls={"elevator": de, "aileron": 0.0, "throttle": dt})
            return np.array([f["accelerations/udot-ft_sec2"] * FT2M,
                             f["accelerations/wdot-ft_sec2"] * FT2M,
                             f["accelerations/qdot-rad_sec2"] * 10.0])

        sol = least_squares(residual, np.asarray(guess, float),
                            bounds=([-10.0, -1.0, 0.0], [15.0, 1.0, 1.0]), xtol=1e-12, ftol=1e-12)
        res = residual(sol.x)                       # leaves the sim at the solution
        a, de, dt = sol.x
        return TrimResult(airspeed, gamma_deg * DEG2RAD, a * DEG2RAD, (a + gamma_deg) * DEG2RAD,
                          de, dt, float(np.linalg.norm(res)), bool(np.linalg.norm(res) < 1e-3))

    # ---------------------------------------------------------------- 2.8 linearisation
    def set_state(self, x, controls=None):
        """Place the aircraft exactly at state x (12-vector, STATE_NAMES order, SI) via ICs.
        Wind settings are kept. The sim clock is not changed."""
        pn, pe, h, u, v, w, phi, theta, psi, p, q, r = x
        f = self.fdm
        lat0, lon0 = self._origin
        R = self._earth_radius()
        f["ic/lat-gc-rad"] = lat0 + pn / R
        f["ic/long-gc-rad"] = lon0 + pe / (R * math.cos(lat0))
        f["ic/terrain-elevation-ft"] = self._ground_ft
        f["ic/h-agl-ft"] = h * M2FT
        f["ic/phi-rad"], f["ic/theta-rad"], f["ic/psi-true-rad"] = phi, theta, psi
        f["ic/u-fps"], f["ic/v-fps"], f["ic/w-fps"] = u * M2FT, v * M2FT, w * M2FT
        f["ic/p-rad_sec"], f["ic/q-rad_sec"], f["ic/r-rad_sec"] = p, q, r
        if controls is not None:
            self.set_controls(**controls)
        f.run_ic()

    def dynamics(self, x, u) -> np.ndarray:
        """xdot = f(x, u) evaluated by JSBSim (no time advance).
        x : 12-state (STATE_NAMES), u : [elevator, aileron, throttle]."""
        self.set_state(x, {"elevator": u[0], "aileron": u[1], "throttle": u[2]})
        f = self.fdm
        return np.array([
            f["velocities/v-north-fps"] * FT2M,
            f["velocities/v-east-fps"] * FT2M,
            f["velocities/h-dot-fps"] * FT2M,
            f["accelerations/udot-ft_sec2"] * FT2M,
            f["accelerations/vdot-ft_sec2"] * FT2M,
            f["accelerations/wdot-ft_sec2"] * FT2M,
            f["velocities/phidot-rad_sec"],
            f["velocities/thetadot-rad_sec"],
            f["velocities/psidot-rad_sec"],
            f["accelerations/pdot-rad_sec2"],
            f["accelerations/qdot-rad_sec2"],
            f["accelerations/rdot-rad_sec2"],
        ])

    def linearize(self, x0=None, u0=None, eps: float = 1e-4):
        """Central-difference Jacobians  A = df/dx, B = df/du  around (x0, u0).
        Defaults: current state and current controls (call trim() first!).
        Returns A (12x12), B (12x3) and handy index lists for the decoupled sub-systems:
          lon = [u, w, q, theta, h]     with inputs [elevator, throttle]
          lat = [v, p, r, phi, psi]     with input  [aileron]
        Example: A_lon = A[np.ix_(lon, lon)], B_lon = B[np.ix_(lon, [0, 2])]."""
        x0 = self.state_vector() if x0 is None else np.asarray(x0, float)
        if u0 is None:
            c = self.get_controls()
            u0 = np.array([c["elevator_cmd"], c["aileron_cmd"], c["throttle_cmd"]])
        n, m = len(x0), len(u0)
        A, B = np.zeros((n, n)), np.zeros((n, m))
        for i in range(n):
            d = np.zeros(n); d[i] = eps
            A[:, i] = (self.dynamics(x0 + d, u0) - self.dynamics(x0 - d, u0)) / (2 * eps)
        for j in range(m):
            d = np.zeros(m); d[j] = eps
            B[:, j] = (self.dynamics(x0, u0 + d) - self.dynamics(x0, u0 - d)) / (2 * eps)
        self.set_state(x0, {"elevator": u0[0], "aileron": u0[1], "throttle": u0[2]})  # restore
        idx = {k: i for i, k in enumerate(STATE_NAMES)}
        lon = [idx[k] for k in ("u", "w", "q", "theta", "h")]
        lat = [idx[k] for k in ("v", "p", "r", "phi", "psi")]
        return A, B, lon, lat

    # ---------------------------------------------------------------- 2.9 snapshots
    def save_state(self) -> dict:
        """Snapshot = state + controls + time. Cheap; use for rollouts / tree search / pruning:
            snap = sim.save_state(); ...try a branch...; sim.restore_state(snap)
        Stored: 12 states, controls, sim time, steady wind and manual gust (set_gust).
        Limitation: turbulence filter internals and random-number state are NOT stored,
        so after a restore the turbulence realisation differs. For deterministic branches
        use the Python wind fields of PART 3 (they are functions of time and position)."""
        c = self.get_controls()
        return {"x": self.state_vector(), "time": self.time,
                "u": (c["elevator_cmd"], c["aileron_cmd"], c["throttle_cmd"]),
                "wind": {k: self.fdm[k] for k in _SNAPSHOT_WIND}}

    def restore_state(self, snap: dict):
        # The wind must be restored BEFORE run_ic(): JSBSim seeds its multistep integrator
        # history with the derivatives computed there.
        for k, v in snap["wind"].items():
            self.fdm[k] = v
        e, a, t = snap["u"]
        self.set_state(snap["x"], {"elevator": e, "aileron": a, "throttle": t})
        self.fdm.set_sim_time(snap["time"])

    # ---------------------------------------------------------------- 2.10 landing
    def has_touched_down(self, h_contact: float = 0.0) -> bool:
        """True once the CG is at or below `h_contact` metres above the ground.
        The X8 model has no landing gear, so nothing stops it at the ground by itself.
        A reasonable contact height for the X8 belly is ~0.05-0.1 m."""
        return self.fdm["position/h-agl-ft"] * FT2M <= h_contact

    def touchdown_report(self) -> dict:
        """Metrics commonly used to score a landing (call when has_touched_down() is True)."""
        s, a = self.get_state(), self.airdata()
        return {
            "time": self.time,
            "pn": s["pn"], "pe": s["pe"],                      # touchdown point vs. target (0, 0)
            "sink_rate": a["sink_rate"],                       # m/s, want small (< ~1 m/s)
            "airspeed": a["Va"], "ground_speed": a["Vg"],
            "pitch_deg": s["theta"] * RAD2DEG, "roll_deg": s["phi"] * RAD2DEG,
            "heading_deg": s["psi"] * RAD2DEG,
        }