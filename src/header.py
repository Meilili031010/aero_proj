from __future__ import annotations
import numpy as np
import math
from pathlib import Path
from dataclasses import dataclass

# ===================================================================================
# PART 0  Unit conversions
# ===================================================================================
FT2M = 0.3048                 # ft      -> m
M2FT = 1.0 / FT2M             # m       -> ft
LBF2N = 4.4482216152605       # lbf     -> N
N2LBF = 1.0 / LBF2N
LBFFT2NM = LBF2N * FT2M       # lbf*ft  -> N*m
SLUG2KG = 14.593902937        # slug    -> kg
SLUGFT2_2KGM2 = 1.3558179483  # slug*ft^2 -> kg*m^2
SLUGFT3_2KGM3 = 515.378818    # slug/ft^3 -> kg/m^3
PSF2PA = 47.880258888         # lbf/ft^2 -> Pa
KTS2MS = 0.514444             # knots   -> m/s
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi
G0 = 9.80665                  # m/s^2

# X8 thrust model (same constants as the "X8 thrust" system in aircraft/x8/x8.xml)
#   T = rho * THRUST_SE * dt * (Va + dt * (THRUST_KM - Va)) * (THRUST_KM - Va)
THRUST_SE = 0.026784          # Sprop * eta [m^2]
THRUST_KM = 37.42             # [m/s]

STATE_NAMES = ["pn", "pe", "h", "u", "v", "w", "phi", "theta", "psi", "p", "q", "r"]
SNAPSHOT_WIND = [f"atmosphere/{kind}-{d}-fps" for kind in ("wind", "gust")
                 for d in ("north", "east", "down")]

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IPN, IPE, IH, IV, IGAM, ICHI = range(6)

# ===================================================================================
# PART 1  The property dictionary
# -----------------------------------------------------------------------------------
# access:  R   = read only (output of the simulation)
#          W   = write (an input you set)
#          RW  = can be read and written
#          IC  = initial condition: set it, then call fdm.run_ic() (X8Sim.init does this)
# Naming convention in JSBSim: "<category>/<name>-<unit>", e.g. velocities/u-fps.
# All properties are accessed with   fdm["path"]   or   fdm["path"] = value
# ===================================================================================
PROPERTIES: dict[str, dict[str, tuple[str, str, str]]] = {

    # ---------------------------------------------------------------- controls (inputs)
    "fcs": {
        "fcs/elevator-cmd-norm":      ("-1..1", "W", "Elevator command. +1 = +30 deg = trailing edge down = nose DOWN"),
        "fcs/aileron-cmd-norm":       ("-1..1", "W", "Aileron command, +/-30 deg on both ailerons"),
        "fcs/throttle-cmd-norm":      ("0..1",  "W", "Throttle command (drives the identified thrust model)"),
        "fcs/rudder-cmd-norm":        ("-1..1", "W", "Exists in JSBSim but UNUSED by the X8 (no rudder)"),
        "fcs/pitch-sum":              ("-1..1", "R", "Clipped elevator command"),
        "fcs/roll-sum":               ("-1..1", "R", "Clipped aileron command"),
        "fcs/throttle-sat":           ("0..1",  "R", "Clipped throttle actually used by the thrust model"),
        "fcs/elevator-pos-rad":       ("rad",   "R", "Actual elevator deflection used by the aero model"),
        "fcs/elevator-pos-deg":       ("deg",   "R", "Actual elevator deflection"),
        "fcs/left-aileron-pos-rad":   ("rad",   "R", "Left aileron deflection"),
        "fcs/right-aileron-pos-rad":  ("rad",   "R", "Right aileron deflection"),
        "fcs/effective-aileron-pos":  ("rad",   "R", "Mean aileron deflection used by the aero model"),
        "fcs/elevator-actuator/malfunction/fail_stuck":  ("bool", "RW", "Failure injection: freeze elevator"),
        "fcs/elevator-actuator/malfunction/fail_zero":   ("bool", "RW", "Failure injection: elevator -> 0"),
        "fcs/elevator-actuator/malfunction/fail_hardover": ("bool", "RW", "Failure injection: elevator hard-over"),
        "fcs/elevator-actuator/saturated": ("bool", "R", "Elevator at its clip limit"),
    },

    # ---------------------------------------------------------------- thrust model
    "propulsion": {
        "propulsion/x8-thrust-N":        ("N",   "R", "Thrust from Reinhardt 2022 Eq.14 (body +x, through CG)"),
        "propulsion/x8-thrust-lbf":      ("lbf", "R", "Same thrust in lbf (written to external_reactions/prop/magnitude)"),
        "propulsion/x8-va-ms":           ("m/s", "R", "Airspeed used by the thrust model"),
        "external_reactions/prop/magnitude": ("lbf", "RW", "Thrust force magnitude (overwritten each step by the system)"),
    },

    # ---------------------------------------------------------------- initial conditions
    "ic": {
        "ic/h-sl-ft":        ("ft",   "IC", "Altitude above sea level"),
        "ic/h-agl-ft":       ("ft",   "IC", "Altitude above ground"),
        "ic/terrain-elevation-ft": ("ft", "IC", "Terrain elevation (ground height) - your 'runway' height"),
        "ic/lat-geod-deg":   ("deg",  "IC", "Geodetic latitude"),
        "ic/long-gc-deg":    ("deg",  "IC", "Longitude"),
        "ic/lat-gc-rad":     ("rad",  "IC", "Geocentric latitude"),
        "ic/long-gc-rad":    ("rad",  "IC", "Longitude"),
        "ic/vt-fps":         ("ft/s", "IC", "True airspeed"),
        "ic/vc-kts":         ("kt",   "IC", "Calibrated airspeed"),
        "ic/u-fps":          ("ft/s", "IC", "Body x velocity (w.r.t. ground)"),
        "ic/v-fps":          ("ft/s", "IC", "Body y velocity"),
        "ic/w-fps":          ("ft/s", "IC", "Body z velocity"),
        "ic/vn-fps":         ("ft/s", "IC", "North velocity"),
        "ic/ve-fps":         ("ft/s", "IC", "East velocity"),
        "ic/vd-fps":         ("ft/s", "IC", "Down velocity"),
        "ic/alpha-deg":      ("deg",  "IC", "Angle of attack"),
        "ic/beta-deg":       ("deg",  "IC", "Sideslip"),
        "ic/gamma-deg":      ("deg",  "IC", "Flight path angle (negative = descending)"),
        "ic/phi-deg":        ("deg",  "IC", "Roll angle"),
        "ic/theta-deg":      ("deg",  "IC", "Pitch angle"),
        "ic/psi-true-deg":   ("deg",  "IC", "Heading (0 = north)"),
        "ic/p-rad_sec":      ("rad/s","IC", "Roll rate"),
        "ic/q-rad_sec":      ("rad/s","IC", "Pitch rate"),
        "ic/r-rad_sec":      ("rad/s","IC", "Yaw rate"),
        "ic/vw-north-fps":   ("ft/s", "IC", "Initial wind north"),
        "ic/vw-east-fps":    ("ft/s", "IC", "Initial wind east"),
        "ic/vw-down-fps":    ("ft/s", "IC", "Initial wind down"),
    },

    # ---------------------------------------------------------------- position
    "position": {
        "position/h-sl-ft":       ("ft",  "RW", "Altitude above sea level"),
        "position/h-sl-meters":   ("m",   "RW", "Altitude above sea level"),
        "position/h-agl-ft":      ("ft",  "RW", "Altitude above ground level  <- use for landing"),
        "position/lat-gc-rad":    ("rad", "RW", "Geocentric latitude"),
        "position/long-gc-rad":   ("rad", "RW", "Longitude"),
        "position/lat-geod-deg":  ("deg", "R",  "Geodetic latitude"),
        "position/long-gc-deg":   ("deg", "RW", "Longitude"),
        "position/terrain-elevation-asl-ft": ("ft", "RW", "Ground height under the aircraft"),
        "position/distance-from-start-mag-mt": ("m", "R", "Ground distance from the initial position"),
        "position/radius-to-vehicle-ft": ("ft", "R", "Distance from Earth centre"),
    },

    # ---------------------------------------------------------------- attitude
    "attitude": {
        "attitude/phi-rad":   ("rad", "R", "Roll (Euler)"),
        "attitude/theta-rad": ("rad", "R", "Pitch (Euler)"),
        "attitude/psi-rad":   ("rad", "R", "Yaw / true heading (Euler)"),
        "attitude/phi-deg":   ("deg", "R", "Roll"),
        "attitude/theta-deg": ("deg", "R", "Pitch"),
        "attitude/psi-deg":   ("deg", "R", "Heading"),
        "attitude/heading-true-rad": ("rad", "R", "True heading"),
        "navigation/actual-heading-rad": ("rad", "R", "Heading SENSOR (has a 0.003 rad bias in the model)"),
    },

    # ---------------------------------------------------------------- velocities
    "velocities": {
        "velocities/u-fps":       ("ft/s",  "R", "Body x velocity w.r.t. ground (inertial-ish)"),
        "velocities/v-fps":       ("ft/s",  "R", "Body y velocity w.r.t. ground"),
        "velocities/w-fps":       ("ft/s",  "R", "Body z velocity w.r.t. ground"),
        "velocities/u-aero-fps":  ("ft/s",  "R", "Body x velocity w.r.t. AIR (includes wind)"),
        "velocities/v-aero-fps":  ("ft/s",  "R", "Body y velocity w.r.t. air"),
        "velocities/w-aero-fps":  ("ft/s",  "R", "Body z velocity w.r.t. air"),
        "velocities/vt-fps":      ("ft/s",  "R", "True airspeed Va"),
        "velocities/vc-kts":      ("kt",    "R", "Calibrated airspeed"),
        "velocities/vg-fps":      ("ft/s",  "R", "Ground speed (horizontal)"),
        "velocities/v-north-fps": ("ft/s",  "R", "Inertial velocity north"),
        "velocities/v-east-fps":  ("ft/s",  "R", "Inertial velocity east"),
        "velocities/v-down-fps":  ("ft/s",  "R", "Inertial velocity down (sink rate)"),
        "velocities/h-dot-fps":   ("ft/s",  "R", "Climb rate (= -v-down)"),
        "velocities/p-rad_sec":   ("rad/s", "R", "Body roll rate"),
        "velocities/q-rad_sec":   ("rad/s", "R", "Body pitch rate"),
        "velocities/r-rad_sec":   ("rad/s", "R", "Body yaw rate"),
        "velocities/p-aero-rad_sec": ("rad/s", "R", "Roll rate relative to air (incl. turbulence rotation)"),
        "velocities/q-aero-rad_sec": ("rad/s", "R", "Pitch rate relative to air"),
        "velocities/r-aero-rad_sec": ("rad/s", "R", "Yaw rate relative to air"),
        "velocities/phidot-rad_sec":   ("rad/s", "R", "Euler angle rate"),
        "velocities/thetadot-rad_sec": ("rad/s", "R", "Euler angle rate"),
        "velocities/psidot-rad_sec":   ("rad/s", "R", "Euler angle rate"),
        "velocities/mach":        ("-",     "R", "Mach number"),
    },

    # ---------------------------------------------------------------- air data / aero
    "aero": {
        "aero/alpha-rad":     ("rad",  "R", "Angle of attack"),
        "aero/alpha-deg":     ("deg",  "R", "Angle of attack"),
        "aero/beta-rad":      ("rad",  "R", "Sideslip"),
        "aero/beta-deg":      ("deg",  "R", "Sideslip"),
        "aero/alphadot-rad_sec": ("rad/s", "R", "Alpha rate"),
        "aero/qbar-psf":      ("psf",  "R", "Dynamic pressure"),
        "aero/qbar-area":     ("lbf",  "R", "qbar * S"),
        "aero/Re":            ("-",    "R", "Reynolds number"),
        "aero/ci2vel":        ("s",    "R", "c / (2 Va) (pitch-rate normaliser)"),
        "aero/bi2vel":        ("s",    "R", "b / (2 Va) (roll/yaw-rate normaliser)"),
        "flight-path/gamma-rad": ("rad", "R", "Flight path angle (w.r.t. ground)"),
        "flight-path/gamma-deg": ("deg", "R", "Flight path angle"),
        "flight-path/psi-gt-rad": ("rad", "R", "Ground track angle (course)"),
        "aero/coefficient/CLo ... Cnda": ("lbf / lbf*ft", "R",
            "Each aero term, already multiplied by qbar*S (and b or c). See x8.xml <aerodynamics>"),
    },

    # ---------------------------------------------------------------- forces & moments
    "forces": {
        "forces/fbx-aero-lbs":     ("lbf", "R", "Aero force, body x"),
        "forces/fby-aero-lbs":     ("lbf", "R", "Aero force, body y"),
        "forces/fbz-aero-lbs":     ("lbf", "R", "Aero force, body z"),
        "forces/fwx-aero-lbs":     ("lbf", "R", "Drag (wind axis, reported positive)"),
        "forces/fwz-aero-lbs":     ("lbf", "R", "Lift (wind axis, reported positive)"),
        "forces/lod-norm":         ("-",   "R", "Lift / Drag"),
        "forces/fbx-external-lbs": ("lbf", "R", "External force (thrust), body x"),
        "forces/fbx-total-lbs":    ("lbf", "R", "Total force, body x"),
        "forces/fbz-total-lbs":    ("lbf", "R", "Total force, body z"),
        "forces/load-factor":      ("g",   "R", "Load factor"),
        "moments/l-aero-lbsft":    ("lbf*ft", "R", "Aero rolling moment"),
        "moments/m-aero-lbsft":    ("lbf*ft", "R", "Aero pitching moment"),
        "moments/n-aero-lbsft":    ("lbf*ft", "R", "Aero yawing moment"),
        "moments/l-total-lbsft":   ("lbf*ft", "R", "Total rolling moment"),
        "moments/m-total-lbsft":   ("lbf*ft", "R", "Total pitching moment"),
        "moments/n-total-lbsft":   ("lbf*ft", "R", "Total yawing moment"),
    },

    # ---------------------------------------------------------------- accelerations
    "accelerations": {
        "accelerations/udot-ft_sec2": ("ft/s^2",  "R", "Body-axis du/dt"),
        "accelerations/vdot-ft_sec2": ("ft/s^2",  "R", "Body-axis dv/dt"),
        "accelerations/wdot-ft_sec2": ("ft/s^2",  "R", "Body-axis dw/dt"),
        "accelerations/pdot-rad_sec2": ("rad/s^2", "R", "dp/dt"),
        "accelerations/qdot-rad_sec2": ("rad/s^2", "R", "dq/dt"),
        "accelerations/rdot-rad_sec2": ("rad/s^2", "R", "dr/dt"),
        "accelerations/Nx":           ("g", "R", "Load factor body x (accelerometer / g)"),
        "accelerations/Ny":           ("g", "R", "Load factor body y"),
        "accelerations/Nz":           ("g", "R", "Load factor body z (~1 in level flight)"),
        "accelerations/a-pilot-x-ft_sec2": ("ft/s^2", "R", "Specific force at the eye point (IMU-like)"),
        "accelerations/a-pilot-z-ft_sec2": ("ft/s^2", "R", "Specific force at the eye point"),
    },

    # ---------------------------------------------------------------- atmosphere & wind
    "atmosphere": {
        "atmosphere/rho-slugs_ft3":  ("slug/ft^3", "R", "Air density"),
        "atmosphere/T-R":            ("Rankine",   "R", "Temperature"),
        "atmosphere/P-psf":          ("psf",       "R", "Pressure"),
        "atmosphere/delta-T":        ("Rankine",   "RW", "Temperature offset from ISA"),
        # steady wind (NED, the direction the air MOVES TO)
        "atmosphere/wind-north-fps": ("ft/s", "RW", "Steady wind velocity toward north"),
        "atmosphere/wind-east-fps":  ("ft/s", "RW", "Steady wind velocity toward east"),
        "atmosphere/wind-down-fps":  ("ft/s", "RW", "Steady wind velocity downward (+ = downdraft)"),
        "atmosphere/wind-mag-fps":   ("ft/s", "RW", "Horizontal wind magnitude"),
        "atmosphere/psiw-rad":       ("rad",  "RW", "Direction the wind vector points TO (atan2(east, north)), not the meteorological FROM"),
        # manual gust: an extra NED wind you can change every time step (used by PART 3)
        "atmosphere/gust-north-fps": ("ft/s", "RW", "Manual gust north (added to steady wind)"),
        "atmosphere/gust-east-fps":  ("ft/s", "RW", "Manual gust east"),
        "atmosphere/gust-down-fps":  ("ft/s", "RW", "Manual gust down"),
        # 1-cosine discrete gust
        "atmosphere/cosine-gust/magnitude-ft_sec": ("ft/s", "RW", "1-cos gust peak speed"),
        "atmosphere/cosine-gust/frame":  ("enum", "RW", "Gust direction frame: 1=body, 2=wind, 3=NED (local)"),
        "atmosphere/cosine-gust/X-velocity-ft_sec": ("-", "RW", "Direction vector X component (normalised internally)"),
        "atmosphere/cosine-gust/Y-velocity-ft_sec": ("-", "RW", "Direction vector Y component"),
        "atmosphere/cosine-gust/Z-velocity-ft_sec": ("-", "RW", "Direction vector Z component"),
        "atmosphere/cosine-gust/startup-duration-sec": ("s", "RW", "Ramp-up time (1-cos shape)"),
        "atmosphere/cosine-gust/steady-duration-sec":  ("s", "RW", "Hold time at peak"),
        "atmosphere/cosine-gust/end-duration-sec":     ("s", "RW", "Ramp-down time"),
        "atmosphere/cosine-gust/start":  ("bool", "W", "Write 1 to fire the gust"),
        # turbulence
        "atmosphere/turb-type": ("enum", "RW", "0=none, 1=standard (old JSBSim model), 2=Culp, 3=Milspec Dryden, 4=Tustin Dryden"),
        "atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps": ("ft/s", "RW", "Dryden: wind at 20 ft (sets intensity at low alt.)"),
        "atmosphere/turbulence/milspec/severity": ("enum", "RW", "Dryden probability-of-exceedance: 0 off, 1 light(1e-2) ... 3 moderate(1e-3) ... 7 (1e-6)"),
        "atmosphere/turb-gain":  ("-",  "RW", "Types 1/2 only: turbulence gain"),
        "atmosphere/turb-rate":  ("Hz", "RW", "Types 1/2 only: turbulence rate"),
        "atmosphere/turb-rhythmicity": ("-", "RW", "Types 1/2 only"),
        "atmosphere/randomseed": ("int", "RW", "Turbulence random seed -> reproducible runs"),
        "atmosphere/turb-north-fps": ("ft/s", "R", "Current turbulence velocity north"),
        "atmosphere/turb-east-fps":  ("ft/s", "R", "Current turbulence velocity east"),
        "atmosphere/turb-down-fps":  ("ft/s", "R", "Current turbulence velocity down"),
        "atmosphere/p-turb-rad_sec": ("rad/s", "R", "Turbulence rotational component (roll)"),
        "atmosphere/q-turb-rad_sec": ("rad/s", "R", "Turbulence rotational component (pitch)"),
        "atmosphere/r-turb-rad_sec": ("rad/s", "R", "Turbulence rotational component (yaw)"),
        "atmosphere/total-wind-north-fps": ("ft/s", "R", "Steady + gust + cosine-gust + turbulence, north"),
        "atmosphere/total-wind-east-fps":  ("ft/s", "R", "Total wind east"),
        "atmosphere/total-wind-down-fps":  ("ft/s", "R", "Total wind down"),
    },

    # ---------------------------------------------------------------- mass & geometry
    "inertia": {
        "inertia/mass-slugs":     ("slug",      "R", "Mass (3.364 kg)"),
        "inertia/weight-lbs":     ("lbf",       "R", "Weight"),
        "inertia/ixx-slugs_ft2":  ("slug*ft^2", "R", "Ixx"),
        "inertia/iyy-slugs_ft2":  ("slug*ft^2", "R", "Iyy"),
        "inertia/izz-slugs_ft2":  ("slug*ft^2", "R", "Izz"),
        "inertia/ixz-slugs_ft2":  ("slug*ft^2", "R", "Ixz"),
        "inertia/cg-x-in":        ("in",        "R", "CG location"),
        "metrics/Sw-sqft":        ("ft^2",      "R", "Wing area (0.75 m^2)"),
        "metrics/bw-ft":          ("ft",        "R", "Span (2.10 m)"),
        "metrics/cbarw-ft":       ("ft",        "R", "Mean chord (0.357 m)"),
    },

    # ---------------------------------------------------------------- simulation control
    "simulation": {
        "simulation/sim-time-sec": ("s",    "R",  "Simulation time"),
        "simulation/dt":           ("s",    "R",  "Integration step (set with fdm.set_dt)"),
        "simulation/terminate":    ("bool", "RW", "Set 1 to stop scripts"),
        "simulation/integrator/rate/rotational":       ("enum", "RW", "0 none,1 rect Euler,2 trapz,3 AB2,4 AB3"),
        "simulation/integrator/rate/translational":    ("enum", "RW", "same"),
        "simulation/integrator/position/rotational":   ("enum", "RW", "same"),
        "simulation/integrator/position/translational": ("enum", "RW", "same"),
        "forces/hold-down":        ("bool", "RW", "1 = clamp the aircraft in place"),
    },

    # ---------------------------------------------------------------- FGFDMExec methods
    # Not properties: the Python API calls you will actually use.
    "api": {
        "jsbsim.FGFDMExec(root_dir)":   ("-", "call", "Create the simulator; root_dir contains aircraft/ (PROJECT_ROOT)"),
        "fdm.load_model('x8')":         ("-", "call", "Load aircraft/x8/x8.xml"),
        "fdm.set_dt(dt)":               ("s", "call", "Integration step (default 1/120 s)"),
        "fdm.run_ic()":                 ("-", "call", "Apply all ic/... properties. Does NOT reset the clock (X8Sim.init does)"),
        "fdm.run()":                    ("-", "call", "Advance ONE time step dt. Returns False when done"),
        "fdm[path] / fdm[path] = v":    ("-", "call", "Read / write a property (same as get/set_property_value)"),
        "fdm.get_sim_time()":           ("s", "call", "Current time"),
        "fdm.do_trim(1)":               ("-", "call", "Built-in trim. FAILS for the X8 (no engine) -> X8Sim.trim()"),
        "fdm.query_property_catalog(s)": ("-", "call", "List all properties containing s"),
        "fdm.print_property_catalog()": ("-", "call", "Print every property"),
        "fdm.disable_output()":         ("-", "call", "Stop writing the <output> CSV defined in x8.xml"),
        "fdm.set_output_directive(xml)": ("-", "call", "Add an extra output definition file"),
        "fdm.hold() / fdm.resume()":    ("-", "call", "Pause / resume time"),
        "fdm.reset_to_initial_conditions(0)": ("-", "call", "Go back to the last IC"),
        "fdm.get_propagate().get_uvw()": ("-", "call", "Body velocity vector [ft/s]"),
        "fdm.get_propagate().get_Tl2b()": ("-", "call", "Rotation matrix NED -> body (3x3)"),
    },
}


def lookup(text: str) -> list[tuple[str, str, str, str, str]]:
    """Return every dictionary entry whose category, path or meaning contains `text`.
    Each result is (category, path, unit, access, meaning)."""
    text = text.lower()
    hits = []
    for cat, props in PROPERTIES.items():
        for path, (unit, acc, desc) in props.items():
            if text in cat.lower() or text in path.lower() or text in desc.lower():
                hits.append((cat, path, unit, acc, desc))
    return hits


def _print_rows(rows):
    for cat, path, unit, acc, desc in rows:
        print(f"  [{acc:4}] {path:52} {unit:11} {desc}")


def print_category(category: str):
    rows = [(category, p, *v) for p, v in PROPERTIES[category].items()]
    print(f"\n== {category} ==")
    _print_rows(rows)


@dataclass
class TrimResult:
    airspeed: float      # m/s
    gamma: float         # rad
    alpha: float         # rad
    theta: float         # rad
    elevator: float      # normalised command
    throttle: float      # 0..1
    residual: float      # norm of [udot, wdot, qdot] at the solution
    success: bool