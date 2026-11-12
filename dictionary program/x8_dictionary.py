"""
x8_dictionary.py -- A look-up reference ("dictionary") for driving JSBSim with the
Skywalker X8 model from Python.

Contents
========
  PART 0  Unit conversions (JSBSim works in ft, lbf, slug, rad internally)
  PART 1  PROPERTIES: the property dictionary  { category: { property: (unit, access, meaning) } }
          + lookup(), print_category()  ->  search the dictionary from Python or the CLI
  PART 2  X8Sim: a thin, documented wrapper around jsbsim.FGFDMExec
            2.1  set-up / initial conditions          init(), reset()
            2.2  raw property access                  get(), set(), fdm[...]
            2.3  control inputs                       set_controls(), get_controls()
            2.4  time stepping                        step(), run_for()
            2.5  reading the state (SI units)         get_state(), state_vector(), airdata(), forces_moments()
            2.6  wind / turbulence / gusts            set_steady_wind(), set_turbulence(), start_cosine_gust(),
                                                      set_gust(), get_wind()
            2.7  trim                                 trim()
            2.8  linearisation (A, B matrices)        dynamics(), linearize()
            2.9  snapshot / restore (for rollouts,    save_state(), restore_state()
                 tree search, pruning)
            2.10 landing helpers                      has_touched_down(), touchdown_report()
            2.11 logging                              Logger
  PART 3  Wind fields computed in Python (time/position varying "unsteady flow")
            WindShear, Microburst, DiscreteGustSequence

Command line
============
  python x8_dictionary.py                 -> list categories
  python x8_dictionary.py wind            -> every dictionary entry containing "wind"
  python x8_dictionary.py --category fcs  -> one whole category
  python x8_dictionary.py --catalog       -> the full live JSBSim property catalog of the X8

IMPORTANT model facts for the X8 file in ../aircraft/x8/x8.xml
==============================================================
  * Flying wing. Controls: elevator (pitch), aileron (roll), throttle. NO rudder
    (fcs/rudder-cmd-norm exists in JSBSim but nothing in the model uses it).
  * Elevator/aileron commands are normalised [-1, 1] -> +/-30 deg surface deflection.
    Positive elevator command = trailing edge down = NOSE DOWN (CmDe < 0).
    Positive aileron command = right wing down roll (positive p), see example 01.
  * Throttle [0, 1]. Thrust is NOT a JSBSim engine: it is an external force computed by
    the "X8 thrust" system (Reinhardt et al. 2022). Consequence: JSBSim's built-in
    fdm.do_trim() FAILS for this model -> use X8Sim.trim() below instead.
  * There are no landing gear / contact points: the aircraft passes through the ground.
    Touchdown must be detected from altitude above ground (has_touched_down()).
"""

from __future__ import annotations

import csv
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import jsbsim
except ImportError:  # keep the dictionary usable for look-ups without jsbsim installed
    jsbsim = None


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

# Project root = folder that contains aircraft/x8/x8.xml (parent of "dictionary program")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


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


# ===================================================================================
# PART 2  X8Sim wrapper
# ===================================================================================
if jsbsim is not None:
    class _QuietOutputLogger(jsbsim.DefaultLogger):
        """JSBSim logger that drops one harmless message: with CSV output disabled, every
        run_ic() still tries to reopen the <output> file of x8.xml and reports
        'unable to open the file'. Everything else is printed as usual."""

        def __init__(self):
            super().__init__()
            self._buf = ""

        def message(self, msg):
            self._buf += msg

        def flush(self):
            if "unable to open the file" not in self._buf and "Output to this file is disabled" not in self._buf:
                super().message(self._buf)
                super().flush()
            self._buf = ""


STATE_NAMES = ["pn", "pe", "h", "u", "v", "w", "phi", "theta", "psi", "p", "q", "r"]
STATE_UNITS = ["m", "m", "m", "m/s", "m/s", "m/s", "rad", "rad", "rad", "rad/s", "rad/s", "rad/s"]
INPUT_NAMES = ["elevator", "aileron", "throttle"]
_SNAPSHOT_WIND = [f"atmosphere/{kind}-{d}-fps" for kind in ("wind", "gust") for d in ("north", "east", "down")]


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


class X8Sim:
    """Documented wrapper. Everything in SI units unless the name says otherwise.

    Coordinates used by get_state():
      pn, pe : north / east position [m] relative to the origin set in init() (e.g. the
               runway touchdown point)
      h      : height above GROUND [m]
      u,v,w  : body-axis velocity w.r.t. ground [m/s]
      phi, theta, psi : Euler angles [rad]
      p, q, r : body rates [rad/s]
    The raw JSBSim object is always available as  sim.fdm.
    """

    # ---------------------------------------------------------------- 2.1 set-up
    def __init__(self, dt: float = 1 / 120, root: str | Path = PROJECT_ROOT,
                 aircraft: str = "x8", debug_level: int = 0, write_csv: bool = False):
        if jsbsim is None:
            raise ImportError("jsbsim is not installed: pip install jsbsim")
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


# ---------------------------------------------------------------- 2.11 logging
@dataclass
class Logger:
    """Collect a time history:  log = Logger(); log.record(sim); ...; log.to_csv('run.csv')
    Extra signals: log.record(sim, ref_h=..., err=...)."""
    rows: list = field(default_factory=list)

    def record(self, sim: X8Sim, **extra):
        row = {"t": sim.time}
        row.update(sim.get_state())
        row.update(sim.airdata())
        c = sim.get_controls()
        row.update({k: c[k] for k in ("elevator_cmd", "aileron_cmd", "throttle_cmd", "thrust_N")})
        wn, we, wd = sim.get_wind()["total"]
        row.update({"wind_n": wn, "wind_e": we, "wind_d": wd})
        row.update(extra)
        self.rows.append(row)

    def array(self, key: str) -> np.ndarray:
        return np.array([r[key] for r in self.rows])

    def to_csv(self, path):
        if not self.rows:
            return
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(self.rows[0].keys()))
            w.writeheader()
            w.writerows(self.rows)


# ===================================================================================
# PART 3  Wind fields computed in Python ("unsteady flow")
# -----------------------------------------------------------------------------------
# JSBSim's own microburst cells cannot be configured from Python, so these models
# compute a wind vector from (time, position) and push it in through set_gust() each
# step. They can be combined with set_steady_wind() and set_turbulence().
#   field = Microburst(...)
#   each step:  sim.set_gust(*field(sim.time, *sim.position_ned()));  sim.step()
# Every model returns (wind_north, wind_east, wind_down) in m/s.
# ===================================================================================
class WindShear:
    """Logarithmic boundary-layer wind (speed falls to zero near the ground):
        W(h) = W_ref * ln(h / z0) / ln(h_ref / z0),   blowing FROM from_deg."""

    def __init__(self, w_ref: float = 6.0, h_ref: float = 6.0, z0: float = 0.03, from_deg: float = 0.0):
        self.w_ref, self.h_ref, self.z0 = w_ref, h_ref, z0
        self.to = (from_deg + 180.0) * DEG2RAD

    def __call__(self, t, pn, pe, h):
        h = max(h, self.z0 * 1.01)
        W = self.w_ref * math.log(h / self.z0) / math.log(self.h_ref / self.z0)
        return W * math.cos(self.to), W * math.sin(self.to), 0.0


class Microburst:
    """Simple axisymmetric downburst (vortex-ring-free 'Zhu & Etkin'-style shape, simplified):
    downdraft in the core, horizontal outflow that peaks at radius ~ r_core and decays outside.
    center_n, center_e [m]; r_core [m]; w_max downdraft [m/s]; u_max outflow [m/s];
    h_out: outflow depth [m]; active between t_on and t_off [s]."""

    def __init__(self, center_n=-80.0, center_e=0.0, r_core=60.0, w_max=2.0, u_max=4.0,
                 h_out=30.0, t_on=0.0, t_off=1e9):
        self.cn, self.ce, self.R = center_n, center_e, r_core
        self.w_max, self.u_max, self.h_out = w_max, u_max, h_out
        self.t_on, self.t_off = t_on, t_off

    def __call__(self, t, pn, pe, h):
        if not (self.t_on <= t <= self.t_off):
            return 0.0, 0.0, 0.0
        dn, de = pn - self.cn, pe - self.ce
        r = math.hypot(dn, de) + 1e-9
        x = r / self.R
        down = self.w_max * math.exp(-x ** 2) * (1.0 - math.exp(-max(h, 0.0) / self.h_out))
        radial = self.u_max * x * math.exp(0.5 * (1.0 - x ** 2)) * math.exp(-max(h, 0.0) / self.h_out)
        return radial * dn / r, radial * de / r, down


class DiscreteGustSequence:
    """A list of 1-cosine gusts in NED evaluated in Python (fully deterministic, unlike
    JSBSim's turbulence). gusts = [(t_start, duration, (amp_n, amp_e, amp_d)), ...]"""

    def __init__(self, gusts):
        self.gusts = gusts

    def __call__(self, t, pn, pe, h):
        out = np.zeros(3)
        for t0, T, amp in self.gusts:
            if t0 <= t <= t0 + T:
                out += 0.5 * (1.0 - math.cos(2.0 * math.pi * (t - t0) / T)) * np.asarray(amp)
        return tuple(out)


def combine(*fields):
    """Add several wind fields together: combine(WindShear(...), Microburst(...))."""
    def f(t, pn, pe, h):
        return tuple(sum(np.asarray(fl(t, pn, pe, h)) for fl in fields))
    return f


# ===================================================================================
# Command-line look-up
# ===================================================================================
if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        print("Categories:", ", ".join(PROPERTIES))
    elif args[0] == "--category":
        print_category(args[1])
    elif args[0] == "--catalog":
        sim = X8Sim()
        print("\n".join(sim.catalog(args[1] if len(args) > 1 else "")))
    else:
        rows = lookup(args[0])
        print(f"{len(rows)} entries matching '{args[0]}':")
        _print_rows(rows)
