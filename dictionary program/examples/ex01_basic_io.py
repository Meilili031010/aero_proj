"""
Example 01 -- Basic input / output with JSBSim, two ways:
  (A) the raw JSBSim API   (fdm[...] properties)  -- what everything is built on
  (B) the X8Sim wrapper    (SI units, named functions)

Run:  python ex01_basic_io.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jsbsim  # noqa: E402
from x8_dictionary import X8Sim, PROJECT_ROOT, lookup, FT2M, M2FT  # noqa: E402

# ---------------------------------------------------------------------------------
# (A) RAW JSBSim
# ---------------------------------------------------------------------------------
fdm = jsbsim.FGFDMExec(str(PROJECT_ROOT))   # folder that contains aircraft/x8/x8.xml
fdm.set_debug_level(0)                      # silence the console
fdm.load_model("x8")
fdm.set_dt(1 / 120)                          # 120 Hz integration

# initial conditions (always in JSBSim units: ft, ft/s, deg)
fdm["ic/h-agl-ft"] = 50 * M2FT
fdm["ic/vt-fps"] = 18 * M2FT
fdm["ic/psi-true-deg"] = 0.0
fdm.run_ic()                                 # apply ICs, time = 0

# inputs
fdm["fcs/throttle-cmd-norm"] = 0.3
fdm["fcs/elevator-cmd-norm"] = 0.07

# advance 1 second
for _ in range(120):
    fdm.run()

# outputs
print("(A) raw API after 1 s:")
print("   t        =", fdm.get_sim_time())
print("   h [m]    =", fdm["position/h-agl-ft"] * FT2M)
print("   Va [m/s] =", fdm["velocities/vt-fps"] * FT2M)
print("   alpha    =", fdm["aero/alpha-deg"], "deg")
print("   thrust   =", fdm["propulsion/x8-thrust-N"], "N")

# ---------------------------------------------------------------------------------
# (B) X8Sim wrapper -- the same thing in SI with named functions
# ---------------------------------------------------------------------------------
sim = X8Sim(dt=1 / 120)
sim.init(altitude=50, airspeed=18, heading_deg=0)
sim.set_controls(elevator=0.07, aileron=0.0, throttle=0.3)
sim.run_for(1.0)

print("\n(B) wrapper after 1 s:")
print("   state    =", {k: round(v, 3) for k, v in sim.get_state().items()})
print("   airdata  =", {k: round(v, 3) for k, v in sim.airdata().items()})
print("   controls =", {k: round(v, 3) for k, v in sim.get_controls().items()})
print("   forces   =", {k: round(v, 3) for k, v in sim.forces_moments().items()})
print("   mass     =", {k: round(v, 4) for k, v in sim.mass_properties().items()})
print("   x vector =", sim.state_vector().round(3))

# any property not wrapped: sim.get / sim.set (or sim.fdm[...])
print("   Nz       =", sim.get("accelerations/Nz"), "g")

# ---------------------------------------------------------------------------------
# Finding property names
# ---------------------------------------------------------------------------------
print("\nDictionary look-up for 'sink':")
for cat, path, unit, acc, desc in lookup("sink"):
    print(f"   [{acc}] {path}  ({unit})  {desc}")

print("\nLive JSBSim catalog entries containing 'alpha':")
for line in sim.catalog("alpha"):
    print("  ", line)
