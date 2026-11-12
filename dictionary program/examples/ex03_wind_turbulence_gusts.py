"""
Example 03 -- Every way to put unsteady flow into the simulation.

  1. steady wind                 sim.set_steady_wind() / sim.set_wind_from()
  2. Dryden turbulence           sim.set_turbulence("dryden", ...)
  3. JSBSim 1-cosine gust        sim.start_cosine_gust(...)
  4. Python wind fields          WindShear, Microburst, DiscreteGustSequence -> sim.set_gust()
For each case the aircraft starts trimmed with FIXED controls (open loop) so you can see the
pure disturbance response. Results go to wind_<case>.csv.

Run:  python ex03_wind_turbulence_gusts.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from x8_dictionary import (X8Sim, Logger, WindShear, Microburst, DiscreteGustSequence,  # noqa: E402
                           combine, RAD2DEG)

OUT = Path(__file__).resolve().parent
sim = X8Sim()


def run(name, setup, field=None, T=10.0):
    trim = sim.trim(airspeed=18, gamma_deg=0, altitude=60, pn=-200)
    sim.clear_wind()
    setup()
    log = Logger()
    while sim.time < T:
        if field is not None:                              # Python wind field -> gust input
            sim.set_gust(*field(sim.time, *sim.position_ned()))
        sim.step()
        log.record(sim)
    log.to_csv(OUT / f"wind_{name}.csv")
    a = log.array
    print(f"{name:12s} dh = {a('h')[-1] - 60:+7.2f} m   Va range = [{a('Va').min():5.2f}, {a('Va').max():5.2f}]"
          f"   alpha range = [{a('alpha').min() * RAD2DEG:+6.2f}, {a('alpha').max() * RAD2DEG:+6.2f}] deg"
          f"   max|phi| = {abs(a('phi')).max() * RAD2DEG:5.2f} deg")
    return trim


# 1. steady 5 m/s headwind (flying north, wind FROM north)
run("steady", lambda: sim.set_wind_from(5.0, from_deg=0.0))

# 2. Dryden turbulence, "moderate" (wind at 20 ft = 15 m/s), reproducible seed
run("dryden", lambda: sim.set_turbulence("dryden", wind20=15.0, severity=3, seed=42))

# 3. JSBSim 1-cosine vertical gust: 3 m/s DOWN-draft (NED +z) for 1 s at t = 0
run("cosine", lambda: sim.start_cosine_gust(3.0, direction=(0, 0, 1), frame="ned",
                                            ramp_up=0.5, hold=1.0, ramp_down=0.5))

# 4a. microburst centred 100 m ahead of the start point
run("microburst", lambda: None, field=Microburst(center_n=-100, r_core=60, w_max=3, u_max=5, h_out=80))

# 4b. scheduled gust sequence + boundary-layer shear (deterministic -> same every run)
run("sequence", lambda: None,
    field=combine(WindShear(w_ref=3.0, from_deg=0.0),
                  DiscreteGustSequence([(1.0, 1.0, (0, 0, -2.0)),     # 2 m/s updraft at t=1 s
                                        (4.0, 2.0, (0, 3.0, 0))])))   # 3 m/s side gust at t=4 s

print("\nWind components are readable at any time with sim.get_wind():")
print(sim.get_wind())
