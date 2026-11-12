"""
Example 04 -- Closed-loop landing in unsteady flow (TEMPLATE for your own controller).

Scenario
  Runway touchdown point at the origin, runway heading north (psi = 0).
  Start 400 m before the touchdown point on a 4 deg glide slope at 18 m/s.
  Flow: headwind + log wind shear + Dryden turbulence + a Python microburst.
  The controller is a classic cascaded PID:
     glide slope / flare  -> pitch command -> elevator
     airspeed             -> throttle
     centre-line + course -> roll command  -> aileron
  Replace `controller()` with your own (LQR, MPC, learned/pruned policy, ...).

Run:  python ex04_landing_in_unsteady_flow.py  [--calm] [--seed N]
Writes landing_log.csv (and landing.png if matplotlib is installed).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from x8_dictionary import (X8Sim, Logger, WindShear, Microburst, combine,  # noqa: E402
                           DEG2RAD, RAD2DEG)

GS = -4.0 * DEG2RAD      # glide slope
V_APP = 18.0             # approach airspeed [m/s]
H_FLARE = 4.0            # flare start height [m]
SINK_TD = 0.4            # desired sink rate at touchdown [m/s]
H_CONTACT = 0.08         # X8 belly contact height [m]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class PID:
    def __init__(self, kp, ki=0.0, kd=0.0, lim=None):
        self.kp, self.ki, self.kd, self.lim = kp, ki, kd, lim
        self.i = 0.0

    def __call__(self, err, dt, derr=0.0):
        self.i += err * dt
        if self.lim is not None:  # simple anti wind-up
            self.i = max(-self.lim, min(self.lim, self.i))
        return self.kp * err + self.ki * self.i + self.kd * derr


class LandingController:
    def __init__(self, trim):
        self.trim = trim
        self.alt = PID(0.04, 0.005, 0.0, lim=20.0)      # altitude error  -> pitch cmd [rad]
        self.speed = PID(0.08, 0.04, 0.0, lim=5.0)      # airspeed error  -> throttle
        self.pitch = PID(1.6, 0.4, 0.0, lim=0.5)        # pitch error     -> elevator
        self.y = 0.04                                    # cross-track [m] -> course cmd [rad]
        self.course = 1.2                                # course error    -> roll cmd [rad]
        self.roll = 1.0                                  # roll error      -> aileron

    def __call__(self, sim, dt):
        s, a = sim.get_state(), sim.airdata()
        pn, pe, h = s["pn"], s["pe"], s["h"]

        # ---- vertical reference: glide slope, then exponential flare
        if h > H_FLARE:
            h_ref = -pn * math.tan(-GS) if pn < 0 else 0.0
            hdot_ref = V_APP * math.sin(GS)
        else:
            tau = H_FLARE / (V_APP * math.sin(-GS) - SINK_TD)
            h_ref = h                                      # track a sink-rate profile
            hdot_ref = -(h / tau + SINK_TD)
        gamma_cmd = math.asin(max(-0.3, min(0.3, hdot_ref / max(a["Va"], 5.0))))
        theta_cmd = self.trim.alpha + gamma_cmd + self.alt(h_ref - h, dt) \
            + 0.05 * (hdot_ref - a["climb_rate"])
        theta_cmd = max(-15 * DEG2RAD, min(15 * DEG2RAD, theta_cmd))

        # ---- longitudinal inner loop (+elevator = nose DOWN, hence the minus sign)
        elevator = self.trim.elevator - self.pitch(theta_cmd - s["theta"], dt) + 0.15 * s["q"]

        # ---- airspeed (idle in the flare)
        throttle = 0.0 if h < H_FLARE else self.trim.throttle + self.speed(V_APP - a["Va"], dt)

        # ---- lateral: centre-line (pe = 0) and runway course (0 rad)
        chi_cmd = max(-0.5, min(0.5, -self.y * pe))
        phi_cmd = max(-20 * DEG2RAD, min(20 * DEG2RAD, self.course * wrap(chi_cmd - a["course"])))
        if h < 1.0:
            phi_cmd = 0.0                                   # wings level at touchdown
        aileron = self.roll * (phi_cmd - s["phi"]) - 0.08 * s["p"]

        return dict(elevator=elevator, aileron=aileron, throttle=min(1.0, max(0.0, throttle))), \
            dict(h_ref=h_ref, theta_cmd=theta_cmd, phi_cmd=phi_cmd)


def main():
    calm = "--calm" in sys.argv
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1

    sim = X8Sim(dt=1 / 120)
    x0 = -400.0
    trim = sim.trim(airspeed=V_APP, gamma_deg=GS * RAD2DEG, altitude=-x0 * math.tan(-GS), pn=x0)
    print("trim:", trim)

    # ---- unsteady flow
    if calm:
        field = None
    else:
        sim.set_wind_from(4.0, from_deg=20.0)                      # steady wind, 20 deg off the nose
        sim.set_turbulence("dryden", wind20=6.0, severity=3, seed=seed)
        field = combine(WindShear(w_ref=2.0, h_ref=6.0, from_deg=0.0),
                        Microburst(center_n=-150.0, center_e=10.0, r_core=60.0, w_max=1.5, u_max=3.0))

    ctrl = LandingController(trim)
    log = Logger()
    dt = sim.dt
    while sim.time < 60.0:
        if field is not None:
            pn, pe, h = sim.position_ned()
            sim.set_gust(*field(sim.time, pn, pe, h))
        u, info = ctrl(sim, dt)
        sim.set_controls(**u)
        sim.step()
        if int(round(sim.time / dt)) % 6 == 0:                     # log at 20 Hz
            log.record(sim, **info)
        if sim.has_touched_down(H_CONTACT):
            break

    out = Path(__file__).resolve().parent
    log.to_csv(out / "landing_log.csv")
    if sim.has_touched_down(H_CONTACT):
        rep = sim.touchdown_report()
        print("TOUCHDOWN:", {k: round(v, 3) for k, v in rep.items()})
    else:
        print("no touchdown within 60 s")

    try:
        import matplotlib.pyplot as plt
        t = log.array("t")
        fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
        ax[0].plot(t, log.array("h"), label="h"); ax[0].plot(t, log.array("h_ref"), "--", label="h_ref")
        ax[1].plot(t, log.array("Va"), label="Va"); ax[1].plot(t, log.array("sink_rate"), label="sink")
        ax[2].plot(t, log.array("pe"), label="cross-track pe")
        ax[2].plot(t, log.array("phi") * RAD2DEG, label="phi [deg]")
        for k in ("wind_n", "wind_e", "wind_d"):
            ax[3].plot(t, log.array(k), label=k)
        for a_ in ax:
            a_.legend(); a_.grid(True)
        ax[-1].set_xlabel("t [s]")
        fig.tight_layout(); fig.savefig(out / "landing.png", dpi=120)
        print("saved landing.png")
    except ImportError:
        print("(install matplotlib to get a plot)")


if __name__ == "__main__":
    main()
