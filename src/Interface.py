import numpy as np
from dataclasses import dataclass
from header import THRUST_SE, THRUST_KM

IPN, IPE, IH, IV, IGAM, ICHI = range(6)
NX_MPC = 6


def wrap_pi(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def thrust_to_throttle(T: float, Va: float, rho: float) -> float:
    """Invert the X8 thrust model (quadratic in throttle, airspeed dependent)."""
    d = THRUST_KM - Va
    if T <= 0.0 or d <= 1e-3:
        return 0.0
    c = T / (rho * THRUST_SE * d)            # d*dt^2 + Va*dt - c = 0
    dt = (-Va + np.sqrt(Va ** 2 + 4.0 * d * c)) / (2.0 * d)
    return float(np.clip(dt, 0.0, 1.0))


def Ref2MPC(sim)->np.ndarray:
    pn, pe, h = sim.position_ned()
    ad = sim.airdata()
    return np.array([
        pn,
        pe,
        h,
        ad["Va"],
        ad["gamma"],
        wrap_pi(ad["course"]),       # JSBSim reports [0, 2*pi)
    ])
    
@dataclass
class InnerLoopGains:
    """Gains for the simple inner-loop controllers that track
    the MPC's commanded (T, phi, alpha) with JSBSim surface deflections."""

    Kp_alpha: float = 1.5
    Kd_alpha: float = 0.15
    de_trim: float = 0.0
    de_dalpha: float = 0.0     # trim elevator slope d(cmd)/d(alpha) [1/rad]
    Kp_phi: float = 1.5
    Kd_phi: float = 0.15

    # saturation
    de_min: float = -1.0
    de_max: float =  1.0
    da_min: float = -1.0
    da_max: float =  1.0


class ControlMapper:
    """
    Convert MPC outputs to JSBSim commands.

    Usage
    -----
    mapper = ControlMapper(gains)
    mapper.set_trim(sim)                 # call once after sim.trim()

    # in the inner loop (every JSBSim step):
    cmds = mapper.map_controls(sim, u_mpc)
    sim.set_controls(**cmds)
    """

    def __init__(self, gains: InnerLoopGains):
        self.g = gains
        self._alpha_trim = 0.0
        self._de_trim = 0.0
        self._dt_trim = 0.0

    def set_trim(self, sim):
        """Read the current trim point from a trimmed State object.
        Call this right after sim.trim()."""
        ad = sim.airdata()
        ctrl = sim.get_controls()
        self._alpha_trim = ad["alpha"]
        self._de_trim = ctrl["elevator_cmd"]
        self._dt_trim = ctrl["throttle_cmd"]
        self.g.de_trim = self._de_trim

    def map_controls(self, sim, u_mpc: np.ndarray) -> dict:
        """
        u_mpc : (3,) [T,phi,alpha]
        return: dict with keys {elevator, aileron, throttle}, for
        sim.set_controls(**result).
        """
        g = self.g
        T_cmd, phi_cmd, alpha_cmd = u_mpc

        # read current state ---
        ad = sim.airdata()
        throttle = thrust_to_throttle(T_cmd, ad["Va"], ad["rho"])
        st = sim.get_state()
        alpha_now = ad["alpha"]
        phi_now = st["phi"]
        p_now = st["p"]
        q_now = st["q"]

        # elevator: trim feedforward + PD on alpha.
        # Positive elevator = nose DOWN, so the alpha error enters with a minus sign.
        e_alpha = alpha_cmd - alpha_now
        elevator = (g.de_trim + g.de_dalpha * (alpha_cmd - self._alpha_trim)
                    - g.Kp_alpha * e_alpha + g.Kd_alpha * q_now)
        elevator = np.clip(elevator, g.de_min, g.de_max)

        # aileron: PD on phi (positive aileron = positive roll moment)
        e_phi = phi_cmd - phi_now
        aileron = g.Kp_phi * e_phi - g.Kd_phi * p_now
        aileron = np.clip(aileron, g.da_min, g.da_max)

        return {"elevator": float(elevator),
                "aileron": float(aileron),
                "throttle": float(throttle)}
    
    