import numpy as np
from dataclasses import dataclass

IPN, IPE, IH, IV, IGAM, ICHI = range(6)
NX_MPC = 6

def Ref2MPC(sim)->np.ndarray:
    pn, pe, h = sim.position_ned()
    ad = sim.airdata()
    return np.array([
        pn,
        pe,
        h,
        ad["Va"],
        ad["gamma"],
        ad["course"],
    ])
    
@dataclass
class InnerLoopGains:
    """Gains for the simple inner-loop controllers that track
    the MPC's commanded (T, φ, α) with JSBSim surface deflections."""

    # --- throttle ---
    T_max: float = 15.0        # max thrust [N] — override from PlantParams

    # --- pitch / alpha tracking ---
    # elevator = de_trim + Kp_alpha * (α_cmd - α) + Kd_alpha * (-q)
    Kp_alpha: float = -3.0     # proportional gain  (negative: nose-up = negative elevator on X8)
    Kd_alpha: float = -0.5     # derivative gain (damping via pitch rate q)
    de_trim: float = 0.0       # trim elevator command (set after trim())

    # --- roll / phi tracking ---
    # aileron = Kp_phi * (φ_cmd - φ) + Kd_phi * (-p)
    Kp_phi: float = -2.0
    Kd_phi: float = -0.3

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

    def __init__(self, gains: InnerLoopGains | None = None):
        self.g = gains or InnerLoopGains()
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
        Parameters
        ----------
        sim   : State object (to read current α, φ, p, q).
        u_mpc : (3,) array  [T_cmd (N), φ_cmd (rad), α_cmd (rad)].

        Returns
        -------
        dict with keys {elevator, aileron, throttle}, ready for
        sim.set_controls(**result).
        """
        g = self.g
        T_cmd, phi_cmd, alpha_cmd = u_mpc

        # --- throttle (linear map) ---
        throttle = np.clip(T_cmd / g.T_max, 0.0, 1.0)

        # --- read current state ---
        ad = sim.airdata()
        st = sim.get_state()
        alpha_now = ad["alpha"]
        phi_now = st["phi"]
        p_now = st["p"]
        q_now = st["q"]

        # --- elevator: PD on alpha ---
        e_alpha = alpha_cmd - alpha_now
        elevator = g.de_trim + g.Kp_alpha * e_alpha + g.Kd_alpha * q_now
        elevator = np.clip(elevator, g.de_min, g.de_max)

        # --- aileron: PD on phi ---
        e_phi = phi_cmd - phi_now
        aileron = g.Kp_phi * e_phi + g.Kd_phi * p_now
        aileron = np.clip(aileron, g.da_min, g.da_max)

        return {"elevator": float(elevator),
                "aileron": float(aileron),
                "throttle": float(throttle)}
    
    