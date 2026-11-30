import numpy as np
from dataclasses import dataclass


@dataclass
class LandingConfig:
    gamma_glide: float = np.deg2rad(-3.0)
    V_approach: float = 18.0

    # flare
    h_flare: float = 3.0       # flare start height [m]
    h_aim: float = -1.0        # asymptote of the flare; must be BELOW h_contact
    h_contact: float = 0.1     # height at which the belly touches [m]
    x_touchdown: float = 0.0   # where h_ref reaches h_contact [m]

    # speed schedule
    V_touchdown: float = 14.0
    V_blend_range: float = 10.0

    def __post_init__(self):
        if not self.h_aim < self.h_contact < self.h_flare:
            raise ValueError("need h_aim < h_contact < h_flare, otherwise the reference "
                             "never reaches the ground")
        if self.gamma_glide >= 0.0:
            raise ValueError("gamma_glide must be negative")


class RefTrajectory:
    """Glide slope + exponential flare, both fixed to the GROUND (functions of x).

        glide:  h = h_flare - s * (x - x_flare)
        flare:  h = h_aim + (h_flare - h_aim) * exp(-(x - x_flare) / L)

    with s = tan(-gamma_glide) and L = (h_flare - h_aim) / s, which makes both height
    and slope continuous at x_flare.
    """

    # indices into the reference vector
    IX, IH, IV, IGAM, IPHI = range(5)
    N_REF = 5

    def __init__(self, cfg: LandingConfig):
        self.cfg = cfg
        self._s = np.tan(-cfg.gamma_glide)
        self._dh = cfg.h_flare - cfg.h_aim
        self._L = self._dh / self._s
        self.x_flare = cfg.x_touchdown - self._L * np.log(
            self._dh / (cfg.h_contact - cfg.h_aim))

    def start_x(self, h0: float) -> float:
        """x at which an aircraft at height h0 is exactly on the reference path."""
        cfg = self.cfg
        if h0 <= cfg.h_flare:
            raise ValueError("start height must be above h_flare")
        return self.x_flare - (h0 - cfg.h_flare) / self._s

    def _h_gamma_ref(self, x: float) -> tuple:
        d = x - self.x_flare
        if d <= 0.0:
            return self.cfg.h_flare - self._s * d, self.cfg.gamma_glide
        e = np.exp(-d / self._L)
        return self.cfg.h_aim + self._dh * e, -np.arctan(self._s * e)

    def _V_ref(self, h: float) -> float:
        cfg = self.cfg
        a = np.clip(h / cfg.V_blend_range, 0.0, 1.0)
        return cfg.V_touchdown + a * (cfg.V_approach - cfg.V_touchdown)

    def generate_horizon(self, state: np.ndarray, N: int, dt: float) -> np.ndarray:
        """
        state : [x, y, h, V, gamma, chi].  Only x is used: height errors are not
                absorbed into the reference, so the MPC steers back to the path.
        ref : (N+1, N_REF)
              [x_ref, h_ref, V_ref, gamma_ref, phi_ref].
        """
        ref = np.zeros((N + 1, self.N_REF))
        x = state[0]
        for k in range(N + 1):
            h, gam = self._h_gamma_ref(x)
            V = self._V_ref(h)
            ref[k] = [x, h, V, gam, 0.0]
            x += V * np.cos(gam) * dt
        return ref
