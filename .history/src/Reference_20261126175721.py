import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field


@dataclass
class LandingConfig:
    gamma_glide: float = np.deg2rad(-3.0)
    V_approach: float = 18.0

    # flare
    h_flare: float = 10.0
    tau_flare: float = 3.0
    h_aim: float = 0.5

    # speed schedule
    V_touchdown: float = 14.0
    V_blend_range: float = 10.0

    # lateral
    psi_runway: float = 0.0
    y_ref: float = 0.0

class RefTrajectory:
    """
    Generate a reference trajectory horizon for the landing MPC.

    Usage
    -----
    ref = RefTrajectory(cfg)

    # inside the MPC loop
    x_ref = ref.generate_horizon(state_now, N, dt)
    # x_ref : (N+1, n_ref) array used by the cost function
    """

    # indices into the reference vector
    IX, IH, IV, IGAM, IPHI = range(5)
    N_REF = 5

    def __init__(self, cfg: LandingConfig | None = None):
        self.cfg = cfg or LandingConfig()

    # ------------------------------------------------------------------
    # core altitude profile
    # ------------------------------------------------------------------
    def _h_ref(self, x: float, h0: float, x0: float) -> float:
        """
        Altitude reference as a function of along-track position.

        Below h_flare the profile switches from a constant-γ glide to an
        exponential flare:
            glide:  h(x) = h0 + tan(γ) · (x - x0)
            flare:  ḣ_ref = -(h - h_aim) / τ_flare     (exponential decay)
        """
        cfg = self.cfg
        # glide-slope altitude at this x
        h_glide = h0 + np.tan(cfg.gamma_glide) * (x - x0)

        if h_glide > cfg.h_flare:
            return h_glide
        else:
            # once below h_flare, use exponential flare
            # h(t) = h_aim + (h_flare - h_aim) * exp(-t/τ)
            # we convert to spatial via dx = V·cos(γ)·dt
            return max(cfg.h_aim, h_glide)  # placeholder — see _flare_profile

    def _h_dot_ref(self, h: float) -> float:
        """
        Commanded sink rate (m/s, negative = descending).

        glide phase:  ḣ = V · sin(γ_glide)
        flare phase:  ḣ = -(h - h_aim) / τ_flare
        """
        cfg = self.cfg
        if h > cfg.h_flare:
            return cfg.V_approach * np.sin(cfg.gamma_glide)   # constant sink
        else:
            return -(h - cfg.h_aim) / cfg.tau_flare           # exponential decay

    def _gamma_ref(self, h: float, V: float) -> float:
        """Flight-path angle from sink rate:  γ = arcsin(ḣ / V)."""
        h_dot = self._h_dot_ref(h)
        sin_gam = np.clip(h_dot / max(V, 1.0), -1.0, 1.0)
        return np.arcsin(sin_gam)

    def _V_ref(self, h: float) -> float:
        """
        Airspeed reference — linear blend from V_approach to V_touchdown
        over the last V_blend_range metres of altitude.
        """
        cfg = self.cfg
        if h >= cfg.V_blend_range:
            return cfg.V_approach
        elif h <= 0.0:
            return cfg.V_touchdown
        else:
            alpha = h / cfg.V_blend_range  # 1 at top, 0 at ground
            return cfg.V_touchdown + alpha * (cfg.V_approach - cfg.V_touchdown)

    # ------------------------------------------------------------------
    # horizon generation
    # ------------------------------------------------------------------
    def generate_horizon(
        self,
        state: np.ndarray,
        N: int,
        dt: float,
    ) -> np.ndarray:
        """
        Produce reference states for the MPC horizon.

        Parameters
        ----------
        state : (n_state,) current vehicle state.
                Expected order: [x, y, h, V, γ, φ, ...].
                Only x, h, V are used to seed the reference.
        N     : prediction horizon length (number of intervals).
        dt    : time step (s).

        Returns
        -------
        ref : (N+1, N_REF) array.
              Columns: [x_ref, h_ref, V_ref, γ_ref, φ_ref].
        """
        cfg = self.cfg
        ref = np.zeros((N + 1, self.N_REF))

        # seed from current state
        x_now = state[0]
        h_now = state[2]
        V_now = state[3]

        x_k = x_now
        h_k = h_now

        for k in range(N + 1):
            V_k = self._V_ref(h_k)
            gam_k = self._gamma_ref(h_k, V_k)

            ref[k, self.IX]   = x_k
            ref[k, self.IH]   = max(h_k, cfg.h_aim)
            ref[k, self.IV]   = V_k
            ref[k, self.IGAM] = gam_k
            ref[k, self.IPHI] = 0.0

            if k < N:
                h_dot = self._h_dot_ref(h_k)
                x_dot = V_k * np.cos(gam_k)
                x_k += x_dot * dt
                h_k += h_dot * dt
                h_k = max(h_k, cfg.h_aim)

        return ref
