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

class ref_traj:
    def __init__(self, s, tau_f, h_aim, gamma_glide = np.deg2rad(3)):
        self.gamma_glide = gamma_glide
        self.s = s
        self.tau_f = tau_f
        self.h_aim = h_aim
        
    @property
    def glide(self):
        return self.s * self.gamma_glide
    
    @property
    def href_dot(self, href):
        return -(href - self.h_aim) / self.tau_f
    
    @property
    def get_sink_rate(self):
        pass
    
    def ref_spatial(self, h, vref, thetaRef):
        pass
