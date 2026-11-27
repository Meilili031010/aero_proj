import numpy as np
import casadi as ca
from Reference import RefTrajectory, LandingConfig

class VehicleParams:
    m: float   = 3.3        # mass (kg)
    S: float   = 0.76       # wing area (m²)
    b: float   = 2.12       # wingspan (m)
    rho: float = 1.225      # air density (kg/m³)
    g: float   = 9.81

    # simple parabolic polar:  CL = CL0 + CLα · α,  CD = CD0 + k · CL²
    CL0: float  = 0.28
    CLa: float  = 4.70      # per rad
    CD0: float  = 0.035
    k_drag: float = 0.045   # induced drag factor

    T_max: float = 15.0     # max thrust (N)
    T_min: float = 0.0