import numpy as np
import casadi as ca
from Reference import RefTrajectory, LandingConfig
from dataclasses import dataclass, field

class PlantParams:
    m: float   = 3.3        # mass (kg)
    S: float   = 0.76       # wing area (m²)
    b: float   = 2.12       # wingspan (m)
    rho: float = 1.225      # air density (kg/m³)
    g: float   = 9.81

    # Simplified dynamics
    CL0: float  = 0.28
    CLa: float  = 4.70      # per rad
    CD0: float  = 0.035
    k_drag: float = 0.045   # induced drag factor

    T_max: float = 15.0     # max thrust (N)
    T_min: float = 0.0

@dataclass
class MPC_Cfg:
    N: int     = 30          # prediction horizon
    dt: float  = 0.1         # time step (s)

    # cost weights  (diagonal of Q and R)
    #            x     y     h     V     γ     χ
    Q: np.ndarray = field(default_factory=lambda: np.diag([0.0, 2.0, 10.0, 5.0, 8.0, 2.0]))
    Q_terminal: field(default_factory=lambda: np.diag([0.0, 5.0, 50.0, 10.0, 20.0, 5.0]))

    R: np.ndarray = field(default_factory=lambda: np.diag([0.01, 1.0, 1.0]))
    R_rate: np.ndarray = field(default_factory=lambda: np.diag([0.1, 5.0, 5.0]))

    # input bounds
    T_min: float     = 0.0
    T_max: float     = 15.0
    phi_max: float   = np.deg2rad(30.0)
    alpha_min: float = np.deg2rad(-2.0)
    alpha_max: float = np.deg2rad(12.0)

    # state bounds
    V_min: float = 12.0
    V_max: float = 30.0
    gamma_min: float = np.deg2rad(-15.0)
    gamma_max: float = np.deg2rad(10.0)
    h_min: float = 0.0