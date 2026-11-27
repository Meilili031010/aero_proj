from __future__ import annotations
import numpy as np
import casadi as ca
from Reference import RefTrajectory, LandingConfig
from dataclasses import dataclass, field
G0 = 9.80665


# ======================================================================
# Plant parameters — read from JSBSim, NOT hardcoded
# ======================================================================
@dataclass
class PlantParams:
    """Reduced-order plant parameters for the MPC internal model.

    Use ``PlantParams.from_sim(sim)`` to populate from a trimmed
    JSBSim ``State`` object.  The class method reads structural data
    from ``sim.mass_properties()`` and atmospheric data from
    ``sim.airdata()``, then identifies a linear-lift / parabolic-drag
    model by sweeping α in JSBSim.
    """
    # structural
    m:   float = 3.3       # mass  [kg]
    S:   float = 0.76      # wing area  [m²]
    b:   float = 2.12      # wingspan  [m]

    # atmosphere (at current altitude)
    rho: float = 1.225     # air density  [kg/m³]

    # aero polar:  CL = CL0 + CLa * α,  CD = CD0 + k_drag * CL²
    CL0:     float = 0.28
    CLa:     float = 4.70   # per rad
    CD0:     float = 0.035
    k_drag:  float = 0.045

    # thrust limits
    T_max: float = 15.0    # max thrust  [N]
    T_min: float = 0.0

    g: float = G0

    # ------------------------------------------------------------------
    @classmethod
    def from_sim(cls, sim) -> "PlantParams":
        """Build PlantParams by reading everything from JSBSim.

        Parameters
        ----------
        sim : State
            A *trimmed* JSBSim State object (call ``sim.trim()`` first).
            The trim condition sets the operating point around which the
            aero coefficients are identified.
        """
        mp  = sim.mass_properties()       # {mass, S, b, c, ...}
        ad  = sim.airdata()               # {rho, Va, alpha, qbar, ...}
        rho = ad["rho"]
        Va  = ad["Va"]
        qbar = ad["qbar"]                 # 0.5 * rho * Va²

        # ---- identify aero coefficients by sweeping α ----------------
        CL0, CLa, CD0, k_drag = cls._identify_aero(sim, rho, Va)

        # ---- max thrust at current airspeed --------------------------
        T_max = cls._identify_T_max(sim)

        return cls(
            m     = mp["mass"],
            S     = mp["S"],
            b     = mp["b"],
            rho   = rho,
            CL0   = CL0,
            CLa   = CLa,
            CD0   = CD0,
            k_drag = k_drag,
            T_max = T_max,
            T_min = 0.0,
            g     = G0,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _identify_aero(sim, rho: float, Va: float,
                       alpha_range_deg: tuple = (-2, 12),
                       n_points: int = 15) -> tuple:
        """Sweep α in JSBSim to fit  CL(α) and CD(CL).

        Strategy
        --------
        1.  Save the current α (trim).
        2.  For each α in the sweep, run one JSBSim step to populate
            the aero tables, then read Lift and Drag from
            ``sim.forces_moments()``.
        3.  Compute CL, CD from L = qbar * S * CL.
        4.  Linear fit CL(α) → CL0, CLα.
        5.  Quadratic fit CD(CL) → CD0, k.
        6.  Restore original α.

        Returns (CL0, CLa, CD0, k_drag).
        """
        mp = sim.mass_properties()
        S  = mp["S"]

        # save trim state
        saved_alpha = sim.airdata()["alpha"]
        saved_ctrl  = sim.get_controls()

        alpha_arr = np.deg2rad(np.linspace(alpha_range_deg[0],
                                           alpha_range_deg[1],
                                           n_points))
        CL_arr = np.zeros(n_points)
        CD_arr = np.zeros(n_points)

        qbar_dyn = 0.5 * rho * Va ** 2

        for i, alpha_i in enumerate(alpha_arr):
            # set α via elevator perturbation is tricky; instead we
            # directly use sim.dynamics() to evaluate forces at the
            # current body-axis state with a perturbed α.
            #
            # Simpler approach: use JSBSim property interface.
            # Set aero/alpha-rad, hold velocity, run one propagation
            # cycle, then read forces.
            fdm = sim.fdm  # jsbsim.FGFDMExec
            fdm["aero/alpha-rad"] = alpha_i
            # run one aero pass (dt = 0 freeze position)
            fdm.run()

            fm = sim.forces_moments()
            L  = fm["Lift"]     # [N], magnitude
            D  = fm["Drag"]     # [N], magnitude

            CL_arr[i] = L / (qbar_dyn * S) if qbar_dyn * S > 0 else 0.0
            CD_arr[i] = D / (qbar_dyn * S) if qbar_dyn * S > 0 else 0.0

        # restore trim
        fdm["aero/alpha-rad"] = saved_alpha
        sim.set_controls(
            elevator=saved_ctrl["elevator_cmd"],
            aileron=saved_ctrl["aileron_cmd"],
            throttle=saved_ctrl["throttle_cmd"],
        )
        fdm.run()

        # ---- fit CL = CL0 + CLa * α  (linear least squares) --------
        A_cl = np.vstack([np.ones(n_points), alpha_arr]).T
        (CL0, CLa), *_ = np.linalg.lstsq(A_cl, CL_arr, rcond=None)

        # ---- fit CD = CD0 + k * CL²  (linear in CL²) ---------------
        A_cd = np.vstack([np.ones(n_points), CL_arr ** 2]).T
        (CD0, k_drag), *_ = np.linalg.lstsq(A_cd, CD_arr, rcond=None)

        # sanity clamp
        CLa    = max(CLa, 1.0)
        CD0    = max(CD0, 0.005)
        k_drag = max(k_drag, 0.01)

        return float(CL0), float(CLa), float(CD0), float(k_drag)

    # ------------------------------------------------------------------
    @staticmethod
    def _identify_T_max(sim) -> float:
        """Read max thrust by evaluating JSBSim at throttle = 1.0."""
        saved_ctrl = sim.get_controls()

        # set throttle to max, run one cycle
        sim.set_controls(
            elevator=saved_ctrl["elevator_cmd"],
            aileron=saved_ctrl["aileron_cmd"],
            throttle=1.0,
        )
        sim.fdm.run()

        fm = sim.forces_moments()
        T_max = fm["Thrust"]             # [N]

        # restore
        sim.set_controls(
            elevator=saved_ctrl["elevator_cmd"],
            aileron=saved_ctrl["aileron_cmd"],
            throttle=saved_ctrl["throttle_cmd"],
        )
        sim.fdm.run()

        return float(max(T_max, 1.0))    # at least 1 N


# ======================================================================
# MPC configuration
# ======================================================================
@dataclass
class MPCConfig:
    N:  int   = 30         # prediction horizon steps
    dt: float = 0.1        # time step  [s]

    # cost weights  (diagonal Q and R)
    #            x     y     h     V     γ     χ
    Q: np.ndarray = field(
        default_factory=lambda: np.diag([0.0, 2.0, 10.0, 5.0, 8.0, 2.0])
    )
    Q_terminal: np.ndarray = field(
        default_factory=lambda: np.diag([0.0, 5.0, 50.0, 10.0, 20.0, 5.0])
    )
    #            T     φ     α
    R: np.ndarray = field(
        default_factory=lambda: np.diag([0.01, 1.0, 1.0])
    )
    R_rate: np.ndarray = field(
        default_factory=lambda: np.diag([0.1, 5.0, 5.0])
    )

    # input bounds  — T bounds are set from PlantParams at setup time
    T_min: float     = 0.0
    T_max: float     = 15.0
    phi_max: float   = np.deg2rad(30.0)
    alpha_min: float = np.deg2rad(-2.0)
    alpha_max: float = np.deg2rad(12.0)

    # state bounds
    V_min: float     = 12.0
    V_max: float     = 30.0
    gamma_min: float = np.deg2rad(-15.0)
    gamma_max: float = np.deg2rad(10.0)
    h_min: float     = 0.0


NX = 6   # number of states
NU = 3   # number of controls


# ======================================================================
# Dynamics (CasADi symbolic)
# ======================================================================
def _build_dynamics(vp: PlantParams):
    """Return a CasADi Function  f(z, u) -> zdot."""
    z = ca.SX.sym("z", NX)
    u = ca.SX.sym("u", NU)

    x, y, h, V, gam, chi = z[0], z[1], z[2], z[3], z[4], z[5]
    T_cmd, phi_cmd, alpha_cmd = u[0], u[1], u[2]

    # aerodynamic forces
    qbar = 0.5 * vp.rho * V**2 * vp.S
    CL = vp.CL0 + vp.CLa * alpha_cmd
    CD = vp.CD0 + vp.k_drag * CL**2
    L = qbar * CL
    D = qbar * CD

    # equations of motion
    x_dot   = V * ca.cos(gam) * ca.cos(chi)
    y_dot   = V * ca.cos(gam) * ca.sin(chi)
    h_dot   = V * ca.sin(gam)
    V_dot   = (T_cmd - D) / vp.m - vp.g * ca.sin(gam)
    gam_dot = (L * ca.cos(phi_cmd) - vp.m * vp.g * ca.cos(gam)) / (vp.m * V)
    chi_dot = L * ca.sin(phi_cmd) / (vp.m * V * ca.cos(gam))

    zdot = ca.vertcat(x_dot, y_dot, h_dot, V_dot, gam_dot, chi_dot)
    return ca.Function("f_dyn", [z, u], [zdot], ["z", "u"], ["zdot"])


def _rk4_step(f_dyn, z, u, dt):
    """Single RK4 integration step."""
    k1 = f_dyn(z, u)
    k2 = f_dyn(z + dt / 2 * k1, u)
    k3 = f_dyn(z + dt / 2 * k2, u)
    k4 = f_dyn(z + dt * k3, u)
    return z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ======================================================================
# MPC Solver
# ======================================================================
class LandingMPC:
    """
    Nonlinear MPC for fixed-wing landing.

    Interface
    ---------
    # Build params from JSBSim (after trim):
    plant = PlantParams.from_sim(sim)
    cfg   = MPCConfig(T_max=plant.T_max)

    solver = LandingMPC(mpc_cfg=cfg, plant=plant)
    solver.setup()                       # build the NLP once

    # in the control loop:
    u_opt, z_pred = solver.solve(z0, ref_horizon)
    """

    def __init__(
        self,
        mpc_cfg: MPCConfig | None = None,
        plant: PlantParams | None = None,
        ref_gen: RefTrajectory | None = None,
    ):
        self.mpc   = mpc_cfg or MPCConfig()
        self.plant = plant or PlantParams()
        self.ref   = ref_gen or RefTrajectory()
        self._solver = None
        self._lbx = None
        self._ubx = None
        self._lbg = None
        self._ubg = None

        # synchronise thrust bounds  (plant → mpc config)
        self.mpc.T_max = self.plant.T_max
        self.mpc.T_min = self.plant.T_min

        # warm-start storage
        self._z_warm = None
        self._u_warm = None

    # ------------------------------------------------------------------
    def setup(self):
        """Build the CasADi NLP (called once)."""
        N  = self.mpc.N
        dt = self.mpc.dt
        mc = self.mpc

        f_dyn = _build_dynamics(self.plant)

        # decision variables
        Z = ca.SX.sym("Z", NX, N + 1)      # states at each node
        U = ca.SX.sym("U", NU, N)           # controls at each interval
        P = ca.SX.sym("P", NX + RefTrajectory.N_REF * (N + 1))
        # P layout: [ z0 (NX) | ref_0 (N_REF) | ref_1 | ... | ref_N ]

        z0_param = P[:NX]

        obj = 0.0
        g = []  # equality constraints (dynamics gaps)

        # reference matrix from P
        def ref_k(k):
            start = NX + k * RefTrajectory.N_REF
            return P[start : start + RefTrajectory.N_REF]

        Q  = ca.DM(mc.Q)
        Qf = ca.DM(mc.Q_terminal)
        R  = ca.DM(mc.R)
        Rr = ca.DM(mc.R_rate)

        for k in range(N):
            rk = ref_k(k)
            # state error: build a reference state vector
            z_ref_k = ca.vertcat(
                rk[RefTrajectory.IX],       # x
                0.0,                        # y (centerline)
                rk[RefTrajectory.IH],       # h
                rk[RefTrajectory.IV],       # V
                rk[RefTrajectory.IGAM],     # γ
                0.0,                        # χ (runway heading)
            )
            ez = Z[:, k] - z_ref_k
            obj += ca.mtimes([ez.T, Q, ez])

            # control cost
            obj += ca.mtimes([U[:, k].T, R, U[:, k]])

            # control rate cost
            if k > 0:
                du = U[:, k] - U[:, k - 1]
                obj += ca.mtimes([du.T, Rr, du])

            # dynamics constraint (multiple shooting)
            z_next = _rk4_step(f_dyn, Z[:, k], U[:, k], dt)
            g.append(Z[:, k + 1] - z_next)

        # terminal cost
        rN = ref_k(N)
        z_ref_N = ca.vertcat(
            rN[RefTrajectory.IX], 0.0,
            rN[RefTrajectory.IH], rN[RefTrajectory.IV],
            rN[RefTrajectory.IGAM], 0.0,
        )
        eN = Z[:, N] - z_ref_N
        obj += ca.mtimes([eN.T, Qf, eN])

        # initial-state constraint
        g.append(Z[:, 0] - z0_param)

        # flatten decision variables
        w = ca.vertcat(ca.reshape(Z, -1, 1), ca.reshape(U, -1, 1))
        g = ca.vertcat(*g)

        # bounds ----------------------------------------------------------
        n_w = w.shape[0]
        lbw = -1e10 * np.ones(n_w)
        ubw =  1e10 * np.ones(n_w)

        # state bounds  (Z is stored column-major: Z[:,0] then Z[:,1] ...)
        for k in range(N + 1):
            idx = k * NX
            lbw[idx + 2] = mc.h_min       # h >= 0
            lbw[idx + 3] = mc.V_min       # V bounds
            ubw[idx + 3] = mc.V_max
            lbw[idx + 4] = mc.gamma_min   # γ bounds
            ubw[idx + 4] = mc.gamma_max

        # control bounds
        ctrl_offset = NX * (N + 1)
        for k in range(N):
            idx = ctrl_offset + k * NU
            lbw[idx + 0] = mc.T_min;    ubw[idx + 0] = mc.T_max
            lbw[idx + 1] = -mc.phi_max; ubw[idx + 1] = mc.phi_max
            lbw[idx + 2] = mc.alpha_min; ubw[idx + 2] = mc.alpha_max

        # equality constraints are all zero (dynamics gaps + init state)
        n_g = g.shape[0]
        lbg = np.zeros(n_g)
        ubg = np.zeros(n_g)

        # NLP dict
        nlp = {"f": obj, "x": w, "p": P, "g": g}
        opts = {
            "ipopt.print_level": 0,
            "ipopt.max_iter": 200,
            "ipopt.tol": 1e-4,
            "ipopt.warm_start_init_point": "yes",
            "print_time": False,
        }
        self._solver = ca.nlpsol("landing_mpc", "ipopt", nlp, opts)
        self._lbx = lbw
        self._ubx = ubw
        self._lbg = lbg
        self._ubg = ubg
        self._n_P = P.shape[0]

    # ------------------------------------------------------------------
    def solve(
        self,
        z0: np.ndarray,
        ref_horizon: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Solve one MPC step.

        Parameters
        ----------
        z0          : (NX,) current state  [x, y, h, V, γ, χ].
        ref_horizon : (N+1, N_REF) reference from RefTrajectory.
                      If None, generated internally from z0.

        Returns
        -------
        u_opt  : (NU,) optimal control for the current step.
        z_pred : (N+1, NX) predicted state trajectory.
        """
        N = self.mpc.N

        if ref_horizon is None:
            ref_horizon = self.ref.generate_horizon(z0, N, self.mpc.dt)

        # pack parameters
        p_val = np.concatenate([z0, ref_horizon.ravel()])

        # initial guess (warm start or straight-line)
        if self._z_warm is not None:
            w0 = np.concatenate([self._z_warm.ravel(), self._u_warm.ravel()])
        else:
            z_init = np.tile(z0, (N + 1, 1))
            u_init = np.zeros((N, NU))
            u_init[:, 0] = 0.5 * self.plant.T_max
            w0 = np.concatenate([z_init.ravel(), u_init.ravel()])

        sol = self._solver(
            x0=w0, p=p_val,
            lbx=self._lbx, ubx=self._ubx,
            lbg=self._lbg, ubg=self._ubg,
        )

        w_opt = np.array(sol["x"]).ravel()
        z_opt = w_opt[: NX * (N + 1)].reshape(N + 1, NX)
        u_opt = w_opt[NX * (N + 1) :].reshape(N, NU)

        # shift warm start for next call
        self._z_warm = np.vstack([z_opt[1:], z_opt[-1:]])
        self._u_warm = np.vstack([u_opt[1:], u_opt[-1:]])

        return u_opt[0], z_opt

    # ------------------------------------------------------------------
    def reset_warm_start(self):
        self._z_warm = None
        self._u_warm = None