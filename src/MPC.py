from __future__ import annotations
import numpy as np
import casadi as ca
from Reference import RefTrajectory, LandingConfig
from dataclasses import dataclass, field
G0 = 9.80665



@dataclass
class PlantParams:

    # structural
    m: float = 3.3       # mass  [kg]
    S: float = 0.76      # wing area  [m^2]
    b: float = 2.12      # wingspan  [m]

    rho: float = 1.225     # air density  [kg/m^3]

    # aero polar:  CL = CL0 + CLa * alpha,  CD = CD0 + k_drag * CL^2
    CL0: float = 0.28
    CLa: float = 4.70   # per rad
    CD0: float = 0.035
    k_drag: float = 0.045
    de_dalpha: float = 0.0     # trim elevator slope  [cmd/rad]

    # thrust limits
    T_max: float = 15.0    # max thrust  [N]
    T_min: float = 0.0

    g: float = G0

    @classmethod
    def from_sim(cls, sim) -> "PlantParams":
        """Identify the model at the current (trimmed) condition. The sim is restored
        afterwards, including its clock."""
        mp = sim.mass_properties()
        ad = sim.airdata()
        snap = sim.save_state()
        sim.set_steady_wind()                    # identify in still air (snapshot restores it)
        sim.set_gust()
        try:
            CL0, CLa, CD0, k_drag, de_dalpha = cls._identify_aero(sim, ad["rho"], ad["Va"])
            T_max = cls._identify_T_max(sim)
        finally:
            sim.restore_state(snap)

        return cls(m=mp["mass"], S=mp["S"], b=mp["b"], rho=ad["rho"],
                   CL0=CL0, CLa=CLa, CD0=CD0, k_drag=k_drag, de_dalpha=de_dalpha,
                   T_max=T_max, T_min=0.0, g=G0)

    # ------------------------------------------------------------------
    @staticmethod
    def _identify_aero(sim, rho: float, Va: float,
                       alpha_range_deg: tuple = (-2, 12),
                       n_points: int = 15) -> tuple:
        """Fit the pitch-TRIMMED polar around the current flight condition.

        Each alpha is imposed through initial conditions: aero/alpha-rad is an output
        that fdm.run() overwrites. At each alpha the elevator is set to give qdot = 0.
        sim.dynamics() does not advance time.
        Returns CL0, CLa, CD0, k_drag, de_dalpha.
        """
        qS = 0.5 * rho * Va ** 2 * sim.mass_properties()["S"]
        x0 = sim.state_vector()
        gamma = sim.airdata()["gamma"]
        alphas = np.deg2rad(np.linspace(*alpha_range_deg, n_points))
        CL, CD, de = np.zeros((3, n_points))

        for i, a in enumerate(alphas):
            x = x0.copy()
            x[3:12] = [Va * np.cos(a), 0.0, Va * np.sin(a),
                       0.0, a + gamma, x0[8], 0.0, 0.0, 0.0]
            qdot = lambda e: sim.dynamics(x, [e, 0.0, 0.0])[10]
            q0, q1 = qdot(0.0), qdot(0.1)            # pitch moment is linear in elevator
            de[i] = -0.1 * q0 / (q1 - q0)
            qdot(de[i])
            fm = sim.forces_moments()
            CL[i], CD[i] = fm["Lift"] / qS, fm["Drag"] / qS

        CLa, CL0 = np.polyfit(alphas, CL, 1)
        k_drag, CD0 = np.polyfit(CL ** 2, CD, 1)
        de_dalpha = np.polyfit(alphas, de, 1)[0]

        if CLa < 1.0 or CD0 <= 0.0 or k_drag <= 0.0:
            raise RuntimeError(f"implausible aero identification: CLa={CLa:.3f}, "
                               f"CD0={CD0:.4f}, k={k_drag:.4f}")
        return float(CL0), float(CLa), float(CD0), float(k_drag), float(de_dalpha)

    @staticmethod
    def _identify_T_max(sim) -> float:
        """Thrust at throttle = 1 and the current airspeed (no time advance)."""
        sim.dynamics(sim.state_vector(), [0.0, 0.0, 1.0])
        return float(max(sim.forces_moments()["Thrust"], 1.0))


# ======================================================================
# MPC configuration
# ======================================================================
@dataclass
class MPCConfig:
    N:  int   = 30         # prediction horizon steps
    dt: float = 0.1        # time step  [s]

    # cost weights  (diagonal Q and R)
    # (x,y,g,V,gamma,chi)
    Q: np.ndarray = field(
        default_factory=lambda: np.diag([0.0, 2.0, 10.0, 5.0, 20.0, 20.0])
    )
    Q_terminal: np.ndarray = field(
        default_factory=lambda: np.diag([0.0, 5.0, 50.0, 10.0, 20.0, 5.0])
    )
    # (T,phi,alpha)
    R: np.ndarray = field(
        default_factory=lambda: np.diag([0.01, 1.0, 1.0])
    )
    R_rate: np.ndarray = field(
        default_factory=lambda: np.diag([0.1, 2000.0, 2000.0])  # angles are in rad
    )

    # input bounds  — T bounds are set from PlantParams at setup time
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
    h_min: float = -2.0        # below ground on purpose: h_ref passes through 0 at touchdown
    w_slack: float = 1e3       # penalty on violating the (soft) state bounds

    # first-order response of the inner loops  [s]
    tau_phi: float = 0.2
    tau_alpha: float = 0.2


NZ = 6          # measured state: x, y, h, V, gamma, chi
NX = 8          # NZ + inner-loop states phi, alpha
NU = 3          # T_cmd, phi_cmd, alpha_cmd
NS = 3          # slacks on h, V, gamma


class MPCSolveError(RuntimeError):
    """IPOPT did not converge; its iterate must not be flown."""


def _build_dynamics(vp: PlantParams, mc: MPCConfig):
    """Return a CasADi Function  f(z, u) -> zdot."""
    z = ca.SX.sym("z", NX)
    u = ca.SX.sym("u", NU)

    h, V, gam, chi, phi, alpha = z[2], z[3], z[4], z[5], z[6], z[7]
    T, phi_cmd, alpha_cmd = u[0], u[1], u[2]

    # aerodynamic forces
    qbar = 0.5 * vp.rho * V**2 * vp.S
    CL = vp.CL0 + vp.CLa * alpha
    CD = vp.CD0 + vp.k_drag * CL**2
    L = qbar * CL + T * ca.sin(alpha)        # force normal to the path
    X = T * ca.cos(alpha) - qbar * CD        # force along the path

    zdot = ca.vertcat(
        V * ca.cos(gam) * ca.cos(chi),
        V * ca.cos(gam) * ca.sin(chi),
        V * ca.sin(gam),
        X / vp.m - vp.g * ca.sin(gam),
        (L * ca.cos(phi) - vp.m * vp.g * ca.cos(gam)) / (vp.m * V),
        L * ca.sin(phi) / (vp.m * V * ca.cos(gam)),
        (phi_cmd - phi) / mc.tau_phi,        # inner loops are not instantaneous
        (alpha_cmd - alpha) / mc.tau_alpha,
    )
    return ca.Function("f_dyn", [z, u], [zdot], ["z", "u"], ["zdot"])


def _rk4_step(f_dyn, z, u, dt):
    """Single RK4 integration step."""
    k1 = f_dyn(z, u)
    k2 = f_dyn(z + dt / 2 * k1, u)
    k3 = f_dyn(z + dt / 2 * k2, u)
    k4 = f_dyn(z + dt * k3, u)
    return z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# MPC Solver
class LandingMPC:

    def __init__(self, mpc_cfg: MPCConfig, plant: PlantParams, ref_gen: RefTrajectory):
        self.mpc   = mpc_cfg
        self.plant = plant
        self.ref   = ref_gen
        self._solver = None

        # synchronise thrust bounds  (plant -> mpc config)
        self.mpc.T_max = self.plant.T_max
        self.mpc.T_min = self.plant.T_min

        self._w_warm = None

    def steady_input(self, V: float, gamma: float) -> np.ndarray:
        """Wings-level equilibrium [T, 0, alpha] at (V, gamma): the input reference."""
        p, mc = self.plant, self.mpc
        W, qS = p.m * p.g, 0.5 * p.rho * V ** 2 * p.S
        T = 0.0
        alpha = 0.0
        for _ in range(10):
            CL = (W * np.cos(gamma) - T * np.sin(alpha)) / qS
            alpha = (CL - p.CL0) / p.CLa
            T = (qS * (p.CD0 + p.k_drag * CL ** 2) + W * np.sin(gamma)) / np.cos(alpha)
        return np.array([np.clip(T, mc.T_min, mc.T_max), 0.0,
                         np.clip(alpha, mc.alpha_min, mc.alpha_max)])

    def setup(self):
        """Build the CasADi NLP."""
        mc = self.mpc
        N, nr = mc.N, RefTrajectory.N_REF
        f_dyn = _build_dynamics(self.plant, mc)

        Z = ca.SX.sym("Z", NX, N + 1)
        U = ca.SX.sym("U", NU, N)
        S = ca.SX.sym("S", NS, N)                 # soft state bounds, k = 1..N
        z0 = ca.SX.sym("z0", NX)
        u_prev = ca.SX.sym("u_prev", NU)
        Ref = ca.SX.sym("Ref", nr, N + 1)
        Uref = ca.SX.sym("Uref", NU, N)

        Q, Qf = ca.DM(mc.Q), ca.DM(mc.Q_terminal)
        R, Rr = ca.DM(mc.R), ca.DM(mc.R_rate)

        def err(k):
            r = Ref[:, k]
            return Z[:NZ, k] - ca.vertcat(
                r[RefTrajectory.IX], 0.0, r[RefTrajectory.IH],
                r[RefTrajectory.IV], r[RefTrajectory.IGAM], 0.0)

        obj = 0.0
        g_eq, g_soft = [Z[:, 0] - z0], []
        lo = ca.DM([mc.h_min, mc.V_min, mc.gamma_min])
        hi = ca.DM([1e4, mc.V_max, mc.gamma_max])
        # scale so that slacks are comparable (m, m/s, rad)
        scale = ca.DM([1.0, 1.0, np.deg2rad(5.0)])

        for k in range(N):
            ez = err(k)
            obj += ca.mtimes([ez.T, Q, ez])
            eu = U[:, k] - Uref[:, k]             # deviation from equilibrium, not from 0
            obj += ca.mtimes([eu.T, R, eu])
            du = U[:, k] - (U[:, k - 1] if k > 0 else u_prev)
            obj += ca.mtimes([du.T, Rr, du])

            g_eq.append(Z[:, k + 1] - _rk4_step(f_dyn, Z[:, k], U[:, k], mc.dt))

            # The measured state (k = 0) is never bounded; later states are softened,
            # so the problem stays feasible after an upset.
            b, s = Z[2:5, k + 1], scale * S[:, k]
            g_soft += [b + s - lo, hi - b + s]
            obj += mc.w_slack * (ca.sum1(S[:, k]) + ca.sumsqr(S[:, k]))

        eN = err(N)
        obj += ca.mtimes([eN.T, Qf, eN])

        w = ca.vertcat(ca.vec(Z), ca.vec(U), ca.vec(S))
        p = ca.vertcat(z0, u_prev, ca.vec(Ref), ca.vec(Uref))
        g_eq, g_soft = ca.vertcat(*g_eq), ca.vertcat(*g_soft)

        u_lo = [mc.T_min, -mc.phi_max, mc.alpha_min]
        u_hi = [mc.T_max, mc.phi_max, mc.alpha_max]
        nz = NX * (N + 1)
        z_lo = np.full((N + 1, NX), -np.inf)
        z_lo[1:, 3] = 1.0                        # keeps V > 0 (model divides by V)
        self._lbx = np.concatenate([z_lo.ravel(), np.tile(u_lo, N), np.zeros(NS * N)])
        self._ubx = np.concatenate([np.full(nz, np.inf), np.tile(u_hi, N),
                                    np.full(NS * N, np.inf)])
        self._lbg = np.zeros(g_eq.numel() + g_soft.numel())
        self._ubg = np.concatenate([np.zeros(g_eq.numel()), np.full(g_soft.numel(), np.inf)])

        self._solver = ca.nlpsol(
            "landing_mpc", "ipopt",
            {"f": obj, "x": w, "p": p, "g": ca.vertcat(g_eq, g_soft)},
            {"ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.max_iter": 200,
             "ipopt.tol": 1e-4, "print_time": False})

    def solve(
        self,
        z0: np.ndarray,
        ref_horizon: np.ndarray,
        u_prev: np.ndarray,
        att: tuple,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        z0          : (6,) measured [x, y, h, V, gamma, chi]
        ref_horizon : (N+1, N_REF)
        u_prev      : (NU,) input applied over the previous MPC interval
        att         : measured (phi, alpha)
        Returns u_opt (NU,), z_pred (N+1, NX).
        Raises MPCSolveError if IPOPT does not converge (warm start is then dropped).
        """
        N = self.mpc.N
        x0 = np.concatenate([z0, att])
        u_ref = np.array([self.steady_input(r[RefTrajectory.IV], r[RefTrajectory.IGAM])
                          for r in ref_horizon[:N]])
        p_val = np.concatenate([x0, u_prev, ref_horizon.ravel(), u_ref.ravel()])

        if not np.all(np.isfinite(p_val)):
            self.reset_warm_start()
            raise MPCSolveError("non-finite state or reference")

        if self._w_warm is not None:
            w0 = self._w_warm
        else:
            w0 = np.concatenate([np.tile(x0, N + 1), u_ref.ravel(), np.zeros(NS * N)])

        sol = self._solver(x0=w0, p=p_val, lbx=self._lbx, ubx=self._ubx,
                           lbg=self._lbg, ubg=self._ubg)

        stats = self._solver.stats()
        if not stats["success"]:                 # IPOPT failures do not raise by themselves
            self.reset_warm_start()
            raise MPCSolveError(stats["return_status"])

        w = np.array(sol["x"]).ravel()
        nz, nu = NX * (N + 1), NU * N
        z_opt = w[:nz].reshape(N + 1, NX)
        u_opt = w[nz:nz + nu].reshape(N, NU)
        s_opt = w[nz + nu:].reshape(N, NS)

        # shift warm start for next call
        shift = lambda a: np.vstack([a[1:], a[-1:]]).ravel()
        self._w_warm = np.concatenate([shift(z_opt), shift(u_opt), shift(s_opt)])
        return u_opt[0].copy(), z_opt

    def reset_warm_start(self):
        self._w_warm = None
