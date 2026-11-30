"""
Closed-loop landing simulation:  JSBSim (State) + MPC + RefTrajectory.

Architecture
------------
  JSBSim (120 Hz)   ←  inner-loop PD (elevator/aileron/throttle)
                         ↑
  MPC (10 Hz)        →  [T_cmd, φ_cmd, α_cmd]
                         ↑
  RefTrajectory      →  [pn_ref, h_ref, V_ref, γ_ref, φ_ref]  horizon
                         ↑
  extract_mpc_state  ←  JSBSim state + airdata
"""

import numpy as np
import matplotlib.pyplot as plt

# --- your existing modules ---
from state import State                                    # JSBSim wrapper
from ref_traj import RefTrajectory, LandingConfig
from mpc_solver import LandingMPC, MPCConfig, PlantParams
from interface import (extract_mpc_state, ControlMapper,
                       InnerLoopGains, NX_MPC)


def run_landing():
    # ==================================================================
    # 1. Configuration
    # ==================================================================
    dt_sim = 1 / 120                       # JSBSim time step
    dt_mpc = 0.1                           # MPC time step
    steps_per_mpc = int(round(dt_mpc / dt_sim))   # = 12

    landing_cfg = LandingConfig(
        gamma_glide=np.deg2rad(-3.0),
        V_approach=18.0,
        h_flare=8.0,
        tau_flare=3.0,
        h_aim=0.3,
        V_touchdown=14.0,
    )

    # ==================================================================
    # 2. Initialise JSBSim and trim
    # ==================================================================
    sim = State(dt=dt_sim)

    trim = sim.trim(airspeed=landing_cfg.V_approach,
                    gamma_deg=np.rad2deg(landing_cfg.gamma_glide),
                    altitude=50.0,
                    heading_deg=0.0,
                    pn=-300.0)             # start 300 m before touchdown point
    print(f"Trim: success={trim.success}, α={np.rad2deg(trim.alpha):.2f}°, "
          f"elevator={trim.elevator:.4f}, throttle={trim.throttle:.4f}")

    if not trim.success:
        print("WARNING: trim did not converge, continuing anyway")

    # --- read ALL plant params from JSBSim (mass, aero, thrust) -------
    plant = PlantParams.from_sim(sim)
    print(f"PlantParams from JSBSim:  m={plant.m:.3f} kg, S={plant.S:.4f} m², "
          f"rho={plant.rho:.4f}")
    print(f"  CL0={plant.CL0:.4f}, CLa={plant.CLa:.4f}, "
          f"CD0={plant.CD0:.5f}, k={plant.k_drag:.5f}, T_max={plant.T_max:.2f} N")

    # ==================================================================
    # 3. Build MPC + reference + control mapper
    # ==================================================================
    mpc_cfg = MPCConfig(N=30, dt=dt_mpc,
                        T_max=plant.T_max, T_min=plant.T_min)
    ref_gen = RefTrajectory(landing_cfg)
    mpc = LandingMPC(mpc_cfg=mpc_cfg, plant=plant, ref_gen=ref_gen)
    mpc.setup()

    gains = InnerLoopGains(T_max=plant.T_max)
    mapper = ControlMapper(gains)
    mapper.set_trim(sim)       # read α_trim, de_trim from the trimmed state

    # ==================================================================
    # 4. Run closed-loop simulation
    # ==================================================================
    t_log, z_log, u_mpc_log, u_jsb_log, ref_log = [], [], [], [], []

    u_mpc = np.array([trim.throttle * plant.T_max,  # T at trim
                       0.0,                          # φ = 0  (wings level)
                       trim.alpha])                  # α at trim

    max_time = 60.0        # seconds
    h_contact = 0.1        # belly contact height [m]

    while sim.time < max_time:
        # --- MPC step (every dt_mpc) ---
        z_mpc = extract_mpc_state(sim)
        ref_horizon = ref_gen.generate_horizon(z_mpc, mpc_cfg.N, mpc_cfg.dt)

        try:
            u_mpc, z_pred = mpc.solve(z_mpc, ref_horizon)
        except Exception as e:
            print(f"MPC solve failed at t={sim.time:.2f}: {e}")
            # hold previous command

        # --- inner loop: run JSBSim for steps_per_mpc sub-steps ---
        for _ in range(steps_per_mpc):
            cmds = mapper.map_controls(sim, u_mpc)
            sim.set_controls(**cmds)
            sim.step()

            if sim.has_touched_down(h_contact):
                break

        # --- log (once per MPC step) ---
        t_log.append(sim.time)
        z_log.append(extract_mpc_state(sim))
        u_mpc_log.append(u_mpc.copy())
        u_jsb_log.append([cmds["elevator"], cmds["aileron"], cmds["throttle"]])
        ref_log.append(ref_horizon[0].copy())

        # --- check touchdown ---
        if sim.has_touched_down(h_contact):
            td = sim.touchdown_report()
            print(f"\n=== TOUCHDOWN at t = {td['time']:.2f} s ===")
            print(f"  position:   pn = {td['pn']:.1f} m,  pe = {td['pe']:.1f} m")
            print(f"  sink rate:  {td['sink_rate']:.2f} m/s")
            print(f"  airspeed:   {td['airspeed']:.1f} m/s")
            print(f"  pitch:      {td['pitch_deg']:.1f}°")
            print(f"  roll:       {td['roll_deg']:.1f}°")
            break
    else:
        print(f"Sim ended at t={sim.time:.1f}s without touchdown")

    # ==================================================================
    # 5. Plot results
    # ==================================================================
    z_log = np.array(z_log)
    u_mpc_log = np.array(u_mpc_log)
    u_jsb_log = np.array(u_jsb_log)
    ref_log = np.array(ref_log)
    t_log = np.array(t_log)

    fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)

    # altitude
    axes[0].plot(t_log, z_log[:, 2], "b-", label="h (actual)")
    axes[0].plot(t_log, ref_log[:, RefTrajectory.IH], "r--", label="h (ref)")
    axes[0].set_ylabel("Altitude AGL (m)")
    axes[0].legend()
    axes[0].grid(True)

    # airspeed
    axes[1].plot(t_log, z_log[:, 3], "b-", label="V (actual)")
    axes[1].plot(t_log, ref_log[:, RefTrajectory.IV], "r--", label="V (ref)")
    axes[1].set_ylabel("Airspeed (m/s)")
    axes[1].legend()
    axes[1].grid(True)

    # flight-path angle
    axes[2].plot(t_log, np.rad2deg(z_log[:, 4]), "b-", label="γ (actual)")
    axes[2].plot(t_log, np.rad2deg(ref_log[:, RefTrajectory.IGAM]), "r--", label="γ (ref)")
    axes[2].set_ylabel("γ (deg)")
    axes[2].legend()
    axes[2].grid(True)

    # MPC controls
    axes[3].plot(t_log, u_mpc_log[:, 0], label="T_cmd (N)")
    axes[3].plot(t_log, np.rad2deg(u_mpc_log[:, 1]), label="φ_cmd (deg)")
    axes[3].plot(t_log, np.rad2deg(u_mpc_log[:, 2]), label="α_cmd (deg)")
    axes[3].set_ylabel("MPC outputs")
    axes[3].legend()
    axes[3].grid(True)

    # JSBSim controls
    axes[4].plot(t_log, u_jsb_log[:, 0], label="elevator")
    axes[4].plot(t_log, u_jsb_log[:, 1], label="aileron")
    axes[4].plot(t_log, u_jsb_log[:, 2], label="throttle")
    axes[4].set_ylabel("JSBSim cmds (norm)")
    axes[4].set_xlabel("Time (s)")
    axes[4].legend()
    axes[4].grid(True)

    plt.suptitle("X8 Landing NMPC — JSBSim Closed-Loop")
    plt.tight_layout()
    plt.savefig("landing_mpc_jsbsim.png", dpi=150)
    plt.show()
    print("Plot saved to landing_mpc_jsbsim.png")


if __name__ == "__main__":
    run_landing()
