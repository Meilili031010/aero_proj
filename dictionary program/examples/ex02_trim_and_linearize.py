"""
Example 02 -- Trim and linearise the X8 (the starting point for LQR / pole placement / gain design).

  * trim():      steady wings-level flight at a given airspeed and flight path angle
  * linearize(): numerical A, B  (12 states x 3 inputs), split into longitudinal / lateral
  * modes:       eigenvalues -> natural frequency, damping, time constant
Saves the matrices to linear_model.npz.

Run:  python ex02_trim_and_linearize.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from x8_dictionary import X8Sim, STATE_NAMES, INPUT_NAMES, RAD2DEG  # noqa: E402

np.set_printoptions(precision=4, suppress=True, linewidth=140)

sim = X8Sim()

# ---- trim table
print("Trim table (still air):")
print("  V[m/s] gamma[deg] alpha[deg] elevator throttle  ok")
for V in (14, 16, 18, 20, 22):
    for g in (0.0, -2.0, -4.0):
        t = sim.trim(airspeed=V, gamma_deg=g)
        print(f"  {V:6.1f} {g:9.1f} {t.alpha * RAD2DEG:10.2f} {t.elevator:8.3f} {t.throttle:8.3f}  {t.success}")

# ---- linearise around the approach condition
trim = sim.trim(airspeed=18, gamma_deg=-4, altitude=30)
print("\nApproach trim:", trim)
A, B, lon, lat = sim.linearize()

A_lon, B_lon = A[np.ix_(lon, lon)], B[np.ix_(lon, [0, 2])]      # inputs: elevator, throttle
A_lat, B_lat = A[np.ix_(lat, lat)], B[np.ix_(lat, [1])]         # input : aileron
print("\nLongitudinal states", [STATE_NAMES[i] for i in lon], "inputs ['elevator', 'throttle']")
print("A_lon =\n", A_lon, "\nB_lon =\n", B_lon)
print("\nLateral states", [STATE_NAMES[i] for i in lat], "input ['aileron']")
print("A_lat =\n", A_lat, "\nB_lat =\n", B_lat)


def modes(Am, name):
    print(f"\n{name} modes:")
    for ev in np.linalg.eigvals(Am):
        if abs(ev) < 1e-6:
            print(f"  {ev.real:+.4f}            (integrator: heading / altitude)")
        elif abs(ev.imag) > 1e-6 and ev.imag > 0:
            wn = abs(ev)
            print(f"  {ev:.4f}   wn = {wn:.3f} rad/s   zeta = {-ev.real / wn:.3f}")
        elif abs(ev.imag) <= 1e-6:
            print(f"  {ev.real:+.4f}            tau = {-1 / ev.real:.3f} s")


modes(A_lon, "Longitudinal (short period, phugoid, altitude)")
modes(A_lat, "Lateral (roll, Dutch roll, spiral, heading)")

out = Path(__file__).resolve().parent / "linear_model.npz"
np.savez(out, A=A, B=B, lon=lon, lat=lat, state_names=STATE_NAMES, input_names=INPUT_NAMES,
         x0=sim.state_vector(), u0=[trim.elevator, 0.0, trim.throttle])
print("\nsaved", out.name)

# ---- (optional) LQR on the longitudinal model with scipy
try:
    from scipy.linalg import solve_continuous_are
    Q = np.diag([1, 1, 1, 10, 1])           # u, w, q, theta, h
    R = np.diag([10, 10])                   # elevator, throttle
    P = solve_continuous_are(A_lon, B_lon, Q, R)
    K = np.linalg.solve(R, B_lon.T @ P)
    print("\nExample LQR gain K_lon (u = u0 - K (x - x0)):\n", K)
    print("closed-loop eigenvalues:", np.linalg.eigvals(A_lon - B_lon @ K))
except ImportError:
    pass
