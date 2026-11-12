"""
Example 05 -- Snapshots and rollouts: the building block for search / "pruning" methods.

Many planning methods (tree search, sampling-based MPC, branch-and-bound) need to
  1. save the current simulator state,
  2. try a candidate control sequence for a short horizon,
  3. score it, discard (prune) bad branches early,
  4. restore the state and try the next candidate.
This example does exactly that with X8Sim.save_state()/restore_state() for a tiny
2-level tree of elevator increments, pruning any branch whose partial cost already
exceeds the best complete cost (branch-and-bound).

Deterministic wind: use the Python wind fields (functions of t and position). JSBSim's
Dryden turbulence is NOT restored by restore_state() (its random state is internal).

Run:  python ex05_snapshots_rollouts_pruning.py
"""
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from x8_dictionary import X8Sim, Microburst  # noqa: E402

GS = math.radians(-4.0)
sim = X8Sim()
trim = sim.trim(airspeed=18, gamma_deg=-4, altitude=23, pn=-286)   # start 3 m above the glide slope
field = Microburst(center_n=-230, r_core=50, w_max=2.0, u_max=3.0)


def rollout(elev_seq, seg=1.0):
    """Apply each elevator increment for `seg` seconds; return accumulated cost per segment."""
    costs = []
    for de in elev_seq:
        sim.set_controls(elevator=trim.elevator + de, throttle=trim.throttle)
        c = 0.0
        for _ in range(int(seg / sim.dt)):
            pn, pe, h = sim.position_ned()
            sim.set_gust(*field(sim.time, pn, pe, h))
            sim.step()
            h_ref = -sim.position_ned()[0] * math.tan(-GS)
            c += (sim.position_ned()[2] - h_ref) ** 2 * sim.dt
        costs.append(c)
    return costs


candidates = [-0.12, -0.06, 0.0, 0.06, 0.12]
root = sim.save_state()

# level 1: try every first move, remember the cost and the snapshot after it
level1 = []
for first in candidates:
    sim.restore_state(root)
    c1 = rollout([first])[0]
    level1.append((c1, first, sim.save_state()))
level1.sort(key=lambda item: item[0])          # expand the most promising branch first

# level 2: branch-and-bound
best_cost, best_seq, evaluated, pruned = math.inf, None, 0, 0
for c1, first, snap in level1:
    if c1 >= best_cost:                        # the partial cost alone is already worse:
        pruned += len(candidates)              # prune the whole subtree
        continue
    for second in candidates:
        sim.restore_state(snap)
        c = c1 + rollout([second])[0]
        evaluated += 1
        if c < best_cost:
            best_cost, best_seq = c, (first, second)

print(f"evaluated {evaluated} leaves, pruned {pruned} of {len(candidates) ** 2}")
print(f"best elevator increments {best_seq}, cost {best_cost:.4f} m^2 s")

# brute force check
sim.restore_state(root)
brute = []
for seq in itertools.product(candidates, repeat=2):
    sim.restore_state(root)
    brute.append((sum(rollout(seq)), seq))
print("brute-force optimum      ", min(brute)[1], f"cost {min(brute)[0]:.4f}")
