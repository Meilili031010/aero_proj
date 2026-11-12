# Dictionary program: JSBSim + Skywalker X8 reference

A look-up reference for reading data from and sending inputs to JSBSim with the
Skywalker X8 model in `../aircraft/x8/x8.xml`, aimed at landing control in unsteady flow.

```
dictionary program/
├── x8_dictionary.py          <- the dictionary + X8Sim wrapper (import this)
├── x8_property_catalog.txt   <- all ~480 live JSBSim properties of the X8
└── examples/
    ├── ex01_basic_io.py                      raw JSBSim API vs. wrapper, finding properties
    ├── ex02_trim_and_linearize.py            trim table, A/B matrices, modes, LQR
    ├── ex03_wind_turbulence_gusts.py         steady wind, Dryden, 1-cos gust, microburst, shear
    ├── ex04_landing_in_unsteady_flow.py      closed-loop landing TEMPLATE (glide slope + flare)
    └── ex05_snapshots_rollouts_pruning.py    save/restore state, branch-and-bound pruning
```

Run everything with the project venv:

```bash
cd "dictionary program/examples" && ../../.venv/bin/python ex04_landing_in_unsteady_flow.py
```

## Looking things up

```bash
../.venv/bin/python x8_dictionary.py wind
```

| command | shows |
|---|---|
| `python x8_dictionary.py` | overview + list of categories |
| `python x8_dictionary.py <text>` | every dictionary entry containing `<text>` |
| `python x8_dictionary.py --category atmosphere` | one category |
| `python x8_dictionary.py --catalog [filter]` | the live JSBSim catalog |

From Python: `lookup("alpha")`, `print_category("fcs")`, `sim.catalog("gust")`.

Categories in `PROPERTIES`: `fcs`, `propulsion`, `ic`, `position`, `attitude`,
`velocities`, `aero`, `forces`, `accelerations`, `atmosphere`, `inertia`, `simulation`, `api`.
Each entry is `property: (unit, access, meaning)`. The access codes are R (read), W (write),
RW (both), and IC (initial condition, applied by `run_ic()`).

## X8Sim cheat sheet (SI units)

| task | call |
|---|---|
| create | `sim = X8Sim(dt=1/120)` |
| initial condition | `sim.init(altitude=30, airspeed=18, heading_deg=0, pn=-400, gamma_deg=-4)` |
| trim (still air) | `tr = sim.trim(airspeed=18, gamma_deg=-4, altitude=28, pn=-400)` -> `tr.alpha, tr.elevator, tr.throttle` |
| inputs | `sim.set_controls(elevator=.., aileron=.., throttle=..)` |
| step | `sim.step()` (one dt), `sim.run_for(5.0, callback)` |
| state | `sim.get_state()` dict, `sim.state_vector()` array `[pn pe h u v w phi theta psi p q r]` |
| air data | `sim.airdata()` -> `Va, Vg, alpha, beta, gamma, course, climb_rate, sink_rate, qbar, rho, Nz` |
| forces | `sim.forces_moments()`, `sim.mass_properties()` |
| any property | `sim.get("aero/alpha-deg")`, `sim.set("atmosphere/turb-type", 3)`, raw: `sim.fdm[...]` |
| steady wind | `sim.set_steady_wind(north, east, down)` or `sim.set_wind_from(speed, from_deg)` |
| turbulence | `sim.set_turbulence("dryden", wind20=7.5, severity=3, seed=1)` |
| discrete gust | `sim.start_cosine_gust(3.0, direction=(0,0,1), frame="ned")` |
| any wind field | each step: `sim.set_gust(*field(sim.time, *sim.position_ned()))` |
| read wind | `sim.get_wind()` -> steady / gust / turbulence / total (NED, m/s) |
| linear model | `A, B, lon, lat = sim.linearize()` (after `trim`) |
| branch / rollout | `snap = sim.save_state()` ... `sim.restore_state(snap)` |
| landing | `sim.has_touched_down(0.08)`, `sim.touchdown_report()` |
| logging | `log = Logger(); log.record(sim, extra=..); log.to_csv("run.csv")` |

## Things to know about this X8 model

1. **Controls.** The X8 is a flying wing with elevator, aileron and throttle. It has no rudder.
   Elevator and aileron commands run from −1 to 1 (±30°), and throttle from 0 to 1.
   A positive elevator command means trailing edge down, which pitches the **nose down**.
   A positive aileron command rolls the right wing down.
2. **Built-in trim.** `fdm.do_trim()` fails on this model. Thrust is an external force
   (Reinhardt et al. 2022), not a JSBSim engine, so use `X8Sim.trim()` (scipy least squares).
3. **No landing gear.** The aircraft falls through the ground, so detect touchdown with
   `has_touched_down()` using altitude above ground.
4. **Coordinates.** `pn` and `pe` are measured from the origin passed to `init()`, so put
   the touchdown point there with the runway pointing north (`heading_deg=0`). `h` is
   height above ground, and NED wind is the direction the air moves *to*.
5. **Trim is computed in still air.** Wind switched on after trimming acts like a sudden gust.
6. **Snapshots** store the 12 states, controls, time, steady wind and manual gust. Dryden
   turbulence keeps an internal random state that is not restored. For repeatable branches
   in search or pruning methods, use the Python wind fields (`WindShear`, `Microburst`,
   `DiscreteGustSequence`, `combine`), which depend only on time and position.
7. **Output.** The `<output>` CSV defined in x8.xml is switched off by default.
   Use `X8Sim(write_csv=True)` to get `JSBoutX8.csv`.
8. **Steep descents.** With the throttle at 0 the X8 glides no steeper than about −5.5° at
   16 m/s, so `trim()` returns `success=False` for steeper approaches.
