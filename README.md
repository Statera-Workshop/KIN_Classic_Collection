# KIN_Classic_Collection

Classic robot-arm kinematics and dynamics: 8 algorithms in one repository, one file per algorithm, all with the same layout. Part of the Physical AI
Spider Grid (PAI-SG) of the Statera Working Group.

| | |
|---|---|
| Learning paradigm | non_learning |
| Function families | M02, M04, M07, M08 by output |
| Software nodes | E05, E11, E13, E14 (where the output is used) |
| Check level | **S, first-pass check** on small simulated problems. It is not a benchmark, not a performance claim and not evidence for a real robot. |

## Results

Seed 777. "Seeds" counts how many of the seeds 777-781 pass; every seed is a new problem set. An algorithm passes when it
beats the simple reference named in its file and meets the extra condition in `check()`.

<!-- results:begin -->
| Algorithm | Type | Function | SW nodes | Metric | Value | Reference | Verdict | Seeds |
|---|---|---|---|---|---:|---:|---|---|
| [Forward dynamics (ABA)](algorithms/aba.py) | computational primitive | `prediction.world_dynamics` | E13 E14 | largest acceleration error (rad/s^2) (lower is better) | 6.406e-14 | 19.97 | pass | 5/5 |
| [Mass matrix (CRBA)](algorithms/crba.py) | computational primitive | `control.actuator_control` | E13 E14 | largest entry error (kg m^2) (lower is better) | 4.441e-16 | 0.5958 | pass | 5/5 |
| [Forward kinematics (DH)](algorithms/fk_denavit_hartenberg.py) | mathematical model | `state_spatial.state_estimation` | E05 E11 E13 | largest difference to an independent calculation (lower is better) | 6.661e-16 | 0.004348 | pass | 5/5 |
| [Forward kinematics (PoE)](algorithms/fk_product_of_exponentials.py) | mathematical model | `state_spatial.state_estimation` | E05 E11 E13 | largest difference to an independent calculation (lower is better) | 7.355e-16 | 0.004348 | pass | 5/5 |
| [Geometric Jacobian](algorithms/geometric_jacobian.py) | computational primitive | `state_spatial.state_estimation` | E11 E13 | mean twist error (m/s, rad/s) (lower is better) | 2.127e-10 | 0.2527 | pass | 5/5 |
| [Analytic IK (6R, parallel axes)](algorithms/ik_analytic_6r.py) | algorithm | `planning.path_motion_planning` | E11 E13 | poses with the original joints among the solutions (higher is better) | 1 | 0.9 | pass | 5/5 |
| [Damped least-squares IK](algorithms/ik_damped_least_squares.py) | algorithm | `planning.path_motion_planning` | E11 E13 | poses solved (higher is better) | 1 | 0.88 | pass | 5/5 |
| [Inverse dynamics (RNEA)](algorithms/rnea.py) | computational primitive | `control.actuator_control` | E13 E14 | mean power error (W) (lower is better) | 1.206e-05 | 6.527 | pass | 5/5 |
<!-- results:end -->

Details of every run: `results/NAME.json`. The same table for scripts: `catalog.csv`.

## Use

```bash
pip install -r requirements.txt   # Python 3.10 or newer
python run.py --list          # algorithms, function, software nodes
python run.py --algo aba
python run.py --all --repeats 4
```

Copy the file of one algorithm together with `classic_kit.py`, and the files it imports, into your project. `bench.py` holds only the simulated
problems of the checks and small shared helpers.

## Layout

| Path | Content |
|---|---|
| `algorithms/NAME.py` | the algorithm, `INFO` (type, family, paper, function, nodes, inputs, outputs, origin, limits) and `check(seed)` |
| `algorithms/bench.py` | simulated robots, sensors and maps |
| `classic_kit.py`, `run.py` | shared helpers and runner, identical in all eight collections |
| `library_check.py`, `library_check.csv` | comparison with standard libraries; packages in `requirements-check.txt` |
| `catalog.csv`, `results/` | written by `python run.py --all --write` |

## Comparison with standard libraries

Same input, this code against the package. It shows that the calculation is right on these inputs, not how well the method works.

| Code | Package | Compared quantity | Largest difference | Result |
|---|---|---|---:|---|
| `fk_denavit_hartenberg` | pin 4.1.0 | flange pose | 2.50e-16 | agree |
| `fk_product_of_exponentials` | pin 4.1.0 | flange pose | 9.99e-16 | agree |
| `geometric_jacobian` | pin 4.1.0 | 6 x 6 Jacobian | 2.50e-16 | agree |
| `ik_analytic_6r` | pin 4.1.0 | pose of all solutions | 1.31e-13 | agree |
| `ik_damped_least_squares` | pin 4.1.0 | pose of the solution | 5.95e-07 | agree |
| `rnea` | pin 4.1.0 | joint torque (N m) | 2.84e-14 | agree |
| `crba` | pin 4.1.0 | mass matrix (kg m^2) | 2.22e-15 | agree |
| `aba` | pin 4.1.0 | joint acceleration (rad/s^2) | 1.46e-11 | agree |

The other algorithms have no library comparison yet.

## Before use on a robot

Read `limits` in the file of the algorithm. The code has no real-time guarantee, no input checks and no safety function.

## Licence

MIT (see `LICENSE`). NumPy and SciPy are installed separately (BSD).
