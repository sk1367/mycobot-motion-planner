# mycobot-motion-planner

Motion planning, kinematic validation and simulation for pick-and-place on a 6-axis myCobot 320 arm. It started as a UCL group script and grew into a planner that checks every move of a job before any command reaches the robot.

- **Forward and inverse kinematics** built from the manufacturer's modified DH parameters. Inverse kinematics uses a damped least-squares solver, seeded from the previous waypoint so the arm stays in one configuration, with restarts when it fails.
- **Path planning** through a safe height (lift, traverse, descend), turned into evenly spaced Cartesian waypoints.
- **Pre-flight safety checks** on every waypoint: reachability inside the joint limits, a keep-out zone around the base, clearance above the table for the tool and every joint, and joint jumps that show the solver flipping to another configuration. If one check fails, the job doesn't run.
- **Trajectory timing**: the original fixed-delay timing compared with minimum-jerk and trapezoidal velocity profiles, measured by cycle time and the number of sudden speed changes.
- **A simulator** behind the same interface as the real arm (via pymycobot), so the whole job runs and is tested without hardware, and renders the 3D animation below.

![Simulated myCobot 320 running one pick-and-place cycle](assets/demo.gif)

```text
$ cobot audit --cell config/original_cell.yaml
Audit of 'original script (February 2026)' (flange frame, safe height 140 mm)

| Pose  | x, y, z (mm)           | Distance from base axis (mm) | Reachable | In keep-out | Verdict                                          |
|-------|------------------------|------------------------------|-----------|-------------|--------------------------------------------------|
| HOME  | 0, 0, 0                | 0                            | no        | yes         | fail: unreachable, inside the base keep-out zone |
| PICK  | -158.2, -101.77, 12.39 | 188                          | yes       | no          | pass                                             |
| POS_A | -30, -10, 30           | 32                           | yes       | yes         | fail: inside the base keep-out zone              |
| POS_B | 30, -10, 30            | 32                           | yes       | yes         | fail: inside the base keep-out zone              |

3 of 4 poses failed: HOME, POS_A, POS_B
```

That is the audit of the script my group submitted in February 2026. Three of its four poses ask for positions inside the robot's own base. The rest of this README explains how the new version catches that, and what else it measures.

## In the lab

Two clips from our lab session in February 2026, before the rewrite. They show the real arm, not the simulator. The GIFs are sped up; click through for the full-speed videos (no sound).

| Bench run | Preset sequence |
|---|---|
| [![The arm moving on the lab bench](docs/media/arm-lab-run.gif)](docs/media/arm-lab-run.mp4) | [![The arm running a preset sequence](docs/media/arm-preset-sequence.gif)](docs/media/arm-preset-sequence.mp4) |
| [Full video, 38 s](docs/media/arm-lab-run.mp4) | [Full video, 20 s](docs/media/arm-preset-sequence.mp4) |

## The problem

In a UCL group project we programmed a myCobot 320 to move an object from a fixed pick point to position A or B, for as many cycles as the user asked. The script ([`original/pick_and_place.py`](original/pick_and_place.py)) moves through a safe height: lift, move across, descend. It sends evenly spaced waypoints with `send_coords`, sleeping 0.1 s after each one and 2 s after each gripper action.

Two things made it hard to get right:

- **Coordinate mistakes are invisible in the code.** `send_coords` reads `[x, y, z, rx, ry, rz]` as millimetres and degrees from the centre of the base. Our `HOME = [0, 0, 0, 0, 0, 0]` therefore asks for the centre of the base itself, and `POS_A`/`POS_B` sit 32 mm from the base's centre line, 30 mm up: inside the base. Those values look like joint angles instead (all zeros is the arm's joint-space home, and A and B differ only in the sign of joint 1), so they were probably meant for `send_angles`. Nothing flags this until the arm moves.
- **Tuning was trial and error.** We adjusted the safe height and step size by hand to balance smoothness against speed. Every try meant logging in to the robot through a terminal, so each change was slow.

Anyone programming a small arm with hand-entered coordinates has the same two problems. This project answers three questions before the arm moves: is this plan safe to run, what does each setting cost in cycle time, and where does the time go?

## Quickstart

Needs Python 3.10 or newer. No API keys or secrets.

```bash
git clone https://github.com/sk1367/mycobot-motion-planner.git
cd mycobot-motion-planner
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cobot audit --cell config/original_cell.yaml   # check the original script's poses
cobot run --jobs A,B,A                         # plan, check and simulate three cycles
cobot run                                      # ask for the target and cycles, like the original
pytest -q                                      # 48 tests, about 15 s
python scripts/make_figures.py                 # rebuild every figure and results file
```

On the robot itself (myCobot 320 Pi), replace the demo poses in `config/demo_cell.yaml` with positions measured on your arm, set `tool_down_rxryrz` from `get_coords()` with the gripper pointing straight down, then:

```bash
pip install -e ".[robot]"
cobot run --robot --target A --cycles 3
```

`cobot run` refuses to start if any waypoint fails a check, and Ctrl+C stops the arm. The real-arm back end sends the same commands as the original script (and is tested against a stand-in for pymycobot), but it has not been run on the arm since the rewrite.

## How it works

```mermaid
flowchart LR
    A["cell file (YAML)<br/>poses, safe height, limits"] --> B["plan_job<br/>waypoints and grips"]
    B --> C{"validate_plan<br/>reach, keep-out,<br/>table, joint jumps"}
    C -- "any problem" --> D["refuse and report"]
    C -- "all clear" --> E["execute"]
    E --> F["SimArm<br/>simulated clock"]
    E --> G["MyCobotArm<br/>pymycobot"]
```

| Module | What it does |
|---|---|
| `kinematics.py` | Forward kinematics from Elephant Robotics' published modified DH table, and damped least-squares inverse kinematics within the joint limits. |
| `safety.py` | Checks every waypoint: a joint solution exists, the tool stays out of a cylinder around the base, nothing goes below the table, and close waypoints don't need a large joint change (a sign the arm would swing into another configuration). Also checks the safe height clears the tallest object. |
| `task.py` | Builds the lift, cross and descend route from the original script, runs the plan, and handles input (re-asks on a bad answer; job lists such as `A,B,A`). |
| `arm.py` | One interface, two back ends: a simulator that solves IK for every move and keeps a simulated clock, and the real arm through pymycobot. |
| `trajectory.py`, `analysis.py` | The original fixed-delay timing compared with time-scaled profiles, and the safe-height and step-size sweep. |

Positions in the cell file are gripper-tip coordinates, so heights compare directly with object heights. The real-arm back end adds the tool length before calling `send_coords`.

## Results

All numbers come from `python scripts/make_figures.py` and are saved in [`results/`](results/). They describe the planner, the simulator and the demo cell (`config/demo_cell.yaml`): an example layout with 40 mm blocks and an estimated 100 mm gripper, not measurements from the robot.

### 1. The audit catches the original coordinate mistake

`HOME` at (0, 0, 0): the solver finds no joint solution (it gets no closer than 38 mm), and the point is inside the base anyway. For `POS_A` and `POS_B` the solver does find joint angles that put the flange there, which is why a reach check alone isn't enough: those configurations would drive the arm into its own base, and the keep-out check rejects them. `PICK` passes on position. Orientation is not checked for these poses because Elephant does not document the 320's Euler convention; position alone is enough to reject the other three.

### 2. Where a cycle's time goes

With the original fixed delays (0.1 s per waypoint, 2 s per gripper action), one cycle in the demo cell takes 10.4 s, about 346 cycles an hour:

| Part of the cycle | Seconds | Share |
|---|---|---|
| Moving across at the safe height | 4.0 | 38% |
| Gripper waits (2 x 2 s) | 4.0 | 38% |
| Lifts | 1.2 | 12% |
| Descents | 1.2 | 12% |

The two fixed gripper waits cost as much as all the horizontal travel. They are the first thing to measure on the arm: if the gripper finishes sooner, reading its state instead of sleeping is the cheapest speed-up available.

### 3. Fixed delays tie speed to jerkiness

![Vertical velocity and horizontal speed for one leg under three timing profiles](assets/motion_profiles.png)

The original sends one waypoint every 0.1 s, so the tool is asked to go from rest to full speed instantly at every start, corner and stop. The table compares that with two standard time-scaled profiles, given exactly the same time for each segment so the cycle time is unchanged (step size 10 mm, one full cycle):

| Timing | Cycle | Peak speed | Peak acceleration | Instant speed changes | Steps in acceleration |
|---|---|---|---|---|---|
| Original: one waypoint every 0.1 s | 10.4 s | 113 mm/s | unbounded | 10 | n/a |
| Trapezoidal speed (25% ramps) | 10.4 s | 151 mm/s | 889 mm/s² | 0 | 24 |
| Minimum jerk | 10.4 s | 212 mm/s | 962 mm/s² | 0 | 0 |

In the original method the step size sets both the speed and the size of every instant change: 5 mm steps give a 16.8 s cycle with jumps of up to 76 mm/s, 20 mm steps give 7.1 s with jumps of up to 313 mm/s. That is the smoothness-against-speed trade-off we were tuning by hand. Time scaling breaks the link. The minimum-jerk profile keeps the 10.4 s cycle with no instant changes in speed or acceleration; the price is a higher peak speed (212 mm/s against 113 mm/s).

Limitation: these are the motions the script asks for. The arm's firmware does its own interpolation between commands, so the real motion is smoother than the fixed-delay line suggests. It has not been measured.

### 4. The safe height has a feasible band and a price

![Cycle time against safe height for three step sizes](assets/safe_height_sweep.png)

In the demo cell, safe heights from 60 mm (40 mm blocks plus a 20 mm margin) to 230 mm pass every check (tested every 10 mm). Above 230 mm the far transit points are out of reach with the gripper pointing down. Within the band, each extra 10 mm of safe height costs 0.4 s per cycle at 10 mm steps (four vertical moves per cycle) and 0.8 s at 5 mm steps. The recommendation follows: use the lowest safe height that clears the tallest object plus a margin. The demo uses 80 mm.

## Decisions and what failed

- **Kept the original route.** Lift, cross and descend is simple and predictable; the change is that every waypoint is now checked before anything moves.
- **Gripper-tip coordinates in the config.** Heights then compare directly with object heights; the arm back end converts to flange coordinates.
- **Elephant's DH table, not a URDF.** It is the vendor's own model of the 320 Pi and fits in six lines.
- **Numerical IK, not a closed-form solution.** It works from the DH table alone. The catch is that a solver failing to converge doesn't prove a point is unreachable, which is one reason the keep-out check exists.
- **Failed first: elbow-down solutions.** The first version picked valid but unnatural elbow-down configurations. It now starts from an elbow-up pose and seeds each waypoint from the previous solution, so the arm stays in one configuration and a real flip shows up as a joint jump.
- **Failed first: a solver-dependent table check.** "Does any part of the arm go below the table?" initially depended on which solution the solver happened to find. It now searches for any configuration that keeps the whole arm above the table before failing a pose.
- **In the lab:** small height errors in the pick pose decided whether the grip worked, and the slow edit-and-retry loop (terminal, password, switching Wi-Fi networks to read the docs) made every change expensive. Hardware problems took time too: a gripper that would not open or close, cable pins, the wrong Python environment and a vice that let the robot fall. The simulator exists so coordinate and reach mistakes show up in under a second, before anyone is in the lab.

## Next steps

1. Re-run on the arm with measured poses, logging `get_coords()` at a fixed rate to compare the real motion with the reference.
2. Stream the minimum-jerk trajectory to the arm instead of using fixed sleeps.
3. Replace the fixed gripper waits with a check of the gripper's state.
4. Check orientation as well, once the Euler convention is confirmed on the arm.
5. Model the links as volumes rather than points for collision checks.

## Sources, licence and credits

- Kinematic model: Elephant Robotics, [myCobot 320 Pi coordinate system](https://docs.elephantrobotics.com/docs/mycobot_320_pi_en/2-ProductFeature/2.2_320_PI_product/2.2.5-CoordinateSystem.html) (modified DH table). Joint ranges: Elephant Robotics, [myCobot 320 Pi product parameters](https://docs.elephantrobotics.com/docs/gitbook-en/2-serialproduct/2.2-320/2.2.4.1%20Introduction%20of%20product%20parameters.html).
- Estimates to replace with measurements: the 100 mm gripper length, the 70 mm base keep-out radius and the demo poses.
- No dataset is used. Code licence: MIT (see [LICENSE](LICENSE)).
- The original script ([`original/pick_and_place.py`](original/pick_and_place.py)) comes from a UCL group project in February 2026. I led the three-person team and did the work on the script.
