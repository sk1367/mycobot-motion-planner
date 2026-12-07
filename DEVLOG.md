# Devlog

## 2 December 2026

**Done**
- Copied the February 2026 group script into `original/` unchanged, from the report's code listing.
- Built a kinematic model of the myCobot 320 Pi from Elephant Robotics' modified DH table: forward kinematics, damped least-squares inverse kinematics, and a Jacobian checked against finite differences.
- Added pre-flight checks (reach, base keep-out, table, joint jumps, safe height against object height) and a simulator with the same interface as the real arm.
- Rebuilt the pick-and-place logic around them: YAML cell files, input that re-asks on a bad answer, job lists such as `A,B,A`, Ctrl+C stop.
- Analysis: the original fixed-delay timing against trapezoidal and minimum-jerk profiles, a safe-height and step-size sweep, and a cycle-time breakdown.
- 48 tests and a GitHub Actions workflow (ruff and pytest on Python 3.10 and 3.12). One script rebuilds every figure and results file.

**Decisions**
- Cell files use gripper-tip coordinates; the real-arm back end converts them to flange coordinates for `send_coords`.
- The original poses are checked on position only, because the 320's Euler convention is not documented.
- Inverse kinematics starts from an elbow-up pose and seeds each waypoint from the previous solution.

**What failed**
- The first solver runs picked elbow-down configurations. Fixed with the elbow-up starting pose.
- The "arm below the table" check depended on which solution the solver found first. It now searches for a configuration that passes before failing a pose.

**Finding**
- Read as `send_coords` targets, HOME, POS_A and POS_B in the submitted script are inside the robot's base. The values look like joint angles.

**Next**
- Find out what the arm actually did for HOME, POS_A and POS_B on the day (notes, photos or video from the session).
- On the arm: measure the poses, the gripper length and the real motion (log `get_coords()` at a fixed rate).

## 2026-12-07

- Done: added two lab clips from February 2026 to `docs/media/` (silent H.264 MP4s, about 1 to 1.5 MB each, plus sped-up GIF previews of about 3.5 MB) and an "In the lab" section to the README.
- Decisions: stripped the audio so classmates' voices aren't published; everyone clearly visible agreed to appear. GIFs show inline because GitHub won't play an MP4 stored in the repo inside a README, so each GIF links to its MP4.
- Next step: replace the clips with a recording of the rewritten code running on the arm.
