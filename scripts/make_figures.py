"""Regenerate every figure and results file used in the README.

Usage:  python scripts/make_figures.py          (about a minute, mostly the GIF)
        python scripts/make_figures.py --no-gif
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from cobot.analysis import (
    MIN_JERK,
    ORIGINAL,
    PROFILE_NAMES,
    TRAPEZOID,
    cycle_breakdown,
    cycle_trajectories,
    feasible_band,
    leg_trajectories,
    profile_stats,
    safe_z_sweep,
    seconds_per_10mm,
)
from cobot.config import load_cell
from cobot.kinematics import ArmModel
from cobot.plotting import animate_cycle, plot_leg_profiles, plot_safe_z_sweep
from cobot.safety import audit_cell, audit_table

ROOT = Path(__file__).resolve().parents[1]
ASSETS, RESULTS, CONFIG = ROOT / "assets", ROOT / "results", ROOT / "config"
TARGET = "A"
STEPS = (5.0, 10.0, 20.0)


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    ASSETS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    model = ArmModel()
    cell = load_cell(CONFIG / "demo_cell.yaml")
    original = load_cell(CONFIG / "original_cell.yaml")
    summary: dict = {}

    # 1. Audit of the original script's poses and of the demo cell
    for name, c in (("original", original), ("demo", cell)):
        rows = audit_cell(c, model)
        (RESULTS / f"audit_{name}.md").write_text(audit_table(rows) + "\n", encoding="utf-8")
        summary[f"audit_{name}_failed"] = [r.name for r in rows if not r.ok]
        if name == "original":
            home = next(r for r in rows if r.name == "HOME")
            summary["original_home_closest_mm"] = round(home.pose.position_error_mm, 1)
            summary["original_ab_radial_mm"] = round(
                next(r for r in rows if r.name == "POS_A").radial_mm, 1
            )

    # 2. Where a cycle's time goes
    breakdown = cycle_breakdown(cell, TARGET)
    write_csv(
        RESULTS / "cycle_breakdown.csv", ["part", "seconds"], [[k, v] for k, v in breakdown.items()]
    )
    summary["cycle_breakdown_s"] = breakdown
    summary["gripper_share"] = round(breakdown["gripper waits"] / breakdown["total"], 3)

    # 3. Motion profiles: same path, same segment times, three timing laws
    stats_rows = []
    for step in STEPS:
        stepped = cell.with_changes(step_mm=step)
        for profile, s in profile_stats(cycle_trajectories(stepped, TARGET)).items():
            stats_rows.append(
                [
                    step,
                    profile,
                    round(s.duration_s, 2),
                    round(s.peak_speed, 1),
                    "" if s.peak_accel is None else round(s.peak_accel, 1),
                    s.speed_jumps,
                    round(s.largest_speed_jump, 1),
                    "" if s.accel_jumps is None else s.accel_jumps,
                ]
            )
    write_csv(
        RESULTS / "motion_profiles.csv",
        [
            "step_mm",
            "profile",
            "cycle_s",
            "peak_speed_mm_s",
            "peak_accel_mm_s2",
            "instant_speed_changes",
            "largest_speed_change_mm_s",
            "acceleration_steps",
        ],
        stats_rows,
    )
    summary["profiles_step10"] = {
        r[1]: dict(
            zip(
                [
                    "cycle_s",
                    "peak_speed",
                    "peak_accel",
                    "speed_jumps",
                    "largest_jump",
                    "accel_steps",
                ],
                r[2:],
                strict=True,
            )
        )
        for r in stats_rows
        if r[0] == 10.0
    }
    summary["original_by_step"] = {
        str(r[0]): {"cycle_s": r[2], "peak_speed": r[3], "largest_jump": r[6]}
        for r in stats_rows
        if r[1] == ORIGINAL
    }
    leg = leg_trajectories(cell, "PICK", TARGET)
    plot_leg_profiles(
        leg,
        f"PICK to {TARGET}, timed three ways ({leg[ORIGINAL].duration:.1f} s)",
        ASSETS / "motion_profiles.png",
    )
    assert set(leg) == set(PROFILE_NAMES) and MIN_JERK in leg and TRAPEZOID in leg

    # 4. Safe height and step size sweep
    sweep = safe_z_sweep(cell, range(30, 261, 10), STEPS, TARGET, model)
    write_csv(
        RESULTS / "safe_height_sweep.csv",
        ["safe_z_mm", "step_mm", "cycle_s", "reachable", "clears_objects", "first_problem"],
        [
            [r.safe_z, r.step_mm, r.cycle_time_s, r.reachable, r.clears_objects, r.first_problem]
            for r in sweep
        ],
    )
    band = feasible_band(sweep)
    summary["feasible_safe_z_mm"] = band
    summary["seconds_per_10mm"] = {str(s): round(seconds_per_10mm(sweep, s), 2) for s in STEPS}
    plot_safe_z_sweep(sweep, cell.safe_z, cell.step_mm, ASSETS / "safe_height_sweep.png")

    # 5. Animation
    if not args.no_gif:
        animate_cycle(cell, TARGET, ASSETS / "demo.gif", ASSETS / "demo_still.png")

    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
