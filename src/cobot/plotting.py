"""Figures for the README: motion profiles, the safe-height sweep, and the 3D animation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from .analysis import MIN_JERK, ORIGINAL, TRAPEZOID, SweepRow, cycle_plan  # noqa: E402
from .arm import SimArm  # noqa: E402
from .config import Cell  # noqa: E402
from .task import Grip, Move  # noqa: E402
from .trajectory import Trajectory  # noqa: E402

# Validated categorical slots (blue, orange, aqua) and neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, AXIS, WASH = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
PROFILE_COLOURS = {ORIGINAL: BLUE, MIN_JERK: ORANGE, TRAPEZOID: AQUA}
PROFILE_LABELS = {
    ORIGINAL: "Original (fixed delay)",
    TRAPEZOID: "Trapezoid",
    MIN_JERK: "Minimum jerk",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _velocity(traj: Trajectory) -> np.ndarray:
    dt = traj.t[1] - traj.t[0]
    v = np.diff(traj.p, axis=0) / dt
    return np.vstack([v, v[-1:]])


def plot_leg_profiles(trajectories: dict[str, Trajectory], title: str, path: Path) -> None:
    """Vertical velocity and horizontal speed against time for one leg, per profile."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    order = [ORIGINAL, TRAPEZOID, MIN_JERK]
    for name in order:
        traj = trajectories[name]
        v = _velocity(traj)
        kwargs = {"color": PROFILE_COLOURS[name], "lw": 1.8, "solid_joinstyle": "round"}
        top.plot(traj.t, v[:, 2], label=PROFILE_LABELS[name], **kwargs)
        bottom.plot(traj.t, np.hypot(v[:, 0], v[:, 1]), **kwargs)

    # Direct labels beside each profile during the lift (the first segment), plus the legend.
    original = trajectories[ORIGINAL]
    vz_original = _velocity(original)[:, 2]
    lift_end = float(original.t[np.argmax(np.abs(vz_original) < 1e-6)])
    in_lift = original.t < lift_end
    anchors = {
        ORIGINAL: (lift_end, float(np.median(vz_original[in_lift])), (6, 0)),
    }
    for name in (TRAPEZOID, MIN_JERK):
        traj = trajectories[name]
        vz = _velocity(traj)[:, 2]
        window = traj.t < lift_end
        peak = float(vz[window].max())
        last_at_peak = traj.t[window][np.where(vz[window] >= peak - 1e-6)[0][-1]]
        anchors[name] = (float(last_at_peak), peak, (8, 6))
    for name, (x, y, offset) in anchors.items():
        top.annotate(
            PROFILE_LABELS[name],
            (x, y),
            xytext=offset,
            textcoords="offset points",
            color=INK,
            fontsize=9,
            va="center",
        )
    top.axhline(0, color=AXIS, lw=0.8)
    top.set_ylim(-235, 265)
    top.set_ylabel("Vertical velocity (mm/s)")
    top.set_title(title, loc="left", fontsize=12, pad=26)
    top.text(
        0,
        1.04,
        "Same path and same total time. The original changes speed instantly at "
        "every start, corner and stop.",
        transform=top.transAxes,
        color=INK_2,
        fontsize=9,
    )
    top.legend(loc="lower left", ncol=3, fontsize=9)
    bottom.set_ylabel("Horizontal speed (mm/s)")
    bottom.set_xlabel("Time (s)")
    bottom.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_safe_z_sweep(
    rows: Sequence[SweepRow], chosen_safe_z: float, chosen_step: float, path: Path
) -> None:
    """Cycle time against safe height for each step size, with the infeasible bands shaded."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    safe_zs = sorted({r.safe_z for r in rows})
    lo, hi = min(safe_zs), max(safe_zs)
    by_z = {z: next(r for r in rows if r.safe_z == z) for z in safe_zs}
    too_low = [z for z in safe_zs if not by_z[z].clears_objects]
    too_high = [z for z in safe_zs if not by_z[z].reachable]
    pad = 5.0
    if too_low:
        ax.axvspan(lo - pad, max(too_low) + pad, color=WASH, zorder=0, lw=0)
        ax.text(
            lo,
            0.97,
            "Clips the blocks",
            transform=ax.get_xaxis_transform(),
            color=INK_2,
            fontsize=9,
            va="top",
        )
    if too_high:
        ax.axvspan(min(too_high) - pad, hi + pad, color=WASH, zorder=0, lw=0)
        ax.text(
            min(too_high),
            0.03,
            "Out of reach",
            transform=ax.get_xaxis_transform(),
            color=INK_2,
            fontsize=9,
            va="bottom",
        )

    steps = sorted({r.step_mm for r in rows})
    colours = [BLUE, ORANGE, AQUA]  # the three validated slots; more would need facets
    if len(steps) > len(colours):
        raise ValueError("plot at most three step sizes")
    for colour, step in zip(colours[: len(steps)], steps, strict=True):
        pts = sorted((r.safe_z, r.cycle_time_s) for r in rows if r.step_mm == step)
        z = np.array([p[0] for p in pts])
        t = np.array([p[1] for p in pts])
        ax.plot(z, t, color=colour, lw=1.8, label=f"Step {step:g} mm", zorder=3)
        ax.annotate(
            f"Step {step:g} mm",
            (z[-1], t[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
        )

    chosen = next(r for r in rows if r.safe_z == chosen_safe_z and r.step_mm == chosen_step)
    ax.scatter(
        [chosen.safe_z],
        [chosen.cycle_time_s],
        s=40,
        color=colours[steps.index(chosen_step)],  # the dot takes its line's colour
        zorder=4,
        edgecolors="white",
        linewidths=1.5,
    )
    ax.annotate(
        f"Demo cell: {chosen.safe_z:g} mm, {chosen.cycle_time_s:.1f} s",
        (chosen.safe_z, chosen.cycle_time_s),
        xytext=(8, -14),
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )

    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Safe height of the gripper tip (mm above the table)")
    ax.set_ylabel("Cycle time (s)")
    ax.set_title(
        "What the safe height and step size cost per cycle", loc="left", fontsize=12, pad=24
    )
    ax.text(
        0,
        1.03,
        "One pick-and-place cycle in the demo cell, using the original "
        "fixed delays (0.1 s per waypoint, 2 s per grip)",
        transform=ax.transAxes,
        color=INK_2,
        fontsize=9,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.2, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- 3D


def _cube(centre: np.ndarray, size: Sequence[float]) -> list[np.ndarray]:
    cx, cy, cz = centre
    dx, dy, dz = (s / 2 for s in size)
    corners = np.array(
        [
            [cx + sx * dx, cy + sy * dy, cz + sz * dz]
            for sz in (-1, 1)
            for sy in (-1, 1)
            for sx in (-1, 1)
        ]
    )
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [corners[list(f)] for f in faces]


def _frames_for_cycle(cell: Cell, target: str, hold_frames: int) -> list[dict]:
    """Joint angles, tool position, gripper and block state for every animation frame."""
    arm = SimArm(cell)
    pick = cell.pose("PICK").xyz()
    block_height = max(cell.obstacle_height, 30.0)
    block_at = np.array([pick[0], pick[1], block_height / 2])
    carrying = False
    frames, path = [], [arm.position()]
    for step in cycle_plan(cell, target):
        if isinstance(step, Move):
            arm.move_to(step.tcp, step.yaw_deg)
            path.append(step.tcp.copy())
            if carrying:
                block_at = step.tcp.copy()
            frames.append(
                dict(
                    q=arm.q.copy(),
                    tcp=step.tcp.copy(),
                    closed=carrying,
                    block=block_at.copy(),
                    label=step.label,
                    path=list(path),
                )
            )
        elif isinstance(step, Grip):
            carrying = step.closed
            if not carrying:
                block_at = np.array([arm.tcp[0], arm.tcp[1], block_height / 2])
            for _ in range(hold_frames):
                frames.append(
                    dict(
                        q=arm.q.copy(),
                        tcp=arm.tcp.copy(),
                        closed=carrying,
                        block=block_at.copy(),
                        label=step.label,
                        path=list(path),
                    )
                )
    return frames


def animate_cycle(
    cell: Cell,
    target: str,
    path: Path,
    still_path: Path | None = None,
    fps: int = 12,
    hold_frames: int = 5,
) -> int:
    """Render one simulated cycle as a GIF. Returns the number of frames."""
    frames = _frames_for_cycle(cell, target, hold_frames)
    model = SimArm(cell).model
    fig = plt.figure(figsize=(6.4, 5.2))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.9), projection="3d")
    block_size = (30.0, 30.0, max(cell.obstacle_height, 30.0))

    def draw(i: int) -> None:
        f = frames[i]
        ax.cla()
        ax.set_axis_off()
        ax.set_xlim(-60, 320)
        ax.set_ylim(-230, 230)
        ax.set_zlim(0, 400)
        ax.set_box_aspect((380, 460, 400), zoom=1.45)
        ax.view_init(elev=22, azim=-58)
        for g in np.arange(-50, 321, 50):  # floor grid
            ax.plot([g, g], [-230, 230], [0, 0], color=GRID, lw=0.6)
        for g in np.arange(-200, 231, 50):
            ax.plot([-60, 320], [g, g], [0, 0], color=GRID, lw=0.6)
        theta = np.linspace(0, 2 * np.pi, 48)  # base keep-out cylinder
        r, h = cell.keepout_radius, cell.keepout_height
        for z in (0.0, h):
            ax.plot(
                r * np.cos(theta), r * np.sin(theta), np.full_like(theta, z), color=AXIS, lw=0.8
            )
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            ax.plot([r * np.cos(a)] * 2, [r * np.sin(a)] * 2, [0, h], color=AXIS, lw=0.6)
        for name in ("PICK", *cell.targets):
            p = cell.pose(name).xyz()
            ax.plot([p[0] - 20, p[0] + 20], [p[1], p[1]], [0, 0], color=INK_2, lw=1)
            ax.plot([p[0], p[0]], [p[1] - 20, p[1] + 20], [0, 0], color=INK_2, lw=1)
            ax.text(p[0] + 18, p[1] + 18, 0, name, color=INK_2, fontsize=9)
        trail = np.array(f["path"])
        ax.plot(trail[:, 0], trail[:, 1], trail[:, 2], color=ORANGE, lw=1.6)
        ax.add_collection3d(
            Poly3DCollection(
                _cube(f["block"], block_size),
                facecolor=AQUA,
                edgecolor="white",
                linewidths=0.6,
                alpha=0.95,
            )
        )
        links = model.link_points(f["q"])
        joints = model.joint_points(f["q"])
        ax.plot(
            links[:, 0],
            links[:, 1],
            links[:, 2],
            color=INK,
            lw=5,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        ax.scatter(joints[1:, 0], joints[1:, 1], joints[1:, 2], color=INK_2, s=14, depthshade=False)
        flange, tcp = joints[-1], f["tcp"]
        ax.plot([flange[0], tcp[0]], [flange[1], tcp[1]], [flange[2], tcp[2]], color=BLUE, lw=3)
        half = 15.0 if f["closed"] else 26.0
        ax.plot([tcp[0] - half, tcp[0] + half], [tcp[1]] * 2, [tcp[2]] * 2, color=BLUE, lw=3)
        for text in list(fig.texts):
            text.remove()
        fig.text(
            0.04,
            0.95,
            "Simulated myCobot 320: one pick-and-place cycle",
            fontsize=11,
            color=INK,
            va="top",
        )
        fig.text(0.04, 0.89, f["label"], fontsize=9, color=INK_2, va="top")

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps)
    anim.save(path, writer=PillowWriter(fps=fps))
    if still_path is not None:
        draw(int(len(frames) * 0.45))
        fig.savefig(still_path, dpi=150)
    plt.close(fig)
    return len(frames)
