"""Wall-clearing waypoints for the A7 `place` skill (pure numpy, CPU-testable).

Positions are FLANGE positions in the arm-base frame. The carried box hangs ``below_flange`` under the flange, so its centre is
``flange - [0, 0, below_flange]``. The plan is lift -> traverse at hover height -> vertical descent; each leg is executed as its own
``SkillArm.path_plan`` move (zero velocity at every waypoint). ``first_collision`` samples a path and reports the first box/wall overlap,
so a straight start->goal line that clips a bag wall is caught before it is run (handoff question Q3).
"""
from __future__ import annotations

import numpy as np


def hover_height(start_z: float, wall_top_z: float, box_half_z: float, below_flange: float, margin: float = 0.02) -> float:
    """Lowest flange z whose carried box bottom is ``margin`` above the wall top, never below the start height."""
    need = wall_top_z + margin + box_half_z + below_flange
    return float(max(start_z, need))


def waypoints(start, goal, wall_top_z: float, box_half_z: float, below_flange: float, margin: float = 0.02) -> list:
    """[start, lift, traverse, goal] flange positions; the goal is approached vertically from hover height."""
    s, g = np.asarray(start, float), np.asarray(goal, float)
    hz = hover_height(s[2], wall_top_z, box_half_z, below_flange, margin)
    hz = max(hz, g[2])
    return [s, np.array([s[0], s[1], hz]), np.array([g[0], g[1], hz]), g]


def _overlap(box_c, box_half, wall_c, wall_half, eps: float = 0.0) -> bool:
    return bool(np.all(np.abs(np.asarray(box_c) - np.asarray(wall_c)) < np.asarray(box_half) + np.asarray(wall_half) - eps))


def first_collision(path, walls, box_half, below_flange: float, n_per_leg: int = 100, eps: float = 1e-6):
    """First overlap of the carried box (AABB, half-extents ``box_half``) with any wall ``(centre, half)`` along the polyline.

    Returns ``None`` or ``(leg_index, t, wall_index)``. ``eps`` lets surface contact (touching, not penetrating) pass.
    """
    drop = np.array([0.0, 0.0, float(below_flange)])
    pts = [np.asarray(p, float) for p in path]
    for i in range(len(pts) - 1):
        for t in np.linspace(0.0, 1.0, n_per_leg):
            c = pts[i] + t * (pts[i + 1] - pts[i]) - drop
            for k, (wc, wh) in enumerate(walls):
                if _overlap(c, box_half, wc, wh, eps):
                    return (i, float(t), k)
    return None
