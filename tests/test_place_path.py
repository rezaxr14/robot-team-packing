import numpy as np

from rtp.control.place_path import first_collision, hover_height, waypoints

BOX_HALF = (0.025, 0.025, 0.025)
BELOW = 0.10                       # box centre 10 cm under the flange
WALL_TOP = 0.06


def _bag():
    """Outer walls and one divider of a 24 x 8 cm bag, walls 6 cm tall (centre z = 0.03)."""
    wh = 0.03
    cx, cy = 0.0, 0.0
    return [
        (np.array([cx, cy - 0.04, wh]), np.array([0.12, 0.003, wh])),     # -y wall
        (np.array([cx, cy + 0.04, wh]), np.array([0.12, 0.003, wh])),     # +y wall
        (np.array([cx - 0.12, cy, wh]), np.array([0.003, 0.04, wh])),     # -x wall
        (np.array([cx + 0.12, cy, wh]), np.array([0.003, 0.04, wh])),     # +x wall
        (np.array([cx, cy, wh]), np.array([0.003, 0.04, wh])),            # divider at x = 0
    ]


def test_hover_height_clears_wall_and_never_drops_below_start():
    h = hover_height(0.30, WALL_TOP, 0.025, BELOW, 0.02)
    assert h >= WALL_TOP + 0.02 + 0.025 + BELOW - 1e-12 and h == 0.30   # start already high enough
    assert hover_height(0.10, WALL_TOP, 0.025, BELOW, 0.02) > 0.10


def test_straight_line_across_the_divider_collides_but_waypoints_do_not():
    walls = _bag()
    start = np.array([-0.20, 0.0, 0.17])                                # outside the bag, box bottom 0.145 - ... low
    goal = np.array([0.06, 0.0, 0.14])                                  # compartment_1, box centre 4 cm above floor
    straight = [start, goal]
    assert first_collision(straight, walls, BOX_HALF, BELOW) is not None
    wp = waypoints(start, goal, WALL_TOP, 0.025, BELOW, 0.02)
    assert len(wp) == 4 and np.allclose(wp[-1], goal)
    assert first_collision(wp, walls, BOX_HALF, BELOW) is None


def test_final_leg_is_vertical_and_hover_is_above_goal():
    start = np.array([-0.20, 0.0, 0.17]); goal = np.array([0.06, 0.0, 0.14])
    wp = waypoints(start, goal, WALL_TOP, 0.025, BELOW, 0.02)
    assert np.allclose(wp[2][:2], goal[:2]) and wp[2][2] >= goal[2]
    assert np.allclose(wp[1][:2], start[:2])


def test_descent_off_centre_into_a_wall_is_caught():
    walls = _bag()
    start = np.array([-0.20, 0.0, 0.17]); goal = np.array([0.003, 0.0, 0.14])     # on the divider
    wp = waypoints(start, goal, WALL_TOP, 0.025, BELOW, 0.02)
    hit = first_collision(wp, walls, BOX_HALF, BELOW)
    assert hit is not None and hit[0] == 2                              # the descent leg
