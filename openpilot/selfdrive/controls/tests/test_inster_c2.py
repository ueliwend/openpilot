"""C2 building blocks (selfdrive/controls/lib/inster_c2.py; task -40-, owner 18 Dec 2026: at least C2)."""
import numpy as np

from openpilot.selfdrive.controls.lib.inster_c2 import K_SMIN, c2_follow, smin

DT = 0.05


def test_smin_bounds():
  rng = np.random.default_rng(0)
  for a, b in rng.uniform(-3.0, 2.0, size=(20000, 2)):
    s = smin(a, b)
    assert s <= min(a, b)                                # never less braking than the exact minimum
    assert s >= min(a, b) - K_SMIN / 6.0 - 1e-12         # at most K_SMIN / 6 more
    if abs(a - b) >= K_SMIN:
      assert s == min(a, b)                              # exactly the minimum once the two are K_SMIN apart
    assert smin(a, b) == smin(b, a)


def test_smin_is_c2():
  # value, slope and curvature of f(x) = smin(x, 0) are continuous, incl. at 0 and +-K_SMIN; |f''| <= 1 / K_SMIN
  h = 1e-4
  xs = np.linspace(-2 * K_SMIN, 2 * K_SMIN, 4001)
  f = np.array([smin(x, 0.0) for x in xs])
  d1 = np.gradient(f, xs)
  d2 = np.gradient(d1, xs)
  assert np.abs(np.diff(d1)).max() < 2e-3
  assert np.abs(d2).max() <= 1.0 / K_SMIN + 0.05
  for x0 in (0.0, K_SMIN, -K_SMIN):
    l1 = (smin(x0, 0.0) - smin(x0 - h, 0.0)) / h
    r1 = (smin(x0 + h, 0.0) - smin(x0, 0.0)) / h
    assert abs(l1 - r1) < 1e-3


def test_follow_reaches_still_goal_without_passing_and_with_limited_snap():
  for goal, j_down, j_up, snap in ((-1.0, 0.8, 1.2, 2.0), (0.6, 0.8, 1.6, 2.0), (-0.3, 0.6, 0.6, 2.0), (-1.5, 1.5, 1.0, 8.0)):
    a, j = 0.0, 0.0
    js = [0.0]
    for _ in range(400):
      a_new, j = c2_follow(a, j, goal, j_down, j_up, snap, DT)
      assert (a_new - goal) * (0.0 - goal) >= -2e-3 * abs(goal)  # never passes the goal by more than discrete rounding (2e-3 m/s^2)
      a = a_new
      js.append(j)
    assert abs(a - goal) < 1e-3
    js = np.array(js)
    assert np.abs(np.diff(js)).max() <= snap * DT + 1e-9  # jerk never steps by more than snap * dt
    assert js.min() >= -j_down - 1e-9 and js.max() <= j_up + 1e-9


def test_follow_moving_goal_jerk_continuous():
  # a goal that turns sharply (a ramp that stops, then reverses): the jerk still changes at most snap * dt per step
  a, j, js = 0.0, 0.0, []
  for k in range(300):
    t = k * DT
    goal = -min(t, 1.0) if t < 6.0 else -1.0 + min(t - 6.0, 1.0)
    a, j = c2_follow(a, j, goal, 1.0, 1.0, 2.0, DT)
    js.append(j)
  assert np.abs(np.diff(js)).max() <= 2.0 * DT + 1e-9
