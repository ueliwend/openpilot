"""The cruise term in its C2 form (get_cruise_accel_c2; task -40-): same goal and jerk bounds as push 1's 1b term, jerk changing
at most SNAP_CRUISE_URGENT per second (SNAP_CRUISE toward release), never later at the new speed by more than the S-curve's build-up."""
import numpy as np

from opendbc.car.interfaces import ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.inster_c2 import SNAP_CRUISE_URGENT
from openpilot.selfdrive.controls.lib.longitudinal_planner import get_cruise_accel, get_cruise_accel_c2, cruise_accel_min, \
  A_CRUISE_MIN_SET

DT = 0.05


def run(v0_kph, v1_kph, c2, t_end=60.0):
  """ideal car (v' = a, one cycle delay) after the set speed steps v0 -> v1 at t = 0"""
  v, a, j, g = v0_kph * CV.KPH_TO_MS, 0.0, 0.0, None
  vc = v1_kph * CV.KPH_TO_MS
  out = []
  for _ in range(int(t_end / DT)):
    a_min = cruise_accel_min(vc, v, False)
    if c2:
      a, j, g = get_cruise_accel_c2(vc, v, a, j, DT, a_min, g)
    else:
      a = get_cruise_accel(vc, v, a, DT, a_min)
    out.append((v, a))
    v = max(0.0, v + a * DT)
  return np.array(out)


def t_reach(tr, v1_kph):
  return DT * int(np.argmax(tr[:, 0] <= (v1_kph + 1.0) * CV.KPH_TO_MS))


def test_set_speed_steps_are_c2_and_not_later():
  for v0, v1 in ((50, 30), (80, 60), (100, 70), (120, 80), (30, 50), (80, 100)):
    old, new = run(v0, v1, False), run(v0, v1, True)
    j = np.diff(new[:, 1]) / DT
    assert np.abs(np.diff(j)).max() <= SNAP_CRUISE_URGENT * DT + 1e-9    # no jerk step
    assert np.abs(j).max() <= 1.6 + SNAP_CRUISE_URGENT * DT                   # inside today's jerk bounds (+ one snap step)
    assert new[:, 1].min() >= A_CRUISE_MIN_SET - 2e-3                    # never beyond the 1b floor (but discrete rounding)
    assert np.abs(np.diff(np.diff(old[:, 1]) / DT)).max() > 0.3            # the old term steps its jerk (what this removes)
    if v1 < v0:
      assert new[1, 1] < 0.0                                             # braking starts in the same cycle as before
      assert t_reach(new, v1) <= t_reach(old, v1) + 0.5                  # at the new speed at most 0.5 s later
      assert new[:, 0].min() >= v1 * CV.KPH_TO_MS - 0.5 * CV.KPH_TO_MS   # undershoot below the new set speed < 0.5 km/h


def test_after_forced_deceleration_floor_kept():
  # the planner runs today's term during a forced deceleration and restarts the C2 term from its value with jerk 0 (review
  # round 3, B-1): leaving mid-ramp at low speed must not carry the term past its floor
  for v in (2.0, 10.0, 25.0):
    for n_force in (2, 6, 12):
      a = 0.0
      for _ in range(n_force):
        a = get_cruise_accel(0.0, v, a, DT, -0.5)        # forced deceleration: v_cruise 0, today's floor
      j, g = 0.0, None
      for _ in range(200):
        a, j, g = get_cruise_accel_c2(v - 0.2, v, a, j, DT, cruise_accel_min(v - 0.2, v, False), g)
        assert a >= -0.5 - 2e-3


def test_ramp_goal_rounds_into_floor_and_cap():
  # a target speed that moves away steadily (an SCC Vision / Map target; review round 1, B1): the goal's rate is fed forward, but
  # the term rounds into the floor (-0.5 here) and the cap (ACCEL_MAX) instead of being carried past them
  for slope, bound in ((-1.0, -0.5), (-3.0, -0.5), (3.0, ACCEL_MAX)):
    v, a, j, g = 20.0, 0.0, 0.0, None
    out = []
    for k in range(400):
      a, j, g = get_cruise_accel_c2(20.0 + slope * k * DT, v, a, j, DT, -0.5, g)
      out.append((a, j))
    out = np.array(out)
    if bound < 0:
      assert out[:, 0].min() >= bound - 2e-3
    else:
      assert out[:, 0].max() <= bound + 2e-3
    assert np.abs(np.diff(out[:, 1])).max() <= SNAP_CRUISE_URGENT * DT + 1e-9
