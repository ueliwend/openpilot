"""Inster: the cruise term brakes up to 1.0 m/s^2 for the set speed and Speed Limit Assist, with a gentle onset beyond
0.5 m/s^2 and a deceleration that fades to zero at the target speed (owner 17 Dec 2026 20:42 / 20:56). Up to 0.5 m/s^2
nothing changes. Needs the compiled longitudinal MPC (imports the planner). Offline only; not validated on the car."""
import random

import numpy as np

from opendbc.car.interfaces import ACCEL_MAX
from openpilot.selfdrive.controls.lib.longitudinal_planner import get_cruise_accel, cruise_accel_min, A_CRUISE_MIN, \
  A_CRUISE_MIN_SET, J_CRUISE_EXT, J_CRUISE_BP, J_CRUISE_VALS

DT = 0.05
DELAY = 0.5


def old_cruise_accel(v_cruise, v_ego, a_cruise_prev, dt):
  """the cruise term before the change (openpilot 71bc931d3c)"""
  target_accel = np.clip(v_cruise - v_ego, -0.5, ACCEL_MAX)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  return float(np.clip(target_accel, a_cruise_prev - j_cruise * dt, a_cruise_prev + j_cruise * dt))


def test_floor_from_the_set_speed_or_limit():
  assert cruise_accel_min(20.0, 20.3, False) == A_CRUISE_MIN                   # small error: today's floor
  assert cruise_accel_min(20.0, 21.0, False) == A_CRUISE_MIN + 0.5 * (-1.0 + 0.5)
  assert cruise_accel_min(20.0, 25.0, False) == A_CRUISE_MIN_SET == -1.0       # large error: the new floor
  assert cruise_accel_min(20.0, 25.0, True) == A_CRUISE_MIN                    # forced deceleration: unchanged
  assert cruise_accel_min(70.0, 25.0, False) == A_CRUISE_MIN                   # car below the set speed: today's floor


def test_curve_target_does_not_switch_the_floor():
  """review round 1 (S2): an SCC Vision / Map target below the set speed that comes and goes during a set-speed deceleration
  never makes the term brake less (no -1.0 / -0.5 / -1.0 switching)"""
  for with_curve in (False, True):
    v, a, buf, out = 100 / 3.6, 0.0, [0.0] * int(round(DELAY / DT)), []
    for k in range(int(30 / DT)):
      v_set = (100 if k * DT < 1.0 else 60) / 3.6
      curve = with_curve and (k * DT) % 2.0 < 1.0 and k * DT > 2.0
      v_target = min(v_set, 55 / 3.6) if curve else v_set
      a = get_cruise_accel(v_target, v, a, DT, cruise_accel_min(v_set, v, False))
      buf.append(a)
      v = max(0.0, v + buf.pop(0) * DT)
      out.append((v, a))
    braking = [x[1] for x in out[int(4 / DT):] if x[0] > 68 / 3.6]           # the fade begins ~5.4 km/h above 60
    assert braking and max(braking) <= A_CRUISE_MIN_SET + 0.01                 # held at -1.0 while far above 60


def test_identical_up_to_the_old_floor():
  """small corrections around the set speed: bit-identical wherever today's term stays at or above -0.5"""
  rng = random.Random(3)
  n = 0
  for _ in range(200000):
    v_ego = rng.uniform(0.0, 40.0)
    v_cruise = v_ego + rng.uniform(-3.0, 3.0)
    a_prev = rng.uniform(-0.5, 2.0)
    old = old_cruise_accel(v_cruise, v_ego, a_prev, DT)
    new = get_cruise_accel(v_cruise, v_ego, a_prev, DT, A_CRUISE_MIN_SET)
    if v_cruise - v_ego >= -0.5:
      assert new == old
      n += 1
    assert get_cruise_accel(v_cruise, v_ego, a_prev, DT) == old    # default floor (forced deceleration): unchanged everywhere
  assert n > 100000


def drop(v0_kph, v1_kph, a_min=None, t_end=40.0):
  """set speed lowered from v0 to v1 at t = 1 s; car = pure 0.5 s delay on the cruise term"""
  v, a = v0_kph / 3.6, 0.0
  buf = [0.0] * int(round(DELAY / DT))
  out = []
  for k in range(int(t_end / DT)):
    vc = (v0_kph if k * DT < 1.0 else v1_kph) / 3.6
    a = get_cruise_accel(vc, v, a, DT, cruise_accel_min(vc, v, False) if a_min is None else a_min)
    buf.append(a)
    v = max(0.0, v + buf.pop(0) * DT)
    out.append((k * DT, v, a))
  return out


def test_set_speed_drop_s_curve():
  for v0, v1 in ((80, 50), (100, 80), (60, 30)):
    tr = drop(v0, v1)
    a = [x[2] for x in tr]
    j = np.diff(a) / DT
    assert min(a) >= A_CRUISE_MIN_SET - 1e-9 and min(a) <= A_CRUISE_MIN_SET + 0.01   # reaches the new cap
    beyond = [jk for jk, ak in zip(j, a[:-1], strict=True) if ak <= A_CRUISE_MIN]
    assert min(beyond) >= -J_CRUISE_EXT - 1e-9                                         # gentle onset beyond 0.5
    assert max(j) <= 0.75                     # gentle fade, no step (0.5 by the law; up to ~0.7 with the 0.5 s car delay)
    assert abs(tr[-1][1] * 3.6 - v1) < 0.5                                              # arrives at the new set speed
    assert min(x[1] for x in tr) * 3.6 > v1 - 0.3                                       # small undershoot
    # faster than today
    t_new = next(x[0] for x in tr if x[1] * 3.6 <= v1 + 1.0)
    t_old = next(x[0] for x in drop(v0, v1, A_CRUISE_MIN, 80.0) if x[1] * 3.6 <= v1 + 1.0)
    assert t_new < 0.7 * t_old
