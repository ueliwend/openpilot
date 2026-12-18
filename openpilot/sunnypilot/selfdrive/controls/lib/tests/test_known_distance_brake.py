"""Known-distance braking rule (Inster option 2A): physics with the car's 0.5 s delay, caps, jerk, ring speed law,
per-target latches, release. Offline only; not validated on the car."""
import random

import pytest

from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.controls.lib.known_distance_brake import KnownDistanceBrake, Target, KdSource, \
  A_PLAN, A_COMF, A_LATE, J_IN, J_LATE, J_OUT, J_FIN, SNAP, SNAP_LATE, A_HOLD_LOW, predict, required_decel, required_decel_fade, fade_distance

DT = 0.05
DELAY = 0.5
V_T = 20 * CV.KPH_TO_MS
EPS = 1e-6


def simulate(v0, d0, v_t=V_T, a_other=0.0, remove_at=None, a_cap=A_COMF, t_end=120.0, grade=0.0, noise=0.0, ring_s=60.0,
             caps=None):
  """car with a pure 0.5 s actuator delay and an optional constant push (grade, m/s^2) and speed noise;
  plan = min(other candidate, rule); runs until ring_s metres past the point or t_end.
  caps: optional function t -> a_cap (flicker test). -> dict of traces"""
  rng = random.Random(1)
  kd = KnownDistanceBrake(DELAY, DT)
  v, x, a_prev = v0, 0.0, a_other
  buf = [a_other] * int(round(DELAY / DT))
  tr = {"t": [], "v": [], "d": [], "a_plan": [], "late": []}
  t = 0.0
  while t < t_end:
    d = d0 - x
    if d < -ring_s:
      break
    present = remove_at is None or t < remove_at
    cap = caps(t) if caps else a_cap
    targets = [Target(v_t, d, KdSource.roundabout, key=("rb", 0), a_cap=cap, hold=d <= 0)] if present else []
    kd.update(targets, v + rng.gauss(0.0, noise), a_prev, a_other, True)
    a_plan = min(a_other, kd.a_out) if kd.has_candidate else a_other
    buf.append(a_plan)
    a_car = buf.pop(0) + grade
    for k, val in (("t", t), ("v", v), ("d", d), ("a_plan", a_plan), ("late", kd.late)):
      tr[k].append(val)
    v = max(0.0, v + a_car * DT)
    x += v * DT
    a_prev = a_plan
    t += DT
  return tr


def v_at_point(tr):
  for d, v in zip(tr["d"], tr["v"], strict=True):
    if d <= 0:
      return v
  raise AssertionError("never reached the point")


def jerks(tr):
  return [(b - a) / DT for a, b in zip(tr["a_plan"], tr["a_plan"][1:])]


@pytest.mark.parametrize("v_kph", [30, 40, 50, 60, 80, 100])
def test_reaches_target_at_the_line(v_kph):
  tr = simulate(v_kph * CV.KPH_TO_MS, 900.0)
  v_line = v_at_point(tr) * 3.6
  assert 18.5 <= v_line <= 21.5, v_line              # about 20 km/h AT the give-way line, with the 0.5 s delay
  assert min(tr["a_plan"]) >= -A_COMF - EPS          # normal case stays within 1.2
  j = jerks(tr)
  assert min(j) >= -J_IN - EPS and max(j) <= J_OUT + EPS


@pytest.mark.parametrize("v_kph", [50, 60, 80])
def test_braking_stays_near_a_plan(v_kph):
  """starts early and brakes as gently as the distance allows: the deceleration stays close to A_PLAN"""
  tr = simulate(v_kph * CV.KPH_TO_MS, 900.0)
  braking = [a for a, d in zip(tr["a_plan"], tr["d"], strict=True) if d > 5 and a < -0.05]
  assert min(braking) >= -(A_PLAN + 0.1)


def test_onset_distance_matches_calc():
  v0 = 60 * CV.KPH_TO_MS
  tr = simulate(v0, 900.0)
  i = next(k for k, a in enumerate(tr["a_plan"]) if a < -1e-3)
  d_on = tr["d"][i]
  d_calc = (v0 ** 2 - V_T ** 2) / (2 * A_PLAN) + v0 * (DELAY + A_PLAN / (2 * J_IN) + J_IN / (2 * SNAP))   # S-shaped ramp-in (C2)
  assert abs(d_on - d_calc) < v0 * 2 * DT + 2.0


def test_late_target_uses_late_cap_and_latch():
  v0 = 60 * CV.KPH_TO_MS
  d0 = (v0 ** 2 - V_T ** 2) / (2 * 1.4) + v0 * 1.0     # needs about 1.4 m/s^2: late
  tr = simulate(v0, d0)
  assert min(tr["a_plan"]) < -A_COMF                 # more than the normal cap ...
  assert min(tr["a_plan"]) >= -A_LATE - EPS          # ... never more than the late cap
  assert min(jerks(tr)) >= -J_LATE - EPS
  flips = sum(1 for a, b in zip(tr["late"], tr["late"][1:]) if a != b)
  assert flips <= 2                                  # latched: on once, off once at most


def test_unconfirmed_cap_is_respected_and_starts_early_enough():
  v0 = 60 * CV.KPH_TO_MS
  tr = simulate(v0, 900.0, a_cap=0.5)
  assert min(tr["a_plan"]) >= -0.5 - EPS
  assert v_at_point(tr) * 3.6 <= 21.5


def test_cap_flicker_is_smooth():
  """a cap that flips between 0.5 and 1.2 every second never makes a jerk step"""
  tr = simulate(60 * CV.KPH_TO_MS, 300.0, caps=lambda t: 0.5 if int(t) % 2 else A_COMF)
  j = jerks(tr)
  assert min(j) >= -J_LATE - EPS and max(j) <= J_OUT + EPS


@pytest.mark.parametrize("grade", [0.4, -0.4])
def test_ring_hold_no_swing(grade):
  """in the ring (past the point) one continuous speed law: a constant push gives a steady offset, no limit cycle"""
  tr = simulate(V_T, 0.0, grade=grade, ring_s=1e9, t_end=30.0)
  tail = tr["a_plan"][int(15 / DT):]
  assert max(tail) - min(tail) < 0.05                # settled, no swing
  v_tail = tr["v"][int(15 / DT):]
  assert max(v_tail) - min(v_tail) < 0.3


def test_ring_hold_with_speed_noise():
  tr = simulate(V_T, 0.0, noise=0.2, ring_s=1e9, t_end=30.0)
  j = jerks(tr)
  assert min(j) >= -J_LATE - EPS and max(j) <= J_OUT + EPS
  assert max(tr["v"][int(10 / DT):]) * 3.6 < 23.0


def test_arrival_above_target_in_ring():
  tr = simulate(35 * CV.KPH_TO_MS, 0.0, ring_s=1e9, t_end=20.0)
  assert min(tr["a_plan"]) >= -A_LATE - EPS
  assert tr["v"][-1] * 3.6 < 21.5


def test_release_is_jerk_limited():
  v0 = 60 * CV.KPH_TO_MS
  tr = simulate(v0, 900.0, a_other=0.3, remove_at=40.0, t_end=60.0)
  i = int(round(40.0 / DT))
  assert min(tr["a_plan"][:i]) < -0.3                 # was braking
  assert max(jerks(tr)[i - 1:]) <= J_OUT + EPS
  assert tr["a_plan"][-1] == pytest.approx(0.3)       # handed back to the other candidate


def test_start_from_planner_output_no_step():
  """the candidate starts at the planner's last output (accelerating): no step in the min()"""
  tr = simulate(60 * CV.KPH_TO_MS, 900.0, a_other=0.6)
  assert min(jerks(tr)) >= -J_IN - EPS


def test_lead_braking_at_switch_on_is_not_inherited():
  """review round 2 (B1): the rule switches on while a lead brakes hard (planner output -3.0); the lead is gone next cycle.
  The rule's output starts at its own want, not at the lead's braking, so the car is not held at -3 before the ring."""
  kd = KnownDistanceBrake(DELAY, DT)
  v, d = 40 * CV.KPH_TO_MS, 40.0
  t = [Target(V_T, d, KdSource.roundabout, key=("rb", 0))]
  kd.update(t, v, -3.0, -3.0, True)
  assert kd.has_candidate
  assert kd.a_out == pytest.approx(kd.a_want) and kd.a_out >= -A_LATE
  # closed loop: lead braking -3.0 until 1.2 s, the target appears at 1.0 s with 40 m left; afterwards others ask +0.5
  kd = KnownDistanceBrake(DELAY, DT)
  buf = [0.0] * int(round(DELAY / DT))
  v, x, a_prev, tt = 40 * CV.KPH_TO_MS, 0.0, 0.0, 0.0
  x_line, v_min = None, v
  while tt < 20.0:
    a_other = -3.0 if tt < 1.2 else 0.5
    if tt >= 1.0 and x_line is None:
      x_line = x + 40.0
    targets = [Target(V_T, x_line - x, KdSource.roundabout, key=("rb", 0), hold=x >= x_line)] if x_line is not None else []
    kd.update(targets, v, a_prev, a_other, True)
    a_prev = min(a_other, kd.a_out) if kd.has_candidate else a_other
    buf.append(a_prev)
    v = max(0.0, v + buf.pop(0) * DT)
    x += v * DT
    v_min = min(v_min, v)
    tt += DT
  assert v_min * 3.6 > 15.0      # 0 km/h (a stop before the ring) with the inherited start value


def test_each_target_own_cap():
  """an unconfirmed map point (cap 0.5) must not take the roundabout's 1.2 away: the lowest command wins"""
  kd = KnownDistanceBrake(DELAY, DT)
  v = 60 * CV.KPH_TO_MS
  rb = Target(V_T, 60.0, KdSource.roundabout, key=("rb", 0))
  mp = Target(6.0, 70.0, KdSource.mapCurve, key=("map", 1, 1), a_cap=0.5)
  for _ in range(60):
    kd.update([rb, mp], v, kd.a_out, 0.0, True)
  assert kd.source == KdSource.roundabout and kd.a_out < -0.5 - EPS
  assert kd.runner_up_source == KdSource.mapCurve


def test_no_candidate_far_away_and_when_disengaged():
  kd = KnownDistanceBrake(DELAY, DT)
  kd.update([Target(V_T, 2000.0, KdSource.roundabout, key=("rb", 0))], 15.0, 0.0, 0.0, True)
  assert not kd.has_candidate
  kd.update([Target(V_T, 50.0, KdSource.roundabout, key=("rb", 0))], 15.0, 0.0, 0.0, False)
  assert not kd.has_candidate


def test_hold_below_target_never_pushes_much():
  kd = KnownDistanceBrake(DELAY, DT)
  for _ in range(100):
    kd.update([Target(V_T, 0.0, KdSource.roundabout, key=("rb", 0), hold=True)], 2.0, kd.a_out, 1.0, True)
  assert 0.0 < kd.a_out <= 0.5 + 0.5 * (1 - 2.0 / V_T) + EPS   # the speed law's limit at 2 m/s (review round 1, S4)


def test_formulas():
  v, dd = predict(10.0, [-1.0] * 10, 0.05)
  assert v == pytest.approx(9.5) and dd == pytest.approx(sum((10.0 - 0.05 * k) * 0.05 for k in range(1, 11)))
  assert required_decel(10.0, 5.0, 37.5) == pytest.approx(1.0)


@pytest.mark.parametrize("dv_kph", [2, 5, 10])
def test_small_speed_difference_no_overbraking(dv_kph):
  v0 = 50 * CV.KPH_TO_MS
  vt = v0 - dv_kph * CV.KPH_TO_MS
  tr = simulate(v0, 400.0, v_t=vt)
  assert min(tr["a_plan"]) >= -A_COMF - EPS
  assert abs(v_at_point(tr) - vt) <= 1.5 * CV.KPH_TO_MS


# --- S-shaped finish (owner 17 Dec 20:56) ---
def test_fade_distance_falls_with_the_deceleration():
  """the bisection needs fade_distance to fall as the deceleration rises (up to the fade-only limit)"""
  for v in (8.0, 14.0, 22.0, 30.0):
    for v_t in (0.0, 5.5, 7.0):
      if v <= v_t:
        continue
      a_hi = (2.0 * J_FIN * (v - v_t)) ** 0.5
      ds = [fade_distance(a_hi * k / 200.0, v, v_t) for k in range(1, 201)]
      assert all(b < a for a, b in zip(ds, ds[1:]))


def test_fade_need_is_above_the_constant_need_and_ends_at_the_target():
  for v, d in ((14.0, 150.0), (22.0, 400.0), (8.0, 40.0)):
    a_f, a_c = required_decel_fade(v, V_T, d), required_decel(v, V_T, d)
    assert a_f > a_c                                   # the fade costs distance: a little more braking, started earlier
    assert fade_distance(a_f, v, V_T) == pytest.approx(d, rel=1e-6)
  # too near for the fade alone: the sharper constant need (at least the fade-only deceleration)
  assert required_decel_fade(14.0, V_T, 6.0) >= required_decel(14.0, V_T, 6.0)


@pytest.mark.parametrize("v_kph", [35, 50, 60, 80])
def test_braking_fades_out_at_the_point(v_kph):
  """S-curve: no step at the end; the deceleration is small when the target speed is reached; the arrival speed does not
  rise against the constant-deceleration rule (it starts earlier instead)"""
  tr = simulate(v_kph * CV.KPH_TO_MS, 900.0)
  v_line = v_at_point(tr) * 3.6
  assert 18.5 <= v_line <= 21.0, v_line
  i = next(k for k, d in enumerate(tr["d"]) if d <= 0)
  assert tr["a_plan"][i] >= -0.15                    # faded out by the line (was about -A_PLAN with a step after it)
  j = jerks(tr)
  # the fade before the line is gentle; only its last small step (|a| < 0.1, where the predicted speed reaches v_t) is quicker
  assert all(jk <= J_FIN + 0.2 for jk, a in zip(j[:i], tr["a_plan"][:i]) if a < -0.1)
  assert min(j) >= -J_IN - EPS and max(j) <= J_OUT + EPS


def test_fade_alone_does_not_make_a_target_late():
  """review round 1 (S1): a target whose constant need stays below A_COMF is not late, although the S-curve need is above it
  (30 -> 20 km/h at 19 m: constant 1.0, S-curve 1.67): braking capped at A_COMF, onset at J_IN"""
  assert required_decel_fade(30 / 3.6, V_T, 19.0) > A_COMF > required_decel(30 / 3.6, V_T, 19.0)
  # 40 km/h, target 60 m ahead: the rule before the S-curve was not late here (peak 0.96); now about 1.16, still not late
  tr = simulate(40 * CV.KPH_TO_MS, 60.0)
  assert not any(tr["late"]) and -A_COMF - EPS <= min(tr["a_plan"]) <= -1.0
  assert min(jerks(tr)) >= -J_IN - EPS


def test_late_target_keeps_the_strong_braking():
  """a target that appears too near for the gentle fade keeps the braking it needs (late cap, sharper end)"""
  tr = simulate(50 * CV.KPH_TO_MS, 60.0)
  assert min(tr["a_plan"]) <= -A_COMF
  assert v_at_point(tr) * 3.6 <= 30.0


@pytest.mark.parametrize("case", ["late", "flicker", "normal"])
def test_output_is_c2(case):
  """C2 (owner 18 Dec 00:36): while the rule's braking is applied, the jerk changes at most SNAP per second, also where the
  late latch ends (cap 1.5 -> 1.2), where the output reaches its cap and where the cap flips"""
  v0 = 60 * CV.KPH_TO_MS
  if case == "late":
    tr = simulate(v0, (v0 ** 2 - V_T ** 2) / (2 * 1.4) + v0 * 1.0)
    assert any(tr["late"]) and min(tr["a_plan"]) < -A_COMF
  elif case == "flicker":
    tr = simulate(v0, 300.0, caps=lambda t: 0.5 if int(t) % 2 else A_COMF)
  else:
    tr = simulate(v0, 900.0)
  a = tr["a_plan"]
  j = jerks(tr)
  steps = [abs(j[i + 1] - j[i]) for i in range(len(j) - 1) if max(a[i:i + 3]) < -1e-3]
  late = [abs(j[i + 1] - j[i]) for i in range(len(j) - 1) if max(a[i:i + 3]) < -1e-3 and any(tr["late"][i:i + 3])]
  normal = [abs(j[i + 1] - j[i]) for i in range(len(j) - 1) if max(a[i:i + 3]) < -1e-3 and not any(tr["late"][i:i + 3])]
  assert max(steps) <= SNAP_LATE * DT + 0.05, max(steps)        # late: the faster snap (review round 1, M1)
  assert not normal or max(normal) <= SNAP * DT + 1e-3, max(normal)
  if case != "late":
    assert not late


def test_slow_car_is_held_near_the_point_when_d_hold_is_set():
  """a car already below the target (e.g. the model braked early) is not accelerated past it towards the point once within
  d_hold: the speed law holds it (bench 18 Dec: a model asking +1.1 m/s^2 in the last 10 m); without d_hold nothing changes"""
  for d_hold, expect_active in ((60.0, True), (0.0, False)):
    kd = KnownDistanceBrake(DELAY, DT)
    v = 12.0 / 3.6
    for k in range(int(5.0 / DT)):                  # from 65 m: switched on near 60 m, then glides down from the plan's +1.0
      kd.update([Target(V_T, 65.0 - v * DT * k, KdSource.roundabout, key=("rb", 0), d_hold=d_hold)], v, 1.0, 1.0, True)
    assert kd.has_candidate == expect_active
    if expect_active:
      assert kd.a_out <= 0.5 + 0.5 * (1 - v / V_T) + EPS   # at most the speed law's limit at this speed (0.5 at V_T, 1.0 at 0)


def test_late_braking_reaches_the_late_cap_quickly():
  """review round 1, M1: a late target (60 km/h, about 1.4 m/s^2 needed) reaches the late cap within about 1.3 s of the start of
  braking (the smoothing's faster snap while late), and the speed at the point stays as with a pure jerk limit (within 1 km/h)"""
  v0 = 60 * CV.KPH_TO_MS
  tr = simulate(v0, (v0 ** 2 - V_T ** 2) / (2 * 1.4) + v0 * 1.0)
  i0 = next(k for k, a in enumerate(tr["a_plan"]) if a < -1e-3)
  i1 = next(k for k, a in enumerate(tr["a_plan"]) if a < -A_LATE + 0.02)
  assert (i1 - i0) * DT <= 1.3
  assert v_at_point(tr) * 3.6 <= V_T * 3.6 + 3.0


def test_launch_near_the_point_is_not_held_at_half_a_metre():
  """review round 1, S4: from standstill the speed law allows up to A_HOLD_LOW (1.0), at the target speed A_HOLD_MAX (0.5)"""
  kd = KnownDistanceBrake(DELAY, DT)
  for _ in range(int(4.0 / DT)):
    kd.update([Target(V_T, 40.0, KdSource.roundabout, key=("rb", 0), d_hold=60.0)], 0.0, 1.5, 1.5, True)
  assert kd.has_candidate and 0.85 <= kd.a_out <= A_HOLD_LOW + EPS   # (the predicted speed after the delay is a little above 0)
