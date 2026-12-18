"""Inster option 3B (earlier, gentler approach): the long MPC's wanted distance while closing in on a slower lead plans with
COMFORT_BRAKE_CLOSE; steady following, faster / no lead and the danger zone are unchanged. Needs the compiled acados solver
(skipped otherwise, as test_following_distance.py). Design: inster-dev results/2026-12-17_long_vehicle_ahead/DESIGN.md.
Offline only; not validated on the car."""
from types import SimpleNamespace

import numpy as np
import pytest

lm = pytest.importorskip("openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc")
from openpilot.cereal import log  # noqa: E402

PERS = log.LongitudinalPersonality.aggressive
DT = 0.05
NOLEAD = SimpleNamespace(present=False, modelProb=0.0)


def lead(d, v, a=0.0):
  return SimpleNamespace(present=True, dRel=d, vLead=v, aLeadK=a, aLeadTau=1.5, modelProb=1.0)


def sim(v0, d0, vl0, T=40.0, k_close=None, second=None):
  """MPC on an ideal car (a = the plan's a one step ahead); lead at constant speed; second = (d0, v) of a leadTwo"""
  m = lm.LongitudinalMpc()
  if k_close is not None:
    m.k_close = k_close
  v, a, x, xl, vl = v0, 0.0, 0.0, d0, vl0
  x2 = second[0] if second else None
  out = []
  for i in range(int(T / DT)):
    m.set_weights(prev_accel_constraint=True, personality=PERS)
    m.set_cur_state(v, a)
    l2 = lead(x2 - x, second[1]) if second else NOLEAD
    m.update(SimpleNamespace(leadOne=lead(xl - x, vl) if xl is not None else NOLEAD, leadTwo=l2), personality=PERS)
    a_new = float(np.interp(DT, lm.T_IDXS, m.a_solution))
    out.append((i * DT, v, a_new, (xl - x) if xl is not None else np.nan, m.close_extra))
    a = a_new
    v = max(0.0, v + a * DT)
    x += v * DT
    if xl is not None:
      xl += vl * DT
    if second:
      x2 += second[1] * DT
  return np.array(out)


def test_param_dim_matches_generated_solver():
  lm.check_generated_param_dim()
  assert lm.PARAM_DIM == 12


def test_constants():
  assert lm.COMFORT_BRAKE == 2.5 and lm.STOP_DISTANCE == 6.0 and lm.LEAD_DANGER_FACTOR == 0.75
  assert lm.K_CLOSE == pytest.approx(1 / 3.6 - 1 / 5.0)
  assert lm.smoothstep(0.0) == 0.0 and lm.smoothstep(1.0) == 1.0 and lm.smoothstep(0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("v_kph", [30, 50, 80, 110])
def test_steady_following_unchanged(v_kph):
  v = v_kph / 3.6
  gap = 1.25 * v + 6.0
  a = sim(v, gap, v, T=20.0)
  b = sim(v, gap, v, T=20.0, k_close=0.0)
  assert abs(a[-1, 3] - b[-1, 3]) < 0.05
  assert abs(a[-1, 3] - gap) < 0.3


@pytest.mark.parametrize("v0,vl", [(80 / 3.6, 90 / 3.6), (30 / 3.6, 50 / 3.6), (5.0, 12.0)])
def test_faster_lead_identical(v0, vl):
  # while the lead is faster at the current instant the gain is 0 (review round 1, finding 3): bit-identical plan. Once the
  # car has caught up and overshoots the lead's speed, closing in starts again and the extra may act (small; listed in RESULT)
  a = sim(v0, 1.25 * v0 + 6.0, vl, T=15.0)
  b = sim(v0, 1.25 * v0 + 6.0, vl, T=15.0, k_close=0.0)
  n = int(np.argmax(b[:, 1] >= vl)) if np.any(b[:, 1] >= vl) else len(b)
  assert n > 10
  np.testing.assert_array_equal(a[:n, :4], b[:n, :4])
  assert np.all(a[:n, 4] == 0.0)
  assert np.abs(a[:, 2] - b[:, 2]).max() < 0.15


def test_no_lead_identical():
  a = sim(5.0, None, 0.0, T=15.0)
  b = sim(5.0, None, 0.0, T=15.0, k_close=0.0)
  np.testing.assert_array_equal(a[:, :3], b[:, :3])


@pytest.mark.parametrize("v_kph,vl_kph", [(50, 30), (50, 0), (80, 0), (80, 60)])
def test_closing_in_extra_is_calc(v_kph, vl_kph):
  v, vl = v_kph / 3.6, vl_kph / 3.6
  m = lm.LongitudinalMpc()
  m.set_weights(personality=PERS)
  m.set_cur_state(v, 0.0)
  m.update(SimpleNamespace(leadOne=lead(60.0, vl), leadTwo=NOLEAD), personality=PERS)  # nearer than the fake lead's obstacle
  assert m.close_extra == pytest.approx((v * v - vl * vl) * (1 / 3.6 - 1 / 5.0), rel=1e-6)


@pytest.mark.parametrize("v_kph,vl_kph,d0", [(50, 30, 90.0), (80, 60, 140.0), (50, 0, 120.0), (80, 0, 220.0)])
def test_earlier_and_gentler(v_kph, vl_kph, d0):
  a = sim(v_kph / 3.6, d0, vl_kph / 3.6)
  b = sim(v_kph / 3.6, d0, vl_kph / 3.6, k_close=0.0)
  ta = a[np.argmax(a[:, 2] < -0.25), 0]
  tb = b[np.argmax(b[:, 2] < -0.25), 0]
  assert ta < tb                         # braking starts earlier
  assert a[:, 2].min() > b[:, 2].min()   # and is gentler
  assert a[:, 3].min() >= b[:, 3].min() - 0.1


def test_danger_zone_unchanged():
  # obstacle already inside the danger zone: both brake at the limit
  a = sim(30 / 3.6, 15.0, 0.0, T=8.0)
  b = sim(30 / 3.6, 15.0, 0.0, T=8.0, k_close=0.0)
  assert a[:, 2].min() == pytest.approx(b[:, 2].min(), abs=0.01)
  assert abs(a[:, 3].min() - b[:, 3].min()) < 0.2


def test_two_leads_continuous():
  # review round 1, finding 2: a stationary leadTwo beyond a slower leadOne; sweep leadTwo's distance across the obstacle
  # crossover: the plan's first acceleration changes smoothly (no step from switching the lead used by the cost)
  v = 20.0
  acc = []
  for d2 in np.arange(70.0, 110.0, 0.5):
    m = lm.LongitudinalMpc()
    m.set_weights(personality=PERS)
    m.set_cur_state(v, 0.0)
    for _ in range(30):     # converge the warm start
      m.update(SimpleNamespace(leadOne=lead(40.0, 15.0), leadTwo=lead(d2, 0.0)), personality=PERS)
    acc.append(float(m.a_solution[1]))
  steps = np.abs(np.diff(acc))
  assert steps.max() < 0.05, steps.max()


def test_k_zero_no_extra():
  a = sim(50 / 3.6, 90.0, 30 / 3.6, k_close=0.0)
  assert np.all(a[:, 4] == 0.0)


def test_k_zero_matches_todays_solver():
  # review round 2, finding 1: the regenerated solver with k_close = 0 against a fixture recorded with today's solver
  # (openpilot 71bc931d3c, inster-dev results/2026-12-17_long_vehicle_ahead/scripts/gen_mpc_fixture.py)
  import json
  import os
  fx = json.load(open(os.path.join(os.path.dirname(__file__), "inster_long_mpc_today.json")))
  for name, c in fx["cases"].items():
    m = lm.LongitudinalMpc()
    m.k_close = 0.0
    v, a, x = c["v0"], 0.0, 0.0
    p1 = list(c["lead1"]) if c["lead1"] else None
    p2 = list(c["lead2"]) if c["lead2"] else None
    for i in range(int(c["T"] / DT)):
      m.set_weights(prev_accel_constraint=True, personality=PERS)
      m.set_cur_state(v, a)
      m.update(SimpleNamespace(leadOne=lead(p1[0] - x, p1[1]) if p1 else NOLEAD,
                               leadTwo=lead(p2[0] - x, p2[1]) if p2 else NOLEAD), personality=PERS)
      a = float(np.interp(DT, lm.T_IDXS, m.a_solution))
      assert abs(v - c["v"][i]) < 1e-6 and abs(a - c["a"][i]) < 1e-6, (name, i, a, c["a"][i])
      v = max(0.0, v + a * DT)
      x += v * DT
      for p in (p1, p2):
        if p:
          p[0] += p[1] * DT
