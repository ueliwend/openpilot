"""Inster option 3C, first step (standstill gap 3 m behind a confirmed vehicle): stop_gap.py logic, and the long MPC with it
(the MPC part needs the compiled acados solver and is skipped without it, as test_following_distance.py).
Design: inster-dev results/2026-12-18_long_standstill_gap/DESIGN.md. Offline only; not validated on the car."""
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib import stop_gap as sg

DT = 0.05
KPH = 1 / 3.6
STOP_DISTANCE = 6.0


def lead(radar=True, present=True, prob=1.0, d=3.0, vl=0.0):
  return SimpleNamespace(present=present, radar=radar, modelProb=prob, dRel=d, vLead=vl)


V_SLOW = 0.5   # m/s: moving (above STOP_GAP_V_STILL), full target 2.73 m


def run(s, n, v=V_SLOW, radar=True, present=True, prob=1.0, d=3.0, vl=0.0, x_obs=None, desired=STOP_DISTANCE):
  out = []
  for _ in range(n):
    out.append(s.update(lead(radar, present, prob, d, vl), v, d if x_obs is None else x_obs, desired, STOP_DISTANCE))
  return np.array(out)


def test_target():
  assert sg.stop_gap_shift_target(0.0, STOP_DISTANCE) == pytest.approx(3.0)
  assert sg.stop_gap_shift_target(10 * KPH, STOP_DISTANCE) == pytest.approx(1.5)
  assert sg.stop_gap_shift_target(20 * KPH, STOP_DISTANCE) == 0.0
  assert sg.stop_gap_shift_target(80 * KPH, STOP_DISTANCE) == 0.0
  assert sg.STOP_GAP_LOW == 3.0


def test_confirmed_lead_ramps_to_target():
  s = sg.StopGapShift(DT)
  out = run(s, 100)
  assert np.all(np.diff(out) <= sg.STOP_GAP_RATE_UP * DT + 1e-9)
  assert out[-1] == pytest.approx(sg.stop_gap_shift_target(V_SLOW, STOP_DISTANCE))
  assert out[round(1.0 / DT) - 1] == pytest.approx(1.0)


def test_standstill_no_growth_and_no_ask_to_roll_on():
  s = sg.StopGapShift(DT)
  assert np.all(run(s, 50, v=0.0, d=3.0) == 0.0)                   # no growth while standing
  s = sg.StopGapShift(DT)
  run(s, 100, d=3.0)                                                 # 2.73 m while rolling up to the lead
  assert np.all(run(s, 50, v=0.0, d=3.0) == pytest.approx(2.73, abs=0.01))   # a stop at the target keeps it
  s = sg.StopGapShift(DT)
  run(s, 100, d=5.0)                                                 # e.g. the model stopped the car at 5 m
  out = run(s, 100, v=0.0, d=5.0)
  assert out[-1] == pytest.approx(STOP_DISTANCE + sg.STOP_GAP_STAND_MARGIN - 5.0)   # wanted 4.7 m: nothing to roll on for
  assert np.all(np.diff(out) >= -sg.STOP_GAP_RATE_DOWN * DT - 1e-9)
  s = sg.StopGapShift(DT)
  run(s, 100, d=5.0)
  kept = run(s, 20, v=0.0, d=5.0, vl=1.0)[-1]                        # the lead drives off: not taken back for this
  assert kept == pytest.approx(2.73, abs=0.01)


def test_camera_only_and_unmatched_radar_get_no_shift():
  assert np.all(run(sg.StopGapShift(DT), 200, radar=False) == 0.0)
  assert np.all(run(sg.StopGapShift(DT), 200, radar=True, prob=0.0) == 0.0)   # radard's low-speed radar-only pick
  assert np.all(run(sg.StopGapShift(DT), 200, radar=True, prob=0.5) == 0.0)


def test_above_20kph_no_shift():
  s = sg.StopGapShift(DT)
  assert np.all(run(s, 100, v=20 * KPH) == 0.0)
  assert np.all(run(s, 100, v=50 * KPH) == 0.0)


def test_camera_phase_falls_and_memory_takes_off_the_excess():
  s = sg.StopGapShift(DT)
  full = run(s, 100, d=4.0)[-1]
  # camera at the radar distance carried forward (lead still): only the fall
  out = run(s, round(0.6 / DT), radar=False, d=4.0 - V_SLOW * 0.6)
  assert s.shift == pytest.approx(full - sg.STOP_GAP_RATE_DOWN_UNCONFIRMED * 0.6)
  assert np.all(np.diff(np.concatenate([[full], out])) >= -sg.STOP_GAP_RATE_DOWN_UNCONFIRMED * DT - 1e-9)
  s = sg.StopGapShift(DT)
  run(s, 100, d=4.0)
  # camera reads 2 m farther than the radar distance carried forward: the excess comes off at once, also below 0
  o = run(s, 1, radar=False, d=4.0 + 2.0)[-1]
  assert o == pytest.approx(s.shift - 2.0 - V_SLOW * DT, abs=1e-6)
  o = run(s, 1, radar=False, d=4.0 + 5.0)[-1]
  assert o == pytest.approx(s.shift - 5.0 - 2 * V_SLOW * DT, abs=1e-6) and o < 0.0
  # a reading 8 m beyond (the camera's tail, review round 3 R3-1): still held at the radar distance
  o = run(s, 1, radar=False, d=4.0 + 8.0)[-1]
  assert o == pytest.approx(s.shift - 8.0 - 3 * V_SLOW * DT, abs=1e-6)


def test_no_memory_for_a_moving_lead():
  # following a lead at 8 km/h that leaves; the next object is camera-only: no phantom obstacle (review round 2, finding 1)
  s = sg.StopGapShift(DT)
  run(s, 100, v=8 * KPH, d=6.0, vl=8 * KPH)
  out = run(s, 40, v=8 * KPH, radar=False, d=9.0, vl=8 * KPH)
  assert np.all(out >= 0.0)


def test_radar_hold_of_a_still_near_lead():
  # review rounds 3-6: the lost lead is taken as standing at its radar distance (minus own travel); only radar evidence releases it
  s = sg.StopGapShift(DT)
  run(s, 100, d=5.0)
  out = run(s, 80, radar=False, d=8.0)
  assert out[-1] == pytest.approx(-(8.0 - (5.0 - V_SLOW * 80 * DT)), abs=1e-6)
  assert np.all(out < 0.0)
  # no camera reading releases it, however far (another object the radar does not see keeps it: stated as a warning)
  assert run(s, 1, radar=False, d=30.0)[-1] < -20.0 and s.held
  # a radar sample more than 2 m beyond that is still: another vehicle of a queue (review round 7): held, not released
  d_held = s.d_radar
  assert run(s, 1, radar=True, prob=0.0, d=d_held + 4.0)[-1] < 0.0 and s.held
  assert run(s, 1, radar=True, prob=1.0, d=d_held + 4.0)[-1] < 0.0 and s.held     # also when radard matches it to the camera
  # a radar sample more than 2 m beyond that moves away: released, used as today
  d_held = s.d_radar
  assert run(s, 1, radar=True, prob=0.0, d=d_held + sg.STOP_GAP_HOLD_RELEASE_RADAR + 0.5, vl=1.0)[-1] == pytest.approx(s.shift)
  assert not s.held and s.d_radar is None
  # a nearer radar-only sample tightens the hold
  s = sg.StopGapShift(DT)
  run(s, 100, v=0.0, d=5.0)
  run(s, 5, v=0.0, radar=False, d=8.0)
  run(s, 1, v=0.0, radar=True, prob=0.0, d=4.0)
  assert s.held and s.d_radar == pytest.approx(4.0)
  assert run(s, 1, v=0.0, radar=False, d=8.0)[-1] == pytest.approx(s.shift - 4.0)
  # a confirmed sample of the same vehicle ends it; a farther one only when it moves away
  assert run(s, 1, v=0.0, d=20.0)[-1] < 0.0 and s.held
  assert run(s, 1, v=0.0, d=4.5)[-1] == 0.0 and not s.held
  # the bound does not walk away with a lead that crept and then stopped (round 4, finding 1): own travel only
  s = sg.StopGapShift(DT)
  run(s, 100, v=0.0, d=4.0, vl=0.7)
  out = run(s, 400, v=0.0, radar=False, d=4.0 + 6.5, vl=0.0)
  assert np.all(out <= -6.5 + 1e-9)


def test_radar_hold_ends_when_the_car_reaches_the_held_position():
  # the driver drives on with the gas past a held (phantom) position: no obstacle at or behind the car afterwards
  s = sg.StopGapShift(DT)
  run(s, 100, v=0.0, d=3.0)
  run(s, 20, v=0.0, radar=False, d=12.0)
  assert s.held
  out = run(s, 40, v=2.0, radar=False, d=12.0)           # 4 m driven in 2 s
  assert not s.held and out[-1] >= 0.0


def test_radar_hold_survives_camera_noise_for_10_minutes():
  # review round 6, R6-1: camera distance (mean +1.5 m, std 2.4 m) and speed (std 0.74 m/s) errors, shared and persisting
  # 0.5-2 s, around a still lead 3 m ahead: the hold stays for 10 minutes, the offset never lets the car past the radar distance
  rng = np.random.default_rng(6)
  s = sg.StopGapShift(DT)
  run(s, 100, v=0.0, d=3.0)
  k, n = 0, int(600.0 / DT)
  while k < n:
    m = int(rng.uniform(0.5, 2.0) / DT)
    z = rng.normal()
    dc, vc = 3.0 + 1.5 + 2.4 * z, 0.74 * z
    for _ in range(min(m, n - k)):
      o = s.update(lead(False, True, 1.0, dc, vc), 0.0, dc, STOP_DISTANCE, STOP_DISTANCE)
      assert s.held and dc + o <= 3.0 + s.shift + 1e-9
    k += m


def test_lead_gone_resets():
  s = sg.StopGapShift(DT)
  run(s, 100)
  assert run(s, 1, present=False)[-1] == 0.0
  assert s.update(None, 0.0, 3.0, 6.0, STOP_DISTANCE) == 0.0
  assert run(s, 1)[-1] == pytest.approx(sg.STOP_GAP_RATE_UP * DT)   # a new lead starts again from 0


def test_cut_in_restarts_at_zero():
  s = sg.StopGapShift(DT)
  run(s, 100, d=8.0)
  assert s.shift > 2.0
  o = run(s, 1, d=8.0 - sg.STOP_GAP_NEW_LEAD_STEP - 0.1)[-1]      # a nearer confirmed vehicle in the slot
  assert o == pytest.approx(sg.STOP_GAP_RATE_UP * DT)
  s2 = sg.StopGapShift(DT)
  run(s2, 100, d=8.0)
  kept = s2.shift
  assert run(s2, 1, d=8.0 - 1.0)[-1] == pytest.approx(kept)        # a smaller step keeps it
  s3 = sg.StopGapShift(DT)
  run(s3, 100, d=8.0)
  kept = s3.shift
  o = run(s3, 1, radar=False, d=5.0)[-1]                             # a nearer camera reading: no reset, only the fall
  assert s3.shift == pytest.approx(kept - sg.STOP_GAP_RATE_DOWN_UNCONFIRMED * DT)


def test_behind_plan_no_growth_and_no_take_back():
  s = sg.StopGapShift(DT)
  assert np.all(run(s, 100, v=10 * KPH, d=10.0, x_obs=10.0, desired=10.0 + sg.STOP_GAP_GROW_TOL + 0.5) == 0.0)
  run(s, 20, d=6.0, desired=6.0)
  kept = s.shift
  assert kept == pytest.approx(1.0)
  out = run(s, 50, d=6.0, x_obs=0.0, desired=6.0)
  assert np.all(out == pytest.approx(kept))
  out = run(s, 5, d=6.0, x_obs=6.0 - kept - sg.STOP_GAP_GROW_TOL + 0.01, desired=6.0)
  assert out[-1] > kept


def test_speed_rise_takes_shift_back_at_rate():
  s = sg.StopGapShift(DT)
  run(s, 100)
  out = run(s, 100, v=30 * KPH)
  assert np.all(np.diff(out) >= -sg.STOP_GAP_RATE_DOWN * DT - 1e-9)
  assert out[-1] == pytest.approx(0.0, abs=1e-9)


def test_near_radar_loss_ends_the_shift_for_that_lead():
  # a flip (0.6 s) does not latch; a loss of the slow, near lead for more than 1 s does, until the lead changes or 20 km/h
  s = sg.StopGapShift(DT)
  run(s, 100, d=4.0)
  run(s, round(0.6 / DT), radar=False, d=4.0)
  assert not s.near_loss
  assert run(s, 100, d=4.0)[-1] == pytest.approx(2.73, abs=0.01)
  run(s, round(1.5 / DT), radar=False, d=4.0)
  assert s.near_loss
  out = run(s, 100, d=4.0)
  assert out[-1] == 0.0
  run(s, 1, v=25 * KPH, d=20.0)
  assert not s.near_loss
  s = sg.StopGapShift(DT)
  run(s, 100, v=8 * KPH, d=6.0, vl=8 * KPH)                      # a moving lead: no latch
  run(s, 40, v=8 * KPH, radar=False, d=6.0, vl=8 * KPH)
  assert not s.near_loss


# ---------------------------------------------------------------- with the long MPC (compiled solver needed)
def _lm():
  return pytest.importorskip("openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc")


def mlead(d, v, radar):
  return SimpleNamespace(present=True, dRel=d, vLead=v, aLeadK=0.0, aLeadTau=1.5, modelProb=1.0, radar=radar)


def sim(v0, d0, vl, radar=True, T=45.0, second=None):
  """MPC on an ideal car (a = the plan's a one step ahead); lead at constant speed vl from d0"""
  lm = _lm()
  from openpilot.cereal import log
  pers = log.LongitudinalPersonality.aggressive
  nolead = SimpleNamespace(present=False, modelProb=0.0, radar=False)
  m = lm.LongitudinalMpc()
  v, a, x, xl = v0, 0.0, 0.0, d0
  out = []
  for i in range(int(T / DT)):
    m.set_weights(prev_accel_constraint=True, personality=pers)
    m.set_cur_state(v, a)
    m.update(SimpleNamespace(leadOne=mlead(xl - x, vl, radar), leadTwo=nolead), personality=pers)
    a = float(np.interp(DT, lm.T_IDXS, m.a_solution))
    out.append((i * DT, v, a, xl - x, m.stop_gap_shift[0], m.crash_cnt))
    v = max(0.0, v + a * DT)
    x += v * DT
    xl += vl * DT
  return np.array(out)


@pytest.mark.parametrize("v_kph", [20, 50, 80])
def test_mpc_stops_3m_behind_radar_lead_6m_behind_camera_lead(v_kph):
  d0 = {20: 60.0, 50: 160.0, 80: 260.0}[v_kph]
  r = sim(v_kph * KPH, d0, 0.0, radar=True)
  c = sim(v_kph * KPH, d0, 0.0, radar=False)
  assert r[-1, 1] < 0.05 and c[-1, 1] < 0.05
  assert abs(r[-1, 3] - 3.0) < 0.5
  assert abs(c[-1, 3] - 6.0) < 0.5
  # the shift stops growing below STOP_GAP_V_STILL (2.84 m there), the stop itself ends near 3 m
  assert 2.8 < r[-1, 4] <= 3.0 and np.all(c[:, 4] == 0.0)
  assert np.all(r[:, 5] == 0) and np.all(c[:, 5] == 0)          # no FCW count in either


@pytest.mark.parametrize("v_kph", [30, 50, 80])
def test_mpc_following_above_20kph_identical(v_kph):
  v = v_kph * KPH
  gap = 1.25 * v + 6.0
  r = sim(v, gap, v, radar=True, T=15.0)
  c = sim(v, gap, v, radar=False, T=15.0)
  assert np.array_equal(r[:, :4], c[:, :4])                   # bit-identical: no shift at or above 20 km/h
  assert np.all(r[:, 4] == 0.0)


def test_mpc_slow_following_gap_shrinks_continuously():
  # following at 10 km/h: wanted distance 1.5 m smaller than today (half the shift), reached without a step
  v = 10 * KPH
  r = sim(v, 1.25 * v + 6.0, v, radar=True, T=30.0)
  c = sim(v, 1.25 * v + 6.0, v, radar=False, T=30.0)
  assert r[-1, 3] - c[-1, 3] == pytest.approx(-1.5, abs=0.3)
  assert np.max(np.abs(np.diff(r[:, 2]))) < 0.1                # no step in the planned acceleration


@pytest.mark.parametrize("gap", [4.5, 5.0, 6.0, 7.0])
def test_mpc_after_a_stop_farther_than_3m_does_not_ask_to_roll_on(gap):
  # review round 2, finding 2: the model stopped the car at 4.5-7 m with the shift built up on the approach; once stopped the
  # shift is taken back, and the MPC's request at the planner's action time (0.55 s) stays below the start threshold 0.1 m/s^2
  lm = _lm()
  from openpilot.cereal import log
  from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan
  from openpilot.selfdrive.modeld.constants import ModelConstants
  pers = log.LongitudinalPersonality.aggressive
  nolead = SimpleNamespace(present=False, modelProb=0.0, radar=False)
  m = lm.LongitudinalMpc()
  t_ctrl = ModelConstants.T_IDXS[:CONTROL_N]
  for i in range(int(8.0 / DT)):
    v = 0.5 if i < int(4.0 / DT) else 0.0       # rolling (shift grows to 2.7 m), then stopped
    m.set_weights(prev_accel_constraint=v > 0, personality=pers)
    m.set_cur_state(v, 0.0)
    m.update(SimpleNamespace(leadOne=mlead(gap, 0.0, True), leadTwo=nolead), personality=pers)
  assert m.stop_gap_shift[0] == pytest.approx(max(0.0, lm.STOP_DISTANCE + 0.3 - gap), abs=0.05)
  vt = np.interp(t_ctrl, lm.T_IDXS, m.v_solution)
  at = np.interp(t_ctrl, lm.T_IDXS, m.a_solution)
  assert get_accel_from_plan(vt, at, t_ctrl, action_t=0.55) < 0.1


def test_mpc_held_lead_is_standing_despite_camera_speed():
  # review round 5, R5-1: while held, the MPC takes the lead as standing; a camera speed of +1 m/s with the reading 6.5 m too far
  # does not make the car start (request at 0.55 s < 0.1 m/s^2)
  lm = _lm()
  from openpilot.cereal import log
  from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan
  from openpilot.selfdrive.modeld.constants import ModelConstants
  pers = log.LongitudinalPersonality.aggressive
  nolead = SimpleNamespace(present=False, modelProb=0.0, radar=False)
  m = lm.LongitudinalMpc()
  t_ctrl = ModelConstants.T_IDXS[:CONTROL_N]
  for i in range(int(20.0 / DT)):
    v = 0.5 if i < int(4.0 / DT) else 0.0
    confirmed = i < int(8.0 / DT)
    ld = mlead(3.0, 0.0, True) if confirmed else SimpleNamespace(present=True, dRel=3.0 + 6.5, vLead=1.0, aLeadK=0.0,
                                                                   aLeadTau=1.5, modelProb=1.0, radar=False)
    m.set_weights(prev_accel_constraint=v > 0, personality=pers)
    m.set_cur_state(v, 0.0)
    m.update(SimpleNamespace(leadOne=ld, leadTwo=nolead), personality=pers)
    if not confirmed:
      assert m.stop_gap[0].held
      vt = np.interp(t_ctrl, lm.T_IDXS, m.v_solution)
      at = np.interp(t_ctrl, lm.T_IDXS, m.a_solution)
      assert get_accel_from_plan(vt, at, t_ctrl, action_t=0.55) < 0.1
