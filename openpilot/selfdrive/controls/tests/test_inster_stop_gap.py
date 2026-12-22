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


def run(s, n, v=V_SLOW, radar=True, present=True, prob=1.0, d=3.0, vl=None, x_obs=None, desired=STOP_DISTANCE):
  # vl None: the lead keeps the constant distance d while the car moves at v, so it moves at v (S3a checks the radar distance
  # against the lead's own radar speed; before S3a these sequences gave vLead 0, which no real radar reports)
  vl = v if vl is None else vl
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
  assert run(s, 1, radar=True, prob=0.0, d=d_held + 4.0, vl=0.0)[-1] < 0.0 and s.held
  assert run(s, 1, radar=True, prob=1.0, d=d_held + 4.0, vl=0.0)[-1] < 0.0 and s.held     # also when radard matches it to the camera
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
  # (S3a: the lead keeps its distance while the car rolls at V_SLOW, so it crawls: radar speed 0.45 m/s (0.05 m/s from V_SLOW is
  # 0.1 m in 2 s); with vLead 0 S3a takes the distance growing against the car's travel for another vehicle, as it should)
  s = sg.StopGapShift(DT)
  run(s, 100, d=4.0, vl=0.45)
  run(s, round(0.6 / DT), radar=False, d=4.0)
  assert not s.near_loss
  assert run(s, 100, d=4.0, vl=0.45)[-1] == pytest.approx(2.73, abs=0.01)
  run(s, round(1.5 / DT), radar=False, d=4.0)
  assert s.near_loss
  out = run(s, 100, d=4.0, vl=0.45)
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
    # the distance stays at gap while the car rolls, so the lead moves at v (S3a checks distance against the lead's radar speed)
    m.update(SimpleNamespace(leadOne=mlead(gap, v, True), leadTwo=nolead), personality=pers)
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


# ---------------------------------------------------------------- S3a (warning W1 of inster-dev results/2026-12-18_standstill_gap_2m)
def slide_samples(d1, d2):
  """radard's distance after the first still vehicle (d1) is lost: the second vehicle (d2), then sliding back towards the first in
  steps < 1 m per sample and out again (the bench's 2.0 m contact run: a sample 1.74 m beyond the held distance, then steps <= 0.85 m)"""
  back = list(np.arange(d2, d1 + 1.7, -0.85)) + [d1 + 1.74]
  return [d2] * 4 + back + list(np.arange(d1 + 1.74, d2 + 0.01, 0.6)) + [d2] * 20


@pytest.mark.parametrize("v", [0.0, 0.3, 0.6])
def test_s3a_hold_kept_while_radar_distance_slides_between_two_still_vehicles(v):
  # W1: the hold of the first vehicle (3.47 m) must not be released by radard's distance sliding back from the second one (7.3 m),
  # also while the car still rolls (0.6 m/s in the bench run), and the held distance must not walk away with the slide
  s = sg.StopGapShift(DT)
  run(s, 100, v=0.0, d=3.47)                           # a confirmed, still vehicle
  run(s, 4, v=v, radar=False, d=3.47 + 0.5)            # its radar track is lost: held
  assert s.held
  d0 = s.d_radar
  for k, d in enumerate(slide_samples(d0, d0 + 3.8)):
    d0 -= v * DT
    o = s.update(lead(True, True, 1.0, d, 0.0), v, d, STOP_DISTANCE, STOP_DISTANCE, v_meas=v)
    assert s.held, (k, d)
    assert d + o <= d0 + s.shift + 1e-6                  # the obstacle never lies beyond the first vehicle (+ its shift)
  assert s.d_radar == pytest.approx(d0, abs=1e-6)


def test_s3a_slide_without_a_hold_starts_one_at_the_nearest_distance():
  # radard's distance slides away from a confirmed, still vehicle in steps < 2 m (no radar loss in between): before S3a every sample
  # was accepted and the remembered distance walked away; now a still sample > 1 m beyond the nearest one starts the hold
  s = sg.StopGapShift(DT)
  run(s, 60, v=0.0, d=3.5)
  for d in (3.5 + 0.8, 3.5 + 1.6, 3.5 + 2.4, 3.5 + 3.2, 7.3, 7.3):
    o = s.update(lead(True, True, 1.0, d, 0.0), 0.0, d, STOP_DISTANCE, STOP_DISTANCE)
    assert d + o <= 3.5 + 0.8 + s.shift + 1e-9
  assert s.held and s.d_radar == pytest.approx(3.5)        # held at the vehicle's expected position, not 7.3 m
  s = sg.StopGapShift(DT)                                    # a jump of 1.2 m: held at the nearest one as well
  run(s, 60, v=0.0, d=3.5)
  s.update(lead(True, True, 1.0, 3.5 + 1.2, 0.0), 0.0, 4.7, STOP_DISTANCE, STOP_DISTANCE)
  assert s.held and s.d_radar == pytest.approx(3.5)


def test_s3a_same_vehicle_within_1m_releases_and_a_lead_moving_away_releases():
  s = sg.StopGapShift(DT)
  run(s, 60, v=0.0, d=4.0)
  run(s, 30, v=0.0, radar=False, d=9.0)
  assert s.held
  assert run(s, 1, v=0.0, d=4.0 + sg.STOP_GAP_SAME_D + 0.2)[-1] < 0.0 and s.held     # 1.2 m beyond, still: another vehicle
  assert run(s, 1, v=0.0, d=4.0 + sg.STOP_GAP_SAME_D - 0.1)[-1] == pytest.approx(s.shift) and not s.held   # the same vehicle
  s = sg.StopGapShift(DT)
  run(s, 60, v=0.0, d=4.0)
  run(s, 30, v=0.0, radar=False, d=9.0)
  run(s, 1, v=0.0, radar=True, prob=0.0, d=4.0 + sg.STOP_GAP_HOLD_RELEASE_RADAR + 0.5, vl=1.0)   # moving away: released (as before)
  assert not s.held and s.d_radar is None


@pytest.mark.parametrize("a_lead", [-0.3, -0.1, 0.1, 0.3, 1.0])
@pytest.mark.parametrize("v_car", [0.0, 0.5, 1.0])
def test_s3a_a_real_slow_lead_is_never_taken_for_another_vehicle(a_lead, v_car):
  # a lead that slows to a stop or pulls away from it (radar exact, noise 0.03 m / 0.02 m/s), the car standing or rolling: its
  # radar samples are always confirmed and the hold never starts (its distance follows its own radar speed)
  rng = np.random.default_rng(3)
  s = sg.StopGapShift(DT)
  vl, gap = (1.2 if a_lead < 0 else 0.0), 6.0 + v_car * 20.0
  for _ in range(int(20.0 / DT)):
    vl = max(0.0, vl + a_lead * DT)
    gap += (vl - v_car) * DT
    if gap < 2.0:
      break
    s.update(lead(True, True, 1.0, gap + rng.normal(0, 0.03), vl + rng.normal(0, 0.02)), v_car, gap, STOP_DISTANCE,
             STOP_DISTANCE, v_meas=v_car)
    assert not s.held


def test_s3a_stand_rule_uses_the_measured_speed_and_standstill():
  # W1, second part: after a stop at 5 m the planner's filtered speed (the MPC's start speed) can stay above 0.05 m/s while the
  # plan asks to roll on; the stand rule acts on carState.vEgo / standstill as well
  for kw, taken_back in (({}, False), ({"v_meas": 0.0}, True), ({"v_meas": 0.2, "standstill": True}, True),
                         ({"v_meas": 0.2}, False)):
    s = sg.StopGapShift(DT)
    run(s, 100, d=5.0)
    for _ in range(40):           # 2 s (the shift falls 1.43 m at 1 m/s); a longer constant distance against 0.1-0.2 m/s travel
      out = s.update(lead(True, True, 1.0, 5.0, 0.0), 0.1, 5.0, STOP_DISTANCE, STOP_DISTANCE, **kw)   # would read as another vehicle
    if taken_back:
      assert out == pytest.approx(STOP_DISTANCE + sg.STOP_GAP_STAND_MARGIN - 5.0), kw
    else:
      assert out == pytest.approx(2.73, abs=0.01), kw


def test_s3a_unchanged_without_a_still_near_lead():
  # nothing is remembered for a moving lead, a far lead or a camera-only lead
  s = sg.StopGapShift(DT)
  run(s, 100, v=8 * KPH, d=6.0, vl=8 * KPH)
  assert s.recent == [] and s.p_hold is None
  run(s, 100, v=0.5, d=30.0)
  assert s.recent == [] and s.p_hold is None
  s = sg.StopGapShift(DT)
  run(s, 100, radar=False, d=4.0)
  assert s.recent == [] and s.p_hold is None


def msg_radar(d, radar, prob=1.0):
  """radarState as the planner gets it on the car: a capnp message decoded from bytes (reader)"""
  from openpilot.cereal import messaging
  m = messaging.new_message('radarState')
  l1 = m.radarState.leadOne
  l1.present, l1.dRel, l1.vLead, l1.aLeadK, l1.aLeadTau, l1.modelProb, l1.radar = True, d, 0.0, 0.0, 1.5, prob, radar
  return messaging.log_from_bytes(m.to_bytes()).radarState


def msg_car(v, standstill):
  from openpilot.cereal import messaging
  m = messaging.new_message('carState')
  m.carState.vEgo, m.carState.standstill = v, standstill
  return messaging.log_from_bytes(m.to_bytes()).carState


@pytest.mark.parametrize("low", [3.0, 2.0])
def test_s3a_mpc_queue_slide_no_restart_no_contact_with_car_messages(low, monkeypatch):
  # closed loop on an ideal car, the MPC fed radarState / carState READERS decoded from bytes (as on the car): a still vehicle
  # ahead; radard loses it below 3.5 m, its lead then jumps to a second still vehicle 4 m beyond and slides back and forth (steps
  # <= 0.85 m, 1.74 m beyond the first) while the car rolls and stands. The car stops behind the first vehicle without contact and
  # does not start again (W1: 4 restarts and contact at 2.0 m in the bench before S3a)
  lm = _lm()
  from openpilot.cereal import log
  monkeypatch.setattr(sg, "STOP_GAP_LOW", low)
  pers = log.LongitudinalPersonality.aggressive
  m = lm.LongitudinalMpc()
  v, a, x, x1, x2 = 30 * KPH, 0.0, 0.0, 80.0, 84.0
  slide = [0.0, -0.85, -1.7, -2.26, -1.66, -1.06, -0.46, 0.0]
  nolead = SimpleNamespace(present=False, modelProb=0.0, radar=False)
  stopped, restarts, k_s, min_gap = False, 0, 0, 1e9
  for _ in range(int(40.0 / DT)):
    if x1 - x >= 3.5:
      rs = msg_radar(x1 - x, True)
    else:                                   # the first vehicle lost by the radar: radard's lead = the second vehicle, sliding
      rs = msg_radar(x2 - x + slide[k_s % len(slide)], True)
      k_s += 1
    cs = msg_car(v, v < 0.01)
    m.set_weights(prev_accel_constraint=not cs.standstill, personality=pers)
    m.set_cur_state(v, a)
    m.update(SimpleNamespace(leadOne=rs.leadOne, leadTwo=nolead), personality=pers, v_ego_meas=cs.vEgo, standstill=cs.standstill)
    a = float(np.interp(DT, lm.T_IDXS, m.a_solution))
    v_new = max(0.0, v + a * DT)
    if v_new < 0.01:
      stopped = True
    elif stopped and v_new > 0.05:
      restarts += 1                         # rolls off again after standing (before S3a: the car crept to 0.2 m at 3.0 m)
      stopped = False
    v = v_new
    x += v * DT
    min_gap = min(min_gap, x1 - x)
  assert stopped and restarts == 0 and v < 0.01
  assert min_gap > 2.5                      # before S3a: 0.20 m (3.0) / contact -0.71 m (2.0) (inster-dev scripts/mpc_slide_trace.py)


@pytest.mark.parametrize("v_slide", [0.1, 0.3, 0.65, 1.0, 3.0])
@pytest.mark.parametrize("v_car", [0.0, 0.3])
def test_s3a_slide_after_a_radar_loss_is_caught_at_any_speed(v_slide, v_car):
  # review rounds 1-2: the first still vehicle's radar track is lost (held), radard's lead then slides from it towards a second
  # still vehicle 4 m beyond at v_slide (vLead 0): the obstacle never lies more than STOP_GAP_SAME_D beyond the first vehicle
  s = sg.StopGapShift(DT)
  run(s, 60, v=0.0, d=4.0)
  run(s, 4, v=0.0, radar=False, d=8.0)
  assert s.held
  x_car, k, d1 = 0.0, 0, 4.0
  while d1 + v_slide * k * DT < d1 + 6.0 and d1 - x_car > 1.0:
    k += 1
    x_car += v_car * DT
    d = min(d1 + v_slide * k * DT, d1 + 4.0) - x_car
    o = s.update(lead(True, True, 1.0, d, 0.0), v_car, d, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
    assert d + o <= (d1 - x_car) + sg.STOP_GAP_SAME_D + s.shift + 1e-6, (k, d)


@pytest.mark.parametrize("v_car", [0.0, 0.3])
def test_s3a_fast_jump_without_a_radar_loss_starts_the_hold_at_the_vehicle(v_car):
  # not held: radard's lead jumps / slides fast (steps of 0.3-0.85 m per 50 ms, as in the bench) from a still vehicle towards a
  # second one 4 m beyond: held at the first; obstacle never more than STOP_GAP_SAME_D beyond it
  for step in (0.3, 0.6, 0.85, 4.0):
    s = sg.StopGapShift(DT)
    run(s, 60, v=0.0, d=4.0)
    x_car, k, d1 = 0.0, 0, 4.0
    for k in range(1, 60):
      x_car += v_car * DT
      d = min(d1 + step * k, d1 + 4.0) - x_car
      o = s.update(lead(True, True, 1.0, d, 0.0), v_car, d, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
      assert d + o <= (d1 - x_car) + sg.STOP_GAP_SAME_D + s.shift + 1e-6, (step, k, d)
    assert s.held


@pytest.mark.parametrize("v_crawl", [0.3, 0.45, 0.49])
@pytest.mark.parametrize("t_loss", [0.6, 1.5, 3.0])
@pytest.mark.parametrize("v_car", [0.0, 0.3])
def test_s3a_crawling_lead_seen_again_after_a_radar_loss_is_released(v_crawl, t_loss, v_car):
  # review round 1, finding 1 (blocking): a lead crawling at < 0.5 m/s is lost by the radar for t_loss and seen again: it must be
  # released (taken as the same vehicle) as long as it is within STOP_GAP_SAME_D + STOP_GAP_HOLD_DRIFT (today's 2 m) of the held
  # distance; consistent physics (the gap changes by (v_crawl - v_car) per second)
  s = sg.StopGapShift(DT)
  gap = 5.0
  for _ in range(60):
    gap += (v_crawl - v_car) * DT
    s.update(lead(True, True, 1.0, gap, v_crawl), v_car, gap, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
  for _ in range(round(t_loss / DT)):
    gap += (v_crawl - v_car) * DT
    s.update(lead(False, True, 1.0, gap + 3.0, v_crawl), v_car, gap + 3.0, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
  assert s.held
  beyond = v_crawl * t_loss                                   # how far the lead got beyond the (standing) held distance
  gap += (v_crawl - v_car) * DT
  s.update(lead(True, True, 1.0, gap, v_crawl), v_car, gap, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
  assert not s.held, beyond


def test_s3a_radar_range_lag_at_8_to_10m_is_not_another_vehicle():
  # review round 2, finding 1 (logged stop, drive 000000e6 window 04): braking from 2.6 m/s to a stop behind a still vehicle ~10 m
  # ahead, the logged radar distance lagged the car's travel by ~v x 0.9 s (1.7 m at 7.8 m, 1.0 m at 2.8 m); the test must not take
  # the vehicle for another one: no hold, every sample confirmed, down to the stop
  s = sg.StopGapShift(DT)
  v, x, hist = 2.6, 0.0, []
  while v > 0.0 or len(hist) < 400:
    v = max(0.0, v - (0.35 if 12.8 - x > 3.5 else 0.6) * DT)
    x += v * DT
    hist.append(x)
    d = 12.8 - hist[max(0, len(hist) - 1 - round(0.9 / DT))]      # radar distance 0.9 s late
    s.update(lead(True, True, 1.0, d, -0.05), v, d, STOP_DISTANCE, STOP_DISTANCE, v_meas=v)
    assert not s.held, (x, d)
  assert 12.8 - x > 2.0


def test_s3a_single_nearer_outlier_does_not_pull_the_expected_position_in():
  # review round 2, finding 2: one confirmed sample 1.2 m nearer than a still lead must not make the lead itself "another vehicle"
  s = sg.StopGapShift(DT)
  run(s, 40, v=0.0, d=4.0)
  run(s, 1, v=0.0, d=4.0 - 1.2)
  out = run(s, 100, v=0.0, d=4.0)
  assert not s.held and np.all(out >= 0.0)


@pytest.mark.parametrize("bias", [-0.03, -0.05])
def test_s3a_radar_speed_bias_on_a_crawl_does_not_add_up(bias):
  # review round 2, finding 2: a lead crawling at 0.2 / 0.35 m/s 4-6 m ahead whose radar speed reads `bias` too low for 2 minutes
  for v_crawl in (0.2, 0.35):
    s = sg.StopGapShift(DT)
    gap, v_car = 4.0, v_crawl
    for _ in range(round(120.0 / DT)):
      gap += (v_crawl - v_car) * DT
      s.update(lead(True, True, 1.0, gap, v_crawl + bias), v_car, gap, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
      assert not s.held, (v_crawl, bias)


@pytest.mark.parametrize("nearer", [1.6, 1.8, 2.0])
@pytest.mark.parametrize("v_car", [0.0, 0.5])
def test_s3a_single_sample_that_resets_the_slot_does_not_lock_a_hold(nearer, v_car):
  # review round 3, should-fix 2: one confirmed sample 1.5-2 m nearer than a still lead (new-lead reset) must not make the lead's
  # own next samples "another vehicle"
  s = sg.StopGapShift(DT)
  gap = 5.0 + v_car * 40 * DT
  for _ in range(40):
    gap -= v_car * DT
    s.update(lead(True, True, 1.0, gap, 0.0), v_car, gap, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
  s.update(lead(True, True, 1.0, gap - nearer, 0.0), v_car, gap - nearer, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
  held = 0
  for _ in range(40):
    gap = max(gap - v_car * DT, 3.0)
    s.update(lead(True, True, 1.0, gap, 0.0), v_car if gap > 3.0 else 0.0, gap, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_car)
    held += s.held
  assert held == 0


@pytest.mark.parametrize("bias", [-0.01, -0.03, -0.06])
@pytest.mark.parametrize("v_crawl", [0.2, 0.35, 0.45])
def test_s3a_anchor_after_a_release_does_not_lock_a_hold_on_a_crawl(bias, v_crawl):
  # review round 3, should-fix 1: after a 0.6 s radar loss and release the lead crawls on at v_crawl (car following at the same
  # speed), its radar speed reading `bias` too low, for 120 s: the hold may last the loss and must not come back
  s = sg.StopGapShift(DT)
  run(s, 60, v=0.0, d=4.0, vl=0.0)
  run(s, 12, v=0.0, radar=False, d=8.0)
  assert s.held
  held = 0
  for _ in range(round(120.0 / DT)):
    s.update(lead(True, True, 1.0, 4.0, v_crawl + bias), v_crawl, 4.0, STOP_DISTANCE, STOP_DISTANCE, v_meas=v_crawl)
    held += s.held
  assert held == 0
