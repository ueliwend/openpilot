"""
Unit tests of the driver line (blendful_right.DriverLine, owner 22 Dec 2026 19:12): a clear, held line choice of the driver shifts the line
every Blendful correction steers to, slowly; a resting hand, short holds and full overrides do not; bounds, forgetting, smoothness, and
bit-identity with no driver torque.  Design: inster-dev results/2026-12-22_cooperative_steering_follow_line.
Signs: model frame y > 0 is right; carState.steeringTorque > 0 is left.  Offline only; not validated on the car.
"""
import numpy as np
import pytest

from openpilot.cereal import messaging
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2 import blendful_right as br
from openpilot.sunnypilot.modeld_v2.blendful_right import MODE_REGULAR, MODE_RIGHT, BlendfulCorrection, DriverLine
from openpilot.sunnypilot.modeld_v2.tests.test_blendful_right import LAT_T, RightInputs, Scene

HALF = 1.6


def lane_mo(y_car=0.0, pl=0.9, pr=0.9, edges=True):
  """Model output at x = 0 for a straight 3.2 m lane, the car y_car right of its centre."""
  lines = np.zeros((1, 4, 33, 2))
  lines[0, 1, :, 0] = -HALF - y_car
  lines[0, 2, :, 0] = HALF - y_car
  probs = np.zeros((1, 8))
  probs[0, 3], probs[0, 5] = pl, pr
  mo = {'lane_lines': lines, 'lane_lines_prob': probs}
  if edges:
    e = np.zeros((1, 2, 33, 2))
    e[0, 0, :, 0], e[0, 1, :, 0] = -HALF - 1.0 - y_car, HALF + 1.0 - y_car
    mo['road_edges'] = e
    mo['road_edges_stds'] = np.full((1, 2, 33, 2), 0.3)
  return mo


def run_dl(torques, v=50 / 3.6, y_car=0.0, run=True, event=False, dl=None):
  dl = dl or DriverLine()
  mo = lane_mo(y_car)
  out = []
  for k, tq in enumerate(torques):
    r = run(k) if callable(run) else run
    e = event(k) if callable(event) else event
    out.append((dl.update(mo, v, tq, DT_MDL, r, e), dl.rate))
  return dl, np.array(out)


def seconds(s):
  return int(round(s / DT_MDL))


def test_rate_curve_is_smooth_and_bounded():
  v = np.linspace(0.0, 45.0, 901)
  r = np.array([br.driver_line_rate(x) for x in v])
  assert r[0] == 0.0 and np.all(np.diff(r) > 0.0) and r[-1] < br.DRIVER_LINE_RATE_MAX
  assert abs(r[1] / v[1] - br.DRIVER_LINE_RATE_K) < 1e-4  # distance-based at low speed
  d2 = np.diff(r, 2)
  assert np.max(np.abs(np.diff(d2))) < 1e-6  # no kink anywhere (one smooth curve over the whole range)


def _hard_window_gain(v):
  """The discrete fit over the hard window (Keep Right's _correction for a constant error): the saw-tooth of the speed-curve audit."""
  la, l_c = br.approach_length(max(v, 1.0)), br.profile_length(max(v, 1.0))
  x = br.X_IDXS[(br.X_IDXS >= br.FIT_WINDOW[0] * la) & (br.X_IDXS <= br.FIT_WINDOW[1] * la)]
  return br.fit_amplitude(x, np.ones_like(x), 1.0, l_c)[0]


def test_fit_gain_is_one_smooth_curve_over_speed():
  """Task -0431-: the fit gain is C2 (here constant) over 18-130 km/h, no saw-tooth; it is the continuous limit of the hard-window fit
  (numerical integral with the model points' density), and that fit scatters around it."""
  v = np.arange(18.0, 130.0 + 1e-9, 0.05) / 3.6
  g = np.array([br.driver_line_fit_gain(x) for x in v])
  assert np.all(g == br.DRIVER_LINE_FIT_GAIN) and abs(br.DRIVER_LINE_FIT_GAIN - 1.5156529) < 1e-6
  u = np.linspace(br.FIT_WINDOW[0], br.FIT_WINDOW[1], 200001) / br.LC_FACTOR
  s, w = 3 * u ** 2 - 2 * u ** 3, u ** -0.5
  assert abs(np.trapezoid(w * s, u) / np.trapezoid(w * s * s, u) - br.DRIVER_LINE_FIT_GAIN) < 1e-8
  hard = np.array([_hard_window_gain(x) for x in v])
  assert np.max(np.abs(np.diff(hard))) > 0.2  # the hard window's steps (audit: up to 0.29)
  assert abs(np.mean(hard) - br.DRIVER_LINE_FIT_GAIN) < 0.01 and hard.min() < br.DRIVER_LINE_FIT_GAIN < hard.max()
  # the curvature per metre of line shift, 6 G / L_c(v)^2, is one smooth curve from 18 km/h (L_a = 2 v there): G / (2 v^2), no kink, no step
  k = 6.0 * g / np.array([br.profile_length(x) for x in v]) ** 2
  assert np.allclose(k, br.DRIVER_LINE_FIT_GAIN / (2.0 * v ** 2), rtol=1e-12, atol=0.0)
  assert np.all(np.diff(k) < 0.0) and np.all(np.diff(k, 2) > 0.0) and np.all(np.diff(k, 3) < 0.0)


@pytest.mark.parametrize('tq', [0.0, 14.0, 24.0, 45.0])
def test_resting_or_light_hand_never_adopts(tq):
  rng = np.random.default_rng(0)
  _, out = run_dl(tq + 8.0 * rng.standard_normal(seconds(120)) * (tq > 0))
  assert np.all(out[:, 0] == 0.0)


@pytest.mark.parametrize('v_kmh', [30, 50, 100])
def test_typical_short_hold_does_not_adopt(v_kmh):
  tq = np.zeros(seconds(30))
  tq[seconds(5):seconds(6.2)] = 100.0  # the 947 holds: median 0.7 s, p90 1.25 s, about 100 raw
  _, out = run_dl(tq, v=v_kmh / 3.6)
  assert np.all(out[:, 0] == 0.0)


@pytest.mark.parametrize('v_kmh', [30, 50, 100])
def test_full_override_does_not_adopt(v_kmh):
  tq = np.zeros(seconds(30))
  tq[seconds(5):seconds(9)] = 300.0
  tq[seconds(9):seconds(10)] = np.linspace(300.0, 0.0, seconds(1))
  _, out = run_dl(tq, v=v_kmh / 3.6)
  assert np.max(np.abs(out[:, 0])) < 0.01


@pytest.mark.parametrize('v_kmh', [30, 50, 100])
def test_held_line_choice_adopts_toward_him_slowly_and_smoothly(v_kmh):
  v = v_kmh / 3.6
  _, out = run_dl(np.full(seconds(20), 80.0), v=v)  # 80 raw left, held
  d, rate = out[:, 0], out[:, 1]
  assert d[-1] < -0.2  # left
  assert np.all(d <= 1e-12)  # never right
  assert np.max(np.abs(rate)) <= br.driver_line_rate(v) + 1e-9  # slowly: at most r(v)
  # C2: the rate is continuous with a bounded change per frame (two first-order stages)
  a = DT_MDL / (DT_MDL + br.DRIVER_LINE_STAGE_TAU)
  assert np.max(np.abs(np.diff(rate))) <= a * br.driver_line_rate(v) + 1e-12
  assert np.max(np.abs(np.diff(rate, 2))) <= 2 * a * a * br.driver_line_rate(v) + 1e-9


def test_onset_needs_distance():
  # 80 raw for 2 s at 30 km/h = 17 m: below the onset start 10 + 1.0 v = 18.3 m
  tq = np.zeros(seconds(20))
  tq[seconds(2):seconds(4)] = 80.0
  _, out = run_dl(tq, v=30 / 3.6)
  assert np.all(out[:, 0] == 0.0)


def test_bounds_keep_the_line_inside_the_lane():
  # open loop (the car does not follow): the line's own bound holds
  _, out = run_dl(np.full(seconds(200), 100.0))
  cap = HALF - br.W_R - br.LINE_BOUND
  assert np.min(out[:, 0]) >= -cap - 1e-9
  # the car already at its bound: no adoption toward that side
  _, out = run_dl(np.full(seconds(60), -100.0), y_car=HALF - br.W_R - br.LINE_BOUND)
  assert np.max(out[:, 0]) < 1e-3


def test_no_bound_known_no_adoption():
  dl = DriverLine()
  mo = lane_mo(pl=0.1, pr=0.1, edges=False)
  for _ in range(seconds(30)):
    d = dl.update(mo, 15.0, 100.0, DT_MDL, True, False)
  assert d == 0.0


def test_kept_while_he_holds_then_returns_after_the_hold_distance():
  v = 50 / 3.6
  tq = np.concatenate([np.full(seconds(20), 80.0), np.full(seconds(10), 30.0), np.zeros(seconds(60))])
  dl, out = run_dl(tq, v=v)
  d = out[:, 0]
  k_hold = seconds(20)
  peak = d[k_hold]
  assert peak < -0.2
  k_go = seconds(30)
  assert np.all(np.abs(d[k_hold:k_go] - peak) < 0.02)  # still holding (30 raw > 25): kept
  k_back = k_go + int(np.ceil(br.DRIVER_LINE_HOLD / v / DT_MDL))
  assert np.all(np.abs(d[k_go:k_back - 1] - d[k_go]) < 1e-4)  # let go: kept for the hold distance (the rate's last tail settles)
  assert abs(d[-1]) < abs(d[k_back]) - 0.1  # then returns
  assert np.max(np.diff(d[k_back:])) <= br.DRIVER_LINE_BACK * br.driver_line_rate(v) * DT_MDL + 1e-9  # slowly


def test_event_returns_and_stops_adoption():
  v = 50 / 3.6
  tq = np.concatenate([np.full(seconds(20), 80.0), np.full(seconds(20), 80.0)])
  _, out = run_dl(tq, v=v, event=lambda k: k >= seconds(20))
  d = out[:, 0]
  assert d[seconds(20)] < -0.2 and abs(d[-1]) < 0.01  # blinker / junction / line jump: back to the normal line even while he pushes


def test_not_running_resets():
  _, out = run_dl(np.full(seconds(30), 80.0), run=lambda k: k < seconds(20))
  assert out[seconds(20) - 1, 0] < -0.2 and np.all(out[seconds(20):, 0] == 0.0)


def test_reversal_needs_its_own_onset():
  tq = np.concatenate([np.full(seconds(20), 80.0), np.full(seconds(1.0), -80.0), np.zeros(seconds(5))])
  _, out = run_dl(tq)
  d = out[:, 0]
  # pushing back briefly does not adopt the other way (the line only slows and settles on his side)
  assert np.all(d <= 1e-12)


# ---- BlendfulCorrection: one offset, bit-identity, the car message -------------------------------------------------------------------------
def drive_ctl(torques, mode=MODE_RIGHT, enabled=True, v=15.0):
  ctl = BlendfulCorrection()
  old = br.DRIVER_LINE
  br.DRIVER_LINE = enabled
  try:
    out = []
    for tq in torques:
      sc = Scene(v=v, width=3.2, edges=True)
      ctl.update(sc.model_output(), sc.v, True, 0.0, LAT_T, mode, RightInputs(driver_torque=float(tq), lat_active=True))
      out.append((ctl.c, ctl.k0, ctl.k_drv, ctl.driver.delta))
  finally:
    br.DRIVER_LINE = old
  return np.array(out)


@pytest.mark.parametrize('mode', [MODE_RIGHT, MODE_REGULAR])
def test_no_driver_torque_is_bit_identical(mode):
  rng = np.random.default_rng(3)
  for tq in (np.zeros(seconds(30)), 14.0 + 8.0 * rng.standard_normal(seconds(30)), -35.0 + 8.0 * rng.standard_normal(seconds(30))):
    on, off = drive_ctl(tq, mode, True), drive_ctl(tq, mode, False)
    assert np.array_equal(on[:, :2], off[:, :2])  # c and k0, bit for bit
    assert np.all(on[:, 2] == 0.0)


@pytest.mark.parametrize('mode', [MODE_RIGHT, MODE_REGULAR])
def test_held_line_shifts_the_correction_left_and_smoothly(mode):
  on = drive_ctl(np.full(seconds(25), 80.0), mode, True)
  off = drive_ctl(np.full(seconds(25), 80.0), mode, False)
  c_on, c_off = on[:, 0], off[:, 0]
  assert on[-1, 3] < -0.15 and on[-1, 2] < 0.0  # delta left, its share of k0 left (curvature < 0 = left)
  assert c_on[-1] < c_off[-1]
  dc = np.diff(c_on) / DT_MDL
  assert np.max(np.abs(np.diff(dc))) < 1e-4  # no step in the correction's rate


def test_lines_gone_no_adoption_and_return():
  """Review M1: without both ego lines (junction, roundabout, unmarked road) nothing is adopted and an adopted line returns."""
  v = 50 / 3.6
  dl = DriverLine()
  mo_ok, mo_gone = lane_mo(), lane_mo(pl=0.1, pr=0.1, edges=True)
  for _ in range(seconds(20)):
    dl.update(mo_ok, v, 80.0, DT_MDL, True, False)
  assert dl.delta < -0.2
  d = []
  for _ in range(seconds(20)):
    d.append(dl.update(mo_gone, v, 80.0, DT_MDL, True, False))  # he still pushes: no adoption, back to the normal line
  assert abs(d[-1]) < 0.01 and max(d) < 0.03  # back to the normal line; the smoothed landing may pass 0 by at most a few cm
  assert np.max(np.abs(np.diff(d))) <= br.DRIVER_LINE_EVENT_RATE * br.driver_line_rate(v) * DT_MDL + 1e-9
  dl2 = DriverLine()  # only one line present: no adoption at all
  for _ in range(seconds(30)):
    assert dl2.update(lane_mo(pl=0.9, pr=0.1, edges=True), v, 80.0, DT_MDL, True, False) == 0.0


def test_single_frame_line_dips_keep_the_line():
  """Review S5: a worn or interrupted line for one frame (< DRIVER_LINE_LINES_GONE) does not drop an adopted line."""
  v = 50 / 3.6
  dl = DriverLine()
  for _ in range(seconds(20)):
    dl.update(lane_mo(), v, 80.0, DT_MDL, True, False)
  kept = dl.delta
  for k in range(seconds(10)):  # let go; a one-frame dip every 2 s
    mo = lane_mo(pl=0.45) if k % seconds(2) == 0 else lane_mo()
    dl.update(mo, v, 0.0, DT_MDL, True, False)
  assert kept < -0.2 and abs(dl.delta - kept) < 0.01


@pytest.mark.parametrize('mode', [MODE_RIGHT, MODE_REGULAR])
def test_lines_gone_returns_in_both_modes(mode):
  ctl = BlendfulCorrection()
  for k in range(seconds(45)):
    gone = k >= seconds(25)
    sc = Scene(v=15.0, width=3.2, edges=True, pl=0.1 if gone else 0.9, pr=0.1 if gone else 0.9)
    ctl.update(sc.model_output(), sc.v, True, 0.0, LAT_T, mode, RightInputs(driver_torque=80.0, lat_active=True))
    if k == seconds(25) - 1:
      assert ctl.driver.delta < -0.15
  assert abs(ctl.driver.delta) < 0.01
  assert abs(ctl.k_drv) < 1e-5


def test_the_drawn_line_moves_with_the_adopted_offset():
  """Interface = behaviour: the cyan line (blendfulDrawnTarget) shows the line steered to, so it carries the offset; none without it."""
  for tq, shifted in ((0.0, False), (80.0, True)):
    ctl = BlendfulCorrection()
    for _ in range(seconds(25)):
      sc = Scene(v=15.0, width=3.2, edges=True)
      ctl.update(sc.model_output(), sc.v, True, 0.0, LAT_T, MODE_RIGHT, RightInputs(driver_torque=tq, lat_active=True))
    b = messaging.new_message('blendfulInster').blendfulInster
    br.fill_log(b, ctl, MODE_RIGHT, 15.0)
    drawn = np.array(list(b.blendfulDrawnTarget))
    ref = np.array([float(x) for x in ctl.result.log['drawn_target']], dtype=np.float32)
    if shifted:
      assert ctl.driver.delta < -0.15
      assert np.allclose(drawn, ref + ctl.driver.delta, atol=1e-5)
    else:
      assert ctl.driver.delta == 0.0 and np.array_equal(drawn, ref)


def test_car_message_torque_is_the_same_decoded():
  """modeld reads float(sm['carState'].steeringTorque): the decoded message gives the builder's value, so the class sees the same input."""
  msg = messaging.new_message('carState')
  msg.carState.steeringTorque = 83.0
  a = float(messaging.log_from_bytes(msg.to_bytes()).carState.steeringTorque)
  b = float(msg.carState.steeringTorque)
  assert a == b
  d1 = run_dl(np.full(seconds(10), a))[1]
  d2 = run_dl(np.full(seconds(10), b))[1]
  assert np.array_equal(d1, d2)
