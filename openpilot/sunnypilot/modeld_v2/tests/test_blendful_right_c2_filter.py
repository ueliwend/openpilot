"""
Keep Right C2 shape + line filter (owner 22 Dec 2026 00:19, smoothness rule 18 Dec 00:32 / 00:36; inster-dev
results/2026-12-22_keep_right_c2_filter): (1) the final limiter's rate limits are an S-shaped transition, so the delivered correction and its
rate stay continuous whatever the target does; (2) the input filters follow a steady drift of a line without lag (Brown's double exponential).
Signs: c > 0 steers right, y > 0 is right.  Offline only; not validated on the car.
"""
import numpy as np
import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2 import blendful_right as br
from openpilot.sunnypilot.modeld_v2.blendful_right import BlendfulCorrection
from openpilot.sunnypilot.modeld_v2.plan_correction import profile_length


def run(targets, v, release=None, shape=True):
  ctl = BlendfulCorrection()
  old = br.FINAL_SHAPE
  br.FINAL_SHAPE = shape
  try:
    cs = []
    for t in targets:
      ctl.c = ctl._limit(t, v, br.RELEASE if release is None else release, shaped=True)
      cs.append(ctl.c)
  finally:
    br.FINAL_SHAPE = old
  return np.array(cs)


def k_of(shift_m, v):
  return 6.0 * shift_m / profile_length(v) ** 2


@pytest.mark.parametrize("v", [8.0, 15.0, 25.0, 35.0])
@pytest.mark.parametrize("shift", [0.05, 0.3, 1.0])
def test_step_up_and_release_keep_the_rate_continuous(v, shift):
  k = k_of(shift, v)
  c = run([k] * 150 + [0.0] * 150, v)
  jerk = np.diff(c) / DT_MDL * v ** 2  # lateral jerk of the correction, m/s^3
  # the rate never steps: its change per frame stays within the snap limit (release rate / SHAPE_SNAP_TIME) x one frame
  assert np.max(np.abs(np.diff(jerk))) <= br.RELEASE / br.SHAPE_SNAP_TIME * DT_MDL + 1e-9
  # today's rate limits hold: build 0.5 m/s^3 away from 0, release 2.0 toward 0
  assert np.max(jerk[:149]) <= br.BUILD + 1e-9
  assert np.min(jerk[149:]) >= -br.RELEASE - 1e-9
  # no overshoot beyond 0.5 % of the step; the release may dip below 0 by at most 2 % of it once (the braking curve on the frame grid)
  # and ends exactly at 0 (Off can reset the instances)
  assert c[:150].max() <= k * 1.005
  assert c[150:].min() >= -0.02 * k
  assert c[-1] == 0.0


@pytest.mark.parametrize("v", [10.0, 25.0])
def test_through_zero_the_rate_stays_within_the_release_limit_and_continuous(v):
  # review SHOULD 1: after a sign change the build limit applies; the rate carried from the release is brought down by the change limit,
  # so for a few frames it stays above the build limit but never above the release limit, and it never steps
  k = k_of(0.5, v)
  c = run([k] * 100 + [-k] * 200, v)
  jerk = np.diff(c) / DT_MDL * v ** 2
  assert np.max(np.abs(jerk)) <= br.RELEASE + 1e-9
  assert np.max(np.abs(np.diff(jerk))) <= br.RELEASE / br.SHAPE_SNAP_TIME * DT_MDL + 1e-9
  assert abs(c[-1] + k) < 1e-12


def test_hard_to_shaped_starts_from_the_delivered_rate():
  # review SHOULD 2: frames of the hard limiter (a yield, a hand-over) keep the rate they delivered, so the first shaped frame does not
  # step the rate
  v = 20.0
  ctl = BlendfulCorrection()
  old = br.FINAL_SHAPE
  br.FINAL_SHAPE = True
  try:
    cs = []
    for i in range(80):
      ctl.c = ctl._limit(k_of(0.6, v) if i < 40 else 0.0, v, br.RELEASE, shaped=not (20 <= i < 42))
      cs.append(ctl.c)
  finally:
    br.FINAL_SHAPE = old
  jerk = np.diff(np.array(cs)) / DT_MDL * v ** 2
  # the hard frames 40 and 41 release at the old limiter's full rate; the shaped frames from 42 on start from that rate (no step), then
  # brake and arrive at 0
  assert abs(jerk[40] + br.RELEASE) < 1e-9
  assert np.max(np.abs(np.diff(jerk[40:]))) <= br.RELEASE / br.SHAPE_SNAP_TIME * DT_MDL + 1e-9
  assert cs[-1] == 0.0


def test_the_old_limiter_steps_its_rate():
  v = 25.0
  c = run([k_of(0.3, v)] * 60 + [0.0] * 60, v, shape=False)
  jerk = np.diff(c) / DT_MDL * v ** 2
  assert np.max(np.abs(np.diff(jerk))) > 1.0  # the reason for the change


def test_a_noisy_target_is_smoothed_not_amplified():
  v = 20.0
  rng = np.random.default_rng(0)
  k = k_of(0.3, v) * (1.0 + 0.3 * rng.standard_normal(400))
  c = run(list(k), v)
  c_old = run(list(k), v, shape=False)
  # the frame-to-frame jitter is cut (today's limiter passes most of it), and the mean position does not shift: the shaper's change
  # limit is the same both ways, so the jitter does not pull it toward 0
  assert np.std(np.diff(c[50:])) < 0.5 * np.std(np.diff(c_old[50:]))
  assert abs(np.mean(c[100:]) - np.mean(k[100:])) < 0.03 * abs(np.mean(k[100:]))


def test_a_smooth_target_is_followed_without_lag():
  v = 20.0
  t = np.arange(400) * DT_MDL
  k = k_of(0.3, v) * (1.0 - np.cos(2 * np.pi * 0.1 * t)) / 2  # a 0.3 m move at 0.1 Hz, well inside the rate limits
  c = run(list(k), v)
  assert np.max(np.abs(c - k)) < 0.02 * k.max()


def test_switch_off_is_today():
  v = 20.0
  t = [k_of(0.3, v)] * 40 + [0.0] * 40
  c_off = run(t, v, shape=False)
  vv = max(v, 1.0)
  exp, k = [], 0.0
  for x in t:
    build, rel = br.BUILD / vv ** 2 * DT_MDL, br.RELEASE / vv ** 2 * DT_MDL
    k = float(np.clip(x, max(k - rel, -build) if k > 0 else k - build, min(k + rel, build) if k < 0 else k + build))
    exp.append(k)
  assert np.array_equal(c_off, np.array(exp))


def filter_run(ys, mode, q=0.9, v=20.0):
  old = br.INPUT_TIME_FILTER
  br.INPUT_TIME_FILTER = mode
  try:
    f = br.InputFilter()
    out = [f.update(np.full(len(br.X_IDXS), y), q, v, 0.0)[0][10] for y in ys]
  finally:
    br.INPUT_TIME_FILTER = old
  return np.array(out)


def test_brown_follows_a_steady_drift_without_lag():
  # the model moves its line 0.2 m/s to the right for 5 s (a perception drift): the first-order filter trails it by about MEAS_TAU x 0.2 m/s
  # (0.1 m at q 1), Brown's filter catches up and has no lag left
  ys = [1.8] * 40 + list(1.8 + 0.2 * DT_MDL * np.arange(1, 101))
  y_first, y_brown = filter_run(ys, 'first'), filter_run(ys, 'brown')
  assert ys[-1] - y_first[-1] > 0.05
  assert abs(ys[-1] - y_brown[-1]) < 0.005


@pytest.mark.parametrize("mode", ['first', 'brown'])
def test_a_constant_line_is_not_shifted(mode):
  y = filter_run([1.8] * 200, mode)
  assert np.max(np.abs(y - 1.8)) < 1e-12


def test_brown_mean_of_noise_is_not_shifted():
  rng = np.random.default_rng(1)
  ys = 1.8 + 0.05 * rng.standard_normal(2000)
  y = filter_run(list(ys), 'brown')
  assert abs(np.mean(y[100:]) - 1.8) < 0.005
  assert np.std(y[100:]) < 0.05  # still a low-pass


def test_brown_drift_resets_with_a_coast():
  f = br.InputFilter()
  old = br.INPUT_TIME_FILTER
  br.INPUT_TIME_FILTER = 'brown'
  try:
    for i in range(60):
      f.update(np.full(len(br.X_IDXS), 1.8 + 0.01 * i), 0.9, 20.0, 0.0)
    assert np.all(f.slope > 0.0)
    f.update(np.full(len(br.X_IDXS), 1.8), 0.1, 20.0, 0.0)  # below COAST_Q: the drift is not extrapolated through a gap
    assert np.all(f.slope == 0.0)
  finally:
    br.INPUT_TIME_FILTER = old
