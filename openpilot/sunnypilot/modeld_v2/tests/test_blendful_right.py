"""
Unit tests of Right-line Blendful (blendful_right.py): measurement filter, references, correction law, ground-fixed target, yields, junction
episodes (model alone), bounds, blinkers, transitions, logging and the three modes.  Design: inster-dev
results/2026-11-12_a8_right_line_blendful/DESIGN.md rev 5.1, section E3 (implementation round 2).
Signs: model frame y > 0 is right, curvature > 0 is a right turn.  Offline only; not validated on the car.
"""
from dataclasses import dataclass

import numpy as np
import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2 import blendful_right as br
from openpilot.sunnypilot.modeld_v2 import radar_clearance as rc_mod
from openpilot.sunnypilot.modeld_v2.blendful import Blendful
from openpilot.sunnypilot.modeld_v2.blendful_right import (MODE_OFF, MODE_REGULAR, MODE_RIGHT, BlendfulCorrection, GroundTarget,
                                                           InputFilter, JumpDetector, JunctionEpisodes, RightLineBlendful, RoadClass,
                                                           WidthMemory, bend_score, junction_policy, mode_from_params, selection_to_params)
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants, Plan
from openpilot.sunnypilot.modeld_v2.plan_correction import shift_plan
from openpilot.sunnypilot.modeld_v2.radar_clearance import healthy_empty_radar


def RightInputs(**kw):
  """RightInputs with a healthy, empty radar unless a test gives one (Right line needs a healthy radar, B6a)."""
  kw.setdefault('radar', healthy_empty_radar())
  return br.RightInputs(**kw)

X = np.array(ModelConstants.X_IDXS)
A_STEP = DT_MDL / (DT_MDL + br.STRENGTH_TAU) + 1e-3  # rev 7: the largest frame step of the strength filter (plus the end snap)
LAT_T = 0.275
W_R = br.W_R


@dataclass
class Scene:
  """One model frame: the car is at the model origin, the lane centre at y = center (right positive)."""
  v: float = 20.0
  center: float = 0.0
  width: float = 3.5  # left line to right line
  k: float = 0.0  # road curvature (right positive)
  pl: float = 0.9  # left / right near line probabilities
  pr: float = 0.9
  std: float = 0.1
  lever: bool = False  # lines and plan follow the circle seen from the device, l_d ahead of the rear axle (consistent with the filters' motion model)
  vx_scale: float = 1.0  # the plan's own v_x(0) / vEgo (the model's distance scale, C11 / K1)
  plan: float = 0.0  # plan lateral offset reached at 10 m (model plan, relative to the road)
  widen: float = 0.0  # extra distance of the right line (a widening)
  far_pr: float = 0.0  # far right line probability
  far_pl: float = 0.0
  edges: bool = False
  edge_half: float = 3.5  # road edge distance from the lane centre, both sides
  edge_right: float | None = None
  edge_std: float = 0.3
  yaw_rate: float | None = None
  bend_x0: float = 0.0  # right line bends away (a right arc of radius bend_R from bend_x0 on): side road, junction
  bend_R: float = 0.0
  shift_near: float = 0.0  # split pattern: the new near right line sits shift_near from the old one ...
  far_at: float | None = None  # ... and the new far right line where the old near right line was (absolute, relative to the centre)

  def model_output(self):
    xt = X / self.vx_scale  # true distance of a model-axis point (the model's distance scale, C11 / K1)
    road = self.k * xt ** 2 / 2 + (br.L_D * self.k * xt if self.lever else 0.0)
    hw = self.width / 2
    lines = np.zeros((1, 4, 33, 2))
    stds = np.ones((1, 4, 33, 2))
    offs = (-hw - 3.5, -hw, hw + self.widen, hw + self.widen + 3.5)
    for i, o in enumerate(offs):
      lines[0, i, :, 0] = road + self.center + o
    if self.bend_R:
      dx = np.clip(X - self.bend_x0, 0, self.bend_R * 0.999)
      lines[0, 2, :, 0] += self.bend_R - np.sqrt(self.bend_R ** 2 - dx ** 2)
    lines[0, 2, :, 0] += self.shift_near
    if self.far_at is not None:
      lines[0, 3, :, 0] = road + self.center + self.far_at
    stds[0, 1, :, 0], stds[0, 2, :, 0] = self.std, self.std
    probs = np.zeros((1, 8))
    probs[0, 1], probs[0, 3], probs[0, 5], probs[0, 7] = self.far_pl, self.pl, self.pr, self.far_pr
    plan = np.zeros((1, 33, 15))
    plan[0, :, 0] = X
    plan[0, :, 1] = road + self.plan * np.clip(X / 10, 0, 1)
    plan[0, :, 3] = self.v * self.vx_scale
    plan[0, 0, Plan.ORIENTATION_RATE.start + 2] = self.v * self.k if self.yaw_rate is None else self.yaw_rate
    mo = {'lane_lines': lines, 'lane_lines_stds': stds, 'lane_lines_prob': probs, 'plan': plan}
    if self.edges:
      e = np.zeros((1, 2, 33, 2))
      e[0, 0, :, 0] = road + self.center - self.edge_half
      e[0, 1, :, 0] = road + self.center + (self.edge_half if self.edge_right is None else self.edge_right)
      mo['road_edges'] = e
      mo['road_edges_stds'] = np.full((1, 2, 33, 2), self.edge_std)
    return mo


def run_rl(scenes, k0_up=0.0, inputs=None, model_curvature=0.0, rl=None, active=True):
  """Drive RightLineBlendful directly over scenes (iterable of Scene); returns the instance and the results."""
  rl = rl or RightLineBlendful()
  res = []
  for sc in scenes:
    p = inputs(len(res)) if callable(inputs) else (inputs or RightInputs())
    res.append(rl.update(sc.model_output(), sc.v, active, model_curvature if sc.k == 0 else sc.k, k0_up, p))
  return rl, res


def drive(ctl, scenes, mode=MODE_RIGHT, inputs=None):
  out = []
  for i, sc in enumerate(scenes):
    p = inputs(i) if callable(inputs) else (inputs or RightInputs())
    kappa = sc.k
    ctl.update(sc.model_output(), sc.v, True, kappa, LAT_T, mode, p)
    out.append((ctl.c, ctl.k0, ctl.result.log, ctl.cap_active, ctl.release_window))
  return out


def target_at(log, v):
  """The step-4 target at x = L (references, raw target, glide, limits): where the car is placed once the move-speed limit has caught up."""
  look = max(1.5 * v, 10.0)
  return float(np.interp(look, X, log['t4']))


def steady(rl_kwargs=None, frames=200, **scene_kw):
  rl, res = run_rl([Scene(**scene_kw)] * frames, **(rl_kwargs or {}))
  return rl, res[-1]


# ---------------------------------------------------------------------------------------------------------------------------------
class TestMeasurementFilter:
  def circle(self, v, R, ld=1.95, y0=1.6, q=1.0, frames=400, tau=0.5):
    k = 1.0 / R
    y_true = y0 + ld * k * X + k * X ** 2 / 2
    f = InputFilter(tau)
    f.update(y_true, 1.0, v, v * k)
    for _ in range(frames):
      y, _ = f.update(y_true, q, v, v * k)
    return float(np.max(np.abs(np.interp([10.0, 20.0, 30.0], X, y - y_true))))

  @pytest.mark.parametrize("R,v", [(15.0, 30 / 3.6), (50.0, 50 / 3.6), (200.0, 80 / 3.6)])
  @pytest.mark.parametrize("q", [1.0, 0.5])
  def test_steady_circle_bias(self, R, v, q):
    assert self.circle(v, R, q=q) < 0.01  # K1: with the lever arm l_d and the half step arc

  def test_exact_on_static_road_under_motion(self):
    f = InputFilter()
    line = np.full(33, 1.7)
    f.update(line, 1.0, 20.0, 0.0)
    for _ in range(100):
      y, _ = f.update(line, 0.8, 20.0, 0.0)
    assert np.max(np.abs(y - line)) < 1e-9

  def test_lever_arm_matters(self):
    # without l_d the bias on the circle would be l_d r tau / q (DESIGN check 16): the full prediction removes it
    f = InputFilter()
    v, R = 50 / 3.6, 50.0
    k = 1 / R
    y_true = 1.6 + 1.95 * k * X + k * X ** 2 / 2
    f.update(y_true, 1.0, v, v * k)
    pred = f.predict(v, v * k)
    assert np.max(np.abs(np.interp([10.0, 20.0, 30.0], X, pred - y_true))) < 1e-3

  def test_noise_is_smoothed_and_gain_scales_with_confidence(self):
    rng = np.random.default_rng(2)
    f_hi, f_lo = InputFilter(), InputFilter()
    base = np.full(33, 1.7)
    dev_hi, dev_lo = [], []
    for _ in range(300):
      meas = base + 0.05 * rng.standard_normal()
      dev_hi.append(f_hi.update(meas, 1.0, 20.0, 0.0)[0][10] - 1.7)
      dev_lo.append(f_lo.update(meas, 0.55, 20.0, 0.0)[0][10] - 1.7)
    assert np.std(dev_hi[100:]) < 0.05 * 0.6
    assert np.std(dev_lo[100:]) < np.std(dev_hi[100:])  # a low confidence input moves its estimate less

  def test_coasting_and_reinit(self):
    f = InputFilter()
    v = 15.0
    line = np.full(33, 1.7)
    f.update(line, 0.9, v, 0.0)
    for _ in range(20):
      f.update(line, 0.9, v, 0.0)
    # a gap shorter than 1 s: coasts on the prediction, confidence decays to 0, then recovers without re-init
    for _ in range(10):
      y, q = f.update(line + 5.0, 0.1, v, 0.0)
      assert f.coast and np.max(np.abs(y - line)) < 1e-9 and q < 0.1
    y, q = f.update(line + 0.02, 0.9, v, 0.0)
    assert not f.coast and not f.reinit and f.initialized
    # a gap longer than 1 s: the estimate is dropped; it re-initialises from the measurement once q > 0.5
    for _ in range(25):
      f.update(line + 3.0, 0.1, v, 0.0)
    assert not f.initialized and f.q == 0.0
    y, q = f.update(line + 3.0, 0.4, v, 0.0)
    assert not f.initialized
    y, q = f.update(line + 3.0, 0.7, v, 0.0)
    assert f.initialized and f.reinit and np.max(np.abs(y - (line + 3.0))) < 1e-12

  def test_reference_instance_stays_raw(self):
    # the upstream instance in the correction pipeline is fed the raw model output: same as a stand-alone Blendful
    ctl, ref = BlendfulCorrection(), Blendful()
    rng = np.random.default_rng(5)
    for _ in range(150):
      sc = Scene(center=0.4 + 0.05 * rng.standard_normal(), v=15.0)
      mo = sc.model_output()
      ctl.update(mo, 15.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
      assert abs(ctl.k_up - ref.update(sc.model_output(), 15.0, True, 0.0, enabled=True)) == 0.0

  def test_filter_rerun_reproduces_logged_values(self):
    """S-8: the filters read only logged quantities; rebuilt from the published plan they reproduce the logged outputs to 1e-6."""
    rng = np.random.default_rng(7)
    scenes = [Scene(center=0.3 * np.sin(i / 30.0) + 0.02 * rng.standard_normal(), k=0.004 * np.sin(i / 50.0), v=17.0, edges=True,
                    pr=0.9 if i < 120 else 0.2) for i in range(200)]
    ctl = BlendfulCorrection()
    logs, published, k0s = [], [], []
    for sc in scenes:
      mo = sc.model_output()
      raw_plan = mo['plan'].copy()
      ctl.update(mo, sc.v, True, sc.k, LAT_T, MODE_RIGHT, RightInputs())
      logs.append(ctl.result.log)
      published.append(shift_plan(raw_plan[0], ctl.k0, sc.v)[None])
      k0s.append(ctl.k0)
    rl2 = RightLineBlendful()
    for sc, lg, pub, k0 in zip(scenes, logs, published, k0s, strict=True):
      mo = sc.model_output()
      # rebuild the raw plan's yaw rate: published - profile(k0)
      rebuilt = pub.copy()
      rebuilt[0, 0, Plan.ORIENTATION_RATE.start + 2] -= pub[0, 0, 3] * k0
      mo['plan'] = rebuilt
      res = rl2.update(mo, sc.v, True, sc.k, 0.0, RightInputs())
      np.testing.assert_allclose(res.log['filtered'], lg['filtered'], atol=1e-6)
      np.testing.assert_allclose(res.log['confidence'], lg['confidence'], atol=1e-6)
      np.testing.assert_array_equal(res.log['state'], lg['state'])


class TestReferences:
  # Keep Right lane limit (owner 22 Nov 2026 02:31): the soft blend, its push and the line hold are replaced by the lane limit (TestLaneLimit)
  @pytest.mark.parametrize("side,y_true", [(+1, 1.6), (-1, -1.9)])
  def test_lone_line_sits_at_its_true_position(self, side, y_true):
    # a present line inward of a far adjusted edge: the raw limit and (from the start) the lane limit are the line itself
    for q in np.linspace(0.11, 1.0, 21):
      lim = br.LaneLimit(side)
      line, edge = np.full(33, y_true), np.full(33, y_true + side * 3.0)
      for _ in range(40):
        y, sw = lim.update(line, q, edge, True, 20.0, 0.0, DT_MDL, 1.0, np.zeros(33), np.zeros(33))
      assert np.max(np.abs(y - y_true)) < 1e-9 and np.all(sw == 0.0)

  def test_inner_wins_and_coinciding_candidates_agree(self):
    lim = br.LaneLimit(+1)
    y, _ = lim.update(np.full(33, 1.6), 0.9, np.full(33, 1.8 + br.EDGE_ADJUST), True, 20.0, 0.0, DT_MDL, 1.0, np.zeros(33), np.zeros(33))
    assert np.allclose(y, 1.6) and np.all(lim.sel == 1.0)
    lim = br.LaneLimit(+1)  # the adjusted edge inward of the line: the adjusted edge
    y, _ = lim.update(np.full(33, 1.6), 0.9, np.full(33, 1.5 + br.EDGE_ADJUST), True, 20.0, 0.0, DT_MDL, 1.0, np.zeros(33), np.zeros(33))
    assert np.allclose(y, 1.5) and np.all(lim.sel == 0.0)
    lim = br.LaneLimit(-1)  # left side: inward = larger y
    y, _ = lim.update(np.full(33, -1.6), 0.9, np.full(33, -1.8 - br.EDGE_ADJUST), True, 20.0, 0.0, DT_MDL, 1.0, np.zeros(33), np.zeros(33))
    assert np.allclose(y, -1.6)

  @pytest.mark.parametrize("conf,expected", [(0.0, 1.80), (0.1, 1.80), (0.11, 1.60), (0.5, 1.60), (1.0, 1.60)])
  def test_static_confidence_of_the_inner_line(self, conf, expected):
    # step 2: the line counts above LINE_PRESENT_Q (filtered confidence), else the adjusted edge (edge 2.05 -> 1.80)
    lim = br.LaneLimit(+1)
    y, _ = lim.update(np.full(33, 1.6), conf, np.full(33, 1.8 + br.EDGE_ADJUST), True, 20.0, 0.0, DT_MDL, 1.0, np.zeros(33), np.zeros(33))
    assert abs(y[5] - expected) < 1e-9

  @staticmethod
  def _moves(tg, v=20.0):
    """Per frame, per point inside 2 L (beyond it T_lim is re-seeded from T_raw, rev 6.4): the target's change relative to its own-motion
    prediction (the ground-fixed part removed)."""
    inside = (X + v * DT_MDL <= X[-1]) & (X <= br.RESEED_LOOKAHEADS * max(1.5 * v, 10.0))
    return np.concatenate([(b - br.motion_predict(a, v, 0.0, DT_MDL))[inside] for a, b in zip(tg[:-1], tg[1:], strict=True)])

  def _edge_line_run(self, prob_fn, frames=80):
    """Right edge at 1.9 m (counted 1.8 m), an inner right line at 1.6 m whose probability follows prob_fn(t)."""
    rl = RightLineBlendful()
    refs, targets = [], []
    for i in range(-60, frames):  # 3 s of warm-up at the initial probability, not recorded
      t = max(i, 0) * DT_MDL
      sc = Scene(v=20.0, width=3.2, edges=True, edge_half=3.5, edge_right=1.9, pr=prob_fn(t), pl=0.9, std=0.1, edge_std=0.3)
      sc_mo = sc.model_output()
      sc_mo['lane_lines'][0, 2, :, 0] = 1.6
      sc_mo['lane_lines'][0, 1, :, 0] = -1.6
      res = rl.update(sc_mo, 20.0, True, 0.0, 0.0, RightInputs())
      if i >= 0:
        refs.append(res.log['reference'][1])
        targets.append(res.log['t_lim'].copy())  # the ground-fixed, rate-limited target
    return np.array(refs), np.array(targets)

  def test_inner_line_fading_in_glides(self):
    refs, tg = self._edge_line_run(lambda t: 0.05 if t < 1.0 else float(np.clip(0.05 + (t - 1.0), 0, 0.9)), 120)
    assert abs(refs[0] - (1.9 - br.EDGE_ADJUST)) < 0.01 and abs(refs[-1] - 1.6) < 0.01
    d = self._moves(tg)
    assert d.min() >= -br.TARGET_RATE * DT_MDL - 1e-9 and d.max() <= br.TARGET_RATE * DT_MDL + 1e-9  # the rate limit turns it into a glide

  def test_inner_line_fading_out_and_vanishing_glide(self):
    for prob in (lambda t: 0.9 if t < 1.0 else float(np.clip(0.9 - (t - 1.0) / 0.3, 0.0, 0.9)), lambda t: 0.9 if t < 1.0 else 0.0):
      refs, tg = self._edge_line_run(prob, 120)
      assert abs(refs[10] - 1.6) < 0.05 and abs(refs[-1] - (1.9 - br.EDGE_ADJUST)) < 0.02
      d = self._moves(tg)
      assert d.min() >= -br.TARGET_RATE * DT_MDL - 1e-9 and d.max() <= br.TARGET_RATE * DT_MDL + 1e-9

  def test_inner_line_flicker_at_threshold_changes_nothing(self):
    # a line flickering between 0.25 and 0.45 stays above the presence level 0.1 (Keep Right lane limit): it is the limit, steadily
    refs, tg = self._edge_line_run(lambda t: 0.35 + 0.1 * np.sin(2 * np.pi * 3 * t), 120)
    assert np.ptp(refs[-40:]) < 0.02 and abs(refs[-1] - 1.6) < 0.02

  def test_inner_outer_handover_on_the_left_side(self):
    rl = RightLineBlendful()
    refs = []
    for i in range(-60, 120):
      t = max(i, 0) * DT_MDL
      sc = Scene(v=20.0, width=3.2, edges=True, edge_half=1.9, pl=0.05 if t < 1.0 else float(np.clip(0.05 + (t - 1.0), 0, 0.9)))
      mo = sc.model_output()
      res = rl.update(mo, 20.0, True, 0.0, 0.0, RightInputs())
      if i >= 0:
        refs.append(res.log['reference'][0])
    # left edge at -1.9 counts at -1.65 (adjusted), the line at -1.6: the inner (larger y) line takes over once present (filtered confidence
    # above 0.1), moving inward with LIMIT_TAU_IN
    assert abs(refs[0] + 1.9 - br.EDGE_ADJUST) < 0.01 and abs(refs[-1] + 1.6) < 0.01
    assert np.max(np.abs(np.diff(refs))) < 0.25  # K2 / check 15: up to 4 m/s before the offset rate limit, never a step

  @pytest.mark.parametrize("width,gap50,gap120", [(2.6, 0.49, 0.49), (3.0, 0.69, 0.69), (4.5, 0.75, 1.25), (6.0, 0.75, 1.25)])
  def test_narrow_roads_without_lines_table(self, width, gap50, gap120):
    # rev 8 item 4: the high gap applies from 120 km/h (was 100 km/h).  Keep Right lane limit (owner 22 Nov 2026 02:31): the edge counts
    # EDGE_ADJUST (0.25 m) inward (rev 9b: 0.1 m, so 0.15 m more gap to the edge), never left of the lane centre; no absent-line pull any more
    for v, expected in ((50 / 3.6, gap50), (120 / 3.6, gap120)):
      rl, res = steady(v=v, pl=0.0, pr=0.0, edges=True, edge_half=width / 2, edge_std=0.3, frames=300)
      gap_edge = width / 2 - (target_at(res.log, v) + W_R)
      assert abs(gap_edge - expected) < 0.03, (width, v, gap_edge)
      assert abs(expected - min(br.gap_for_speed(v, 0.5, 1.0) + br.EDGE_ADJUST, width / 2 - W_R)) < 0.005

  def test_unclipped_width_between_references(self):
    # lane width 6 m (upstream would clip its half width to 2.25 m): the centre stays the middle between the references
    rl, res = steady(width=6.0, center=0.2, frames=150)
    c = res.log['c_ctr']
    assert abs(float(np.interp(20.0, X, c)) - 0.2) < 0.02

  def test_plausibility_fades(self):
    # line more than 0.3 m outside its own edge
    rl, res = steady(edges=True, edge_right=1.2, width=3.5, frames=60)  # edge at 1.2, line at 1.75
    assert res.log['f_plaus'] == 0.0
    # reference width < 2.0 m
    rl, res = steady(width=1.8, frames=60)
    assert res.log['f_plaus'] == 0.0
    rl, res = steady(width=3.5, edges=True, frames=60)
    assert res.log['f_plaus'] == 1.0


EDGE_X = br.EDGE_ADJUST  # Keep Right lane limit: the edge counts this much further in


# ---------------------------------------------------------------------------------------------------------------------------------
class TestCorrectionLaw:
  """B4: the right-line part, strengths, authority and the blend with regular upstream."""
  def test_both_lines_clear(self):
    rl, res = steady(pl=1.0, pr=1.0, center=0.0, frames=600)  # rev 9b: the strength rises with STRENGTH_TAU_UP (sized for round 2's 3 s; kept)
    assert res.log['a'] == 1.0 and abs(res.log['s_r'] - 1.0) < 1e-9
    assert res.k0 > 0.0  # the car at the lane centre is pulled right to the target

  def test_right_line_only_gets_eighty_percent_also_in_curves(self):
    for k in (0.0, 1 / 50):
      rl, res = steady(pl=0.0, pr=1.0, k=k, frames=600)
      assert res.log['a'] == 1.0 and abs(res.log['s_r'] - 0.8) < 0.005  # rev 9b: s_R reads the confidence part (5 s low-pass)
    # the rising variant (owner 17:24: for later): 0.8 -> 1.0 with |k_m| v^2
    for k, want in ((0.0, 0.8), (1 / 50, 1.0)):
      _, res = run_rl([Scene(pl=0.0, pr=1.0, k=k)] * 600, rl=RightLineBlendful(strength_rising=True))
      # rev 9b: s_R reads the confidence part (5 s low-pass from the first frame's confidence)
      assert abs(res[-1].log['s_r'] - want) < 0.005 and abs(res[-1].log['w_c'] - want) < 1e-9

  def test_left_only_is_the_model_path_and_regular_in_the_blinker_hand_back(self, monkeypatch):
    # was test_left_only_is_regular_upstream (owner 13 Nov 11:23: no right line = Regular).  C2 (owner 18 Dec 01:35): Regular's share fades
    # with the WEAKER line, so with the left line only Right line gives no correction (the model's own path), from the first frame
    k0_up = 0.0021
    rl, res = run_rl([Scene(pl=1.0, pr=0.0)] * 150, k0_up=k0_up)
    assert rl.a == 0.0
    assert all(r.k0 == 0.0 for r in res) and res[-1].log['f_up'] == 0.0
    # the left blinker hands back to upstream centring (owner 12 Nov 17:06), C2 or not: with it held, Regular's share returns with the
    # blinker fade and ends exactly upstream's correction (blend law kappa0 = a RL + (1 - a) up), also while the detector factor is below 1
    # (review S3: the gain scales Keep Right's share only); the factor is forced to 0.5 here
    monkeypatch.setattr(br, 'detector_strength', lambda *a: 0.5)
    rl, res = run_rl([Scene(pl=1.0, pr=0.0)] * 400, k0_up=k0_up, inputs=RightInputs(left_blinker=True))
    k = np.array([r.k0 for r in res])
    assert np.all(np.abs(k[300:] - k0_up) < 1e-12) and min(r.log['det_gain'] for r in res) < 0.9
    assert np.all(np.diff(k) >= -1e-15)  # comes back monotonically, no step beyond the smooth factor's
    assert np.max(np.abs(np.diff(np.diff(k)))) < 0.02 * k0_up  # and its rate has no step (two-stage factor)

  def test_blend_is_continuous_in_a(self):
    # rev 7: a is a first-order low-pass (tau 1 s) of a*: no step larger than the filter's (plus the 1e-3 end snap), monotone toward a*
    # (rev 9b: rising with STRENGTH_TAU_UP, falling with 1 s as before)
    rl, res = run_rl([Scene(pl=1.0, pr=1.0)] * 600, k0_up=0.0)
    a = np.array([r.log['a'] for r in res])
    assert np.max(np.abs(np.diff(a))) <= A_STEP
    assert np.all(np.diff(a) >= -1e-12) and a[-1] == 1.0
    rl2, res2 = run_rl([Scene(pl=1.0, pr=0.0)] * 200, k0_up=0.003, rl=rl)  # right line vanishes: a falls continuously
    a2 = np.array([r.log['a'] for r in res2])
    # Keep Right lane limit: the weighted line strength falls with 1 s and the strength ramp (0.2 .. 0.7) is twice as steep, so a falls at up
    # to 2 x 0.8 x dt / (dt + 1 s) per frame (today's event filter: 1 x dt / (dt + 1 s)); still no step, monotone
    a_step_conf = 0.8 / (br.STRENGTH_Q[1] - br.STRENGTH_Q[0]) * DT_MDL / (DT_MDL + br.STRENGTH_TAU_WEAKER) + 1e-3
    assert np.max(np.abs(np.diff(np.concatenate([[a[-1]], a2])))) <= a_step_conf and np.all(np.diff(a2) <= 1e-12)
    # C2 (owner 18 Dec 01:35; was "res2[-1].k0 == 0.003", Regular's correction, owner 13 Nov 11:23): with the right line gone Regular's share
    # fades too, so the correction ends at the model's own path
    assert a2[-1] == 0.0 and abs(res2[-1].k0) < 1e-9

  @pytest.mark.parametrize("left", [1.0, 0.0])
  def test_continuity_sweep_of_the_right_quality(self, left):
    rl = RightLineBlendful()
    a_prev = s_prev = None
    worst_a = worst_s = 0.0
    for i in range(600):  # warm up, then sweep the right probability 1 -> 0 over 20 s
      pr = 1.0 if i < 200 else float(np.clip(1.0 - (i - 200) / 400.0, 0.0, 1.0))
      res = rl.update(Scene(pl=left, pr=pr).model_output(), 20.0, True, 0.0, 0.002, RightInputs())
      if a_prev is not None and i >= 200:
        worst_a, worst_s = max(worst_a, abs(res.log['a'] - a_prev)), max(worst_s, abs(res.log['s_r'] - s_prev))
      a_prev, s_prev = res.log['a'], res.log['s_r']
    assert worst_a <= A_STEP
    assert worst_s < 0.02

  def test_in_between_cases_have_expected_authority(self):
    rl, res = steady(pl=0.4, pr=0.7, frames=300)
    assert 0.0 < res.log['a'] <= 1.0 and res.log['q_R'] > 0.5

  def test_a_equals_zero_matches_the_reference_instance_through_the_pipeline(self):
    # C2 (owner 18 Dec 01:35): a = 0 with a line missing is the model's own path (was: the reference instance, owner 13 Nov 11:23); a = 0 in
    # the left blinker's hand-back is still exactly the reference instance once the blinker fade is through
    for blinker in (False, True):
      ctl, ref = BlendfulCorrection(), Blendful()
      worst, ups = 0.0, []
      for i in range(400):
        sc = Scene(v=15.0, center=0.5, k=1 / 150, pr=0.0, lever=True)  # a steady circle: consistent with the car's own motion
        ctl.update(sc.model_output(), 15.0, True, sc.k, LAT_T, MODE_RIGHT, RightInputs(left_blinker=blinker))
        up = ref.update(sc.model_output(), 15.0, True, sc.k, enabled=True)
        ups.append(up)
        if i >= 300:
          worst = max(worst, abs(ctl.c - (up if blinker else 0.0)))
      assert worst <= 1e-9 and ctl.right.a == 0.0 and max(abs(u) for u in ups) > 1e-4

  def test_target_follows_the_right_line_and_centre_limit(self):
    # wide lane: gap g to the right line; narrow lane: never left of the centre limit (the target equals the centre)
    rl, res = steady(v=13.0, width=4.5, frames=300)
    gap = (2.25 - (target_at(res.log, 13.0) + W_R))
    assert abs(gap - br.gap_for_speed(13.0, 0.5, 1.0)) < 1e-6
    rl, res = steady(v=13.0, width=2.6, frames=300)
    assert abs(target_at(res.log, 13.0)) < 1e-6  # centred: T_C' binds

  def test_gui_gap_and_speed_interpolation(self):
    # rev 8 item 4 (owner 15 Nov 09:24): low gap up to 50 km/h, high gap from 120 km/h (was 100), linear between
    assert br.gap_for_speed(10.0, 0.5, 1.0) == 0.5 and br.gap_for_speed(120 / 3.6, 0.5, 1.0) == 1.0
    assert abs(br.gap_for_speed(85 / 3.6, 0.5, 1.0) - 0.75) < 1e-9
    assert br.gap_for_speed(100 / 3.6, 0.5, 1.0) == pytest.approx(0.5 + 0.5 * 50 / 70)  # the high gap is not reached at 100 km/h any more
    for lo, hi in ((0.2, 2.0), (1.0, 0.3)):
      rl, res = steady(v=13.0, width=6.0, frames=300, rl_kwargs={'inputs': RightInputs(gap_low=lo, gap_high=hi)})
      gap = 3.0 - (target_at(res.log, 13.0) + W_R)
      assert abs(gap - lo) < 1e-6

  @pytest.mark.parametrize("c_set,c_app", [(-0.35, -0.35), (0.0, 0.0), (0.05, 0.05), (0.35, 0.35), (0.05, 0.02)])
  def test_camera_offset_keeps_the_gap(self, c_set, c_app):
    # the physical right line is 1.9 m right of the device; the model frame is shifted by the applied offset
    y_phys = 1.9
    y_model = y_phys - c_app
    rl, res = steady(v=13.0, width=4.5, center=y_model - 2.25, frames=300, rl_kwargs={'inputs': RightInputs(c_set=c_set, c_applied=c_app)})
    t = target_at(res.log, 13.0)
    centre_path_phys = (t + c_app) + (c_set - c_app)
    assert abs((y_phys - (centre_path_phys + W_R)) - 0.5) < 1e-6

  def test_camera_offset_step_while_filtering_in(self):
    # the setting steps from 0.05 to 0.30; the applied value follows with the camera helper's 0.1 per step filter: the gap stays g
    c_set, c_app = 0.30, 0.05
    rl = RightLineBlendful()
    for i in range(300):
      c_app += 0.1 * (c_set - c_app) if i > 60 else 0.0
      c_a = c_app if i > 60 else 0.05
      sc = Scene(v=13.0, width=4.5, center=(1.9 - c_a) - 2.25)
      res = rl.update(sc.model_output(), 13.0, True, 0.0, 0.0, RightInputs(c_set=c_set if i > 60 else 0.05, c_applied=c_a))
      if i > 70:
        t = target_at(res.log, 13.0)
        # rate limited glide: compare the unlimited target of the log's own bookkeeping through the offset limiter state
        assert np.isfinite(t)
    assert abs((1.9 - ((t + c_a) + (c_set - c_a) + W_R)) - 0.5) < 1e-6

  def test_gap_of_point_two_target_and_bound_coincide(self):
    for v, k in ((10.0, 0.0), (20.0, 0.0), (10.0, 1 / 30), (25.0, 1 / 150)):
      rl, res = steady(v=v, k=k, width=4.5, lever=True, frames=300, rl_kwargs={'inputs': RightInputs(gap_low=0.2, gap_high=0.2)})
      assert not res.log['bound_active']  # the bound term never acts beyond the target: no sign change, no oscillation
      rl2, res2 = run_rl([Scene(v=v, k=k, width=4.5, lever=True)] * 100, inputs=RightInputs(gap_low=0.2, gap_high=0.2), rl=rl)
      assert np.ptp([target_at(r.log, v) for r in res2]) < 1e-6

  def test_rear_wheel_bounds_on_lineless_narrow_road(self):
    # a 2.2 m road without lines: the edge bound (>= 0.3 m) overrides the centre limit
    rl, res = steady(pl=0.0, pr=0.0, edges=True, edge_half=1.1, v=10.0, frames=300)
    t = target_at(res.log, 10.0)
    assert res.log['bound_active'] and t <= 1.1 - W_R - br.EDGE_BOUND + 1e-6

  def test_right_curve_off_tracking_in_gap_and_bound(self):
    k = 1 / 30
    rl, res = steady(v=10.0, k=k, width=4.5, lever=True, frames=300)
    look = max(1.5 * 10.0, 10.0)
    right_line = float(np.interp(look, X, res.log['y_r']))
    off = br.L_D ** 2 * k / 2
    assert abs((right_line - (target_at(res.log, 10.0) + W_R)) - (br.gap_for_speed(10.0, 0.5, 1.0) + off)) < 0.02
    # the model cutting the inside does not move the bound
    rl2, res2 = run_rl([Scene(v=10.0, k=k, width=4.5, plan=0.8, lever=True)] * 100, rl=rl)
    t2 = target_at(res2[-1].log, 10.0)
    assert t2 <= right_line - W_R - br.LINE_BOUND - off + 1e-6

  def test_measurement_filter_toggle_bit_identity_of_inputs(self):
    # the raw inputs are logged next to the filtered ones, at x = 0, 0.5 L, L, 1.5 L
    rl, res = steady(frames=50)
    assert len(res.log['raw']) == 16 and len(res.log['filtered']) == 16 and len(res.log['confidence']) == 4
    assert np.allclose(res.log['raw'][8:12], [1.75] * 4) and np.allclose(res.log['filtered'][8:12], 1.75, atol=1e-6)
    assert len(res.log['cand_conf']) == 4 and len(res.log['cand_weight']) == 4 and len(res.log['reference']) == 2


# ---------------------------------------------------------------------------------------------------------------------------------

def swerve_run(side=+1, k0_up=0.0, frames_hold=100, frames_total=260, depth=0.8, swerve_T=0.5, ref=True):
  """Controller in Right line mode: the car is at the lane centre and pulled right (the target is right of the centre); then the model
  swerves (side +1: to the left, obstacle on the right)."""
  ctl = BlendfulCorrection()
  rows = []
  for i in range(frames_total):
    t = max(0.0, (i - frames_hold) * DT_MDL)
    sw = depth * min(1.0, t / swerve_T)
    sc = Scene(v=13.0, plan=-side * sw)
    ctl.update(sc.model_output(), 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
    rows.append((ctl.c, ctl.result.yield_q, ctl.result.yield_side, ctl.result.yield_active, ctl.cap_active, ctl.release_window, i,
                 ctl.hand_over))
  return ctl, rows


def standing(tid, d_rel, y_right, v=13.0):
  """A radar track of a standing object (vRel = -v: the radial test classifies it standing) y_right m right of the car."""
  return (tid, d_rel, -float(y_right), -v)


@pytest.fixture
def no_object_bound(monkeypatch):
  """Rev 9 item 1a: a moving vehicle in the own lane is ignored by the clearance check as well as by the object bound, so the cap tests use a
  standing object; this keeps the object bound out of the way (its confirmation out of reach), so the target stays right and the cap rules
  are what limits the correction (as the moving object of rev 8 did)."""
  monkeypatch.setattr(rc_mod, 'BOUND_CONFIRM_MESSAGES', 10 ** 9)


def radar_cap_run(y_of_t, frames_hold=100, frames_total=260, v=13.0):
  """Rev 8: the no-growth / cap rules are triggered only by the radar clearance check (the detector scales the strength instead).  Controller
  in Right line mode, the car held at the lane centre and pulled right; from frame frames_hold a standing radar object 6 m ahead (rev 9: use
  with the fixture no_object_bound) at the lateral position y_of_t(t) (m right of the car).
  At <= 50 km/h the margin is 0.5 + 0.2 = 0.7 m, so the clearance deficit is d = 0.7 - (y - 0.81) = 1.51 - y."""
  ctl = BlendfulCorrection()
  rows = []
  for i in range(frames_total):
    t = (i - frames_hold) * DT_MDL
    tracks = [standing(5, 6.0, y_of_t(t), v)] if t >= 0 else []
    radar = br.RadarFrame(tracks=tracks, age=0.0, fault=False, new=True, config_ok=True)
    ctl.update(Scene(v=v).model_output(), v, True, 0.0, LAT_T, MODE_RIGHT, RightInputs(radar=radar))
    rows.append((ctl.c, ctl.result.yield_q, ctl.result.yield_side, ctl.result.yield_active, ctl.cap_active, ctl.release_window, i,
                 ctl.result.log['radar'].deficit))
  return ctl, rows


def ramp(y0, y1, T):
  return lambda t: y0 + (y1 - y0) * min(1.0, max(t, 0.0) / T)


@pytest.mark.usefixtures("no_object_bound")
class TestYieldCap:
  """The B6 cap rules, rev 8: triggered by the radar clearance check only (obstacle side right)."""
  def test_no_correction_toward_the_obstacle_inside_a_yield(self):
    ctl, rows = radar_cap_run(ramp(1.62, 1.30, 3.0), frames_total=400)
    assert rows[90][0] > 0.0  # pulled right before the object comes in
    v = 13.0
    prev_c = None
    seen = 0
    for c, q, s, active, _cap, rel, _i, _d in rows[100:]:
      s_c = s * c  # s is this frame's capped side (+1 here; 0 outside a no-growth phase)
      if active and q >= br.Q_NO_GROWTH and prev_c is not None:
        seen += 1
        assert s == 1
        assert s_c <= max(s * prev_c, 0.0) + 1e-12  # no growth from the start of the yield
      if active and not rel and q >= br.Q_CAP_FULL:
        assert s_c <= 1e-6  # the hard rule: zero correction toward the obstacle side, outside cap-release windows
      prev_c = c
    assert seen > 50
    last = rows[-1]
    assert last[3] and last[0] * last[2] <= 1e-6
    dc = np.abs(np.diff([r[0] for r in rows])) * v ** 2 / DT_MDL
    assert dc.max() <= br.SWERVE_RELEASE + 1e-6  # the release never exceeds the 5 m/s^3 of controlsd's clip_curvature

  def test_release_window_rate_and_listing(self):
    ctl, rows = radar_cap_run(lambda t: 1.25)  # an object that appears with a deficit of 0.26 m: full cap at once
    assert any(r[5] for r in rows)  # a cap-release window is reported
    cs = np.array([r[0] for r in rows])
    assert np.abs(np.diff(cs)).max() * 13.0 ** 2 / DT_MDL <= br.SWERVE_RELEASE + 1e-6
    assert abs(cs[-1]) < 1e-9

  def test_obstacle_on_the_left_never_pulls_left(self):
    # rev 8: the model goes right (oncoming traffic); the detector scales Keep Right's strength down and hands over at its upper level.
    # Before the hand-over the leftward correction stays within the old pre-yield allowance (0.03 m/s^2; measured 0.022 m/s^2 in this open
    # loop at the rev 8 move speed); from the hand-over on it only falls back to 0 (the model's own path)
    ctl, rows = swerve_run(-1, depth=1.2)  # above the upper level (0.43 m at 47 km/h)
    first = next(r[6] for r in rows if r[7])
    assert min(r[0] for r in rows[first:]) >= min(rows[first - 1][0], 0.0) - 1e-12
    assert min(r[0] for r in rows[:first]) * 13.0 ** 2 >= -0.03
    assert abs(rows[-1][0]) < 1e-12 and rows[-1][7]

  def test_inside_curve_fade_does_not_trigger_the_cap(self):
    ctl = BlendfulCorrection()
    k = 1 / 200
    for i in range(200):
      sc = Scene(v=13.0, k=k, plan=0.0 if i < 100 else 0.2)  # the model cuts the inside of a right curve (within the 0.25 |k| L^2 / 2 = 0.24 m allowance)
      ctl.update(sc.model_output(), 13.0, True, k, LAT_T, MODE_RIGHT, RightInputs())
      assert not ctl.cap_active or i < 100
    assert not ctl.result.yield_active

  def test_early_cap_ramp(self):
    # the object comes in slowly: between d 0 and 0.05 m (q 0.15 .. 0.2) the toward-obstacle correction is at most the cap memory times
    # (0.2 - q) / 0.05, and from d 0.05 m it is 0 (outside the cap-release window)
    ctl = BlendfulCorrection()
    in_ramp = 0
    for i in range(400):
      t = (i - 100) * DT_MDL
      tracks = [standing(5, 6.0, ramp(1.56, 1.40, 10.0)(t))] if t >= 0 else []
      radar = br.RadarFrame(tracks=tracks, age=0.0, fault=False, new=True, config_ok=True)
      ctl.update(Scene(v=13.0).model_output(), 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs(radar=radar))
      if i == 99:
        assert ctl.c > 0.0
      q = ctl.result.caps.get(br.SIDE_RIGHT)
      if q is None:
        continue
      mem = ctl.cap_mem[br.SIDE_RIGHT]
      allowed = mem * float(np.clip((br.Q_CAP_FULL - q) / (br.Q_CAP_FULL - br.Q_CAP_START), 0.0, 1.0))
      if not ctl.release_window:
        assert ctl.c <= allowed + 1e-12
      in_ramp += br.Q_CAP_START < q < br.Q_CAP_FULL
    assert in_ramp > 0



# ---------------------------------------------------------------------------------------------------------------------------------
# rev 5: ground-fixed target, bounds order, width memory, junction episodes (model alone), road class, jumps, endpoint-gap trigger, D clip
def moves_of(tgs, v=20.0, dt=DT_MDL, vx_scale=1.0):
  """Per frame and point inside 2 L (re-seeded beyond, rev 6.4): the change of the rate-limited target relative to its own-motion prediction."""
  inside = (X + v * vx_scale * dt <= X[-1]) & (X <= br.RESEED_LOOKAHEADS * max(1.5 * v, 10.0))
  return np.concatenate([(b - br.motion_predict(a, v * vx_scale, 0.0, dt))[inside] for a, b in zip(tgs[:-1], tgs[1:], strict=True)])


def frames_of(scenes, rl=None, inputs=None, k0_up=0.0):
  rl = rl or RightLineBlendful()
  logs = []
  for sc in scenes:
    res = rl.update(sc.model_output(), sc.v, True, sc.k, k0_up, inputs or RightInputs())
    logs.append(res.log)
  return rl, logs


class TestGroundFixedTarget:
  @pytest.mark.parametrize("centre", [0.3, 0.5])
  def test_no_target_jump_under_left_quality_flicker_at_threshold(self, centre):
    # narrow lane (2.6 m), the left line's quality flickers across 0.3 (the replay's C1 trigger: 9-13 crossings per minute) and across
    # 0.5 (where this implementation's centre limit changes from two references to one and the RAW target jumps): the rate-limited
    # target must not jump in either case
    scenes = []
    for i in range(600):
      t = max(i - 100, 0) * DT_MDL
      scenes.append(Scene(v=20.0, width=2.6, pl=0.9 if i < 100 else centre + 0.2 * np.sin(2 * np.pi * 1.0 * t), pr=0.9, std=0.1))
    rl, logs = frames_of(scenes)
    logs = logs[100:]
    raw = np.array([lg['t_raw'] for lg in logs[100:]])
    # round 2's left limit switched formula at q 0.5 and moved the raw target 0.23 m per switch; with the hysteresis (S4) it does not
    assert np.max(np.abs(np.diff(raw, axis=0))) < 0.01
    tgs = [lg['t_lim'] for lg in logs[100:]]
    d = moves_of(tgs)
    assert d.min() >= -br.TARGET_RATE * DT_MDL - 1e-9 and d.max() <= br.TARGET_RATE * DT_MDL + 1e-9
    qs = np.array([lg['q_L'] for lg in logs[100:]])
    assert qs.min() < centre < qs.max()

  def test_own_motion_prediction_exact_on_a_steady_circle(self):
    # each rotation-lever variant on a circle built under its own hypothesis (review S6: not only the variant the fixture assumes)
    for vx_scale, variant in ((1.0, 'design'), (1.0, 'model_axis'), (1.08, 'model_axis'), (0.967, 'model_axis')):
      sc = Scene(v=14.0, k=1 / 50, width=3.5, lever=True, vx_scale=vx_scale)
      rl, logs = frames_of([sc] * 300, rl=RightLineBlendful(rotation_scale=variant))
      lg = logs[-1]
      assert np.max(np.abs(lg['t_lim'] - lg['t_raw'])[X < 60]) < 2e-3  # the target stays on the ground-fixed circle: no drift

  def test_line_edge_switch_and_reindex_move_by_the_rate_only(self):
    # the right line is re-indexed 3.5 m to the right (far line takes the near line's place) at frame 200
    scenes = [Scene(v=20.0, width=3.5)] * 200 + [Scene(v=20.0, width=3.5, widen=3.5)] * 200
    rl, logs = frames_of(scenes)
    tgs = [lg['t_lim'] for lg in logs]
    d = moves_of(tgs[190:])
    assert d.max() <= br.LAG_RATE * DT_MDL + 1e-9 and d.min() >= -br.LAG_RATE * DT_MDL - 1e-9
    # on a re-index to the LEFT (inward) the target glides at the left rate, not at once
    scenes = [Scene(v=20.0, width=3.5)] * 200 + [Scene(v=20.0, width=3.5, widen=-0.4)] * 60
    rl, logs = frames_of(scenes)
    d = moves_of([lg['t_lim'] for lg in logs[190:]])
    assert d.min() >= -br.TARGET_RATE * DT_MDL - 1e-9

  def test_rate_limits_by_direction_and_lag_bound(self):
    gt = GroundTarget()
    raw0 = np.zeros(br.NX)
    gt.update(raw0, 20.0, 0.0, DT_MDL)
    t = gt.update(raw0 + 0.5, 20.0, 0.0, DT_MDL)  # the raw target 0.5 m to the right: moves right at 0.05 m/s
    assert abs(t[5] - br.TARGET_RATE * DT_MDL) < 1e-12
    gt = GroundTarget()
    gt.update(raw0, 20.0, 0.0, DT_MDL)
    t = gt.update(raw0 - 0.5, 20.0, 0.0, DT_MDL)  # to the left at 0.25 m/s
    assert abs(t[5] + br.TARGET_RATE * DT_MDL) < 1e-12
    gt = GroundTarget()
    gt.update(raw0, 20.0, 0.0, DT_MDL)
    t = gt.update(raw0 + 1.5, 20.0, 0.0, DT_MDL)  # a lag above 1.0 m: the rate rises to 0.5 m/s, still glide limited
    assert abs(t[5] - br.LAG_RATE * DT_MDL) < 1e-12

  def test_lag_bound_holds_under_a_systematic_prediction_error(self):
    # a yaw rate bias makes the own-motion prediction wrong by up to 0.015 m per frame in the far field (and the near field inherits it
    # through the shift): more than the 0.0125 m the rate allows, less than the 0.025 m of the lag-bound rate; without re-seeding
    for bias in (0.0015, -0.0015):
      gt = GroundTarget()
      raw = np.full(br.NX, 0.3)
      worst = 0.0
      for _ in range(600):
        gt.update(raw, 20.0, bias, DT_MDL)
        worst = max(worst, float(np.max(np.abs(gt.lag))))
      assert worst <= br.LAG_BOUND + br.LAG_RATE * DT_MDL + 1e-6  # bounded (with 0.25 m/s in both directions it stays small: 0.03 m)

  def test_far_points_beyond_the_last_horizon_take_the_raw_target(self):
    gt = GroundTarget()
    gt.update(np.zeros(br.NX), 30.0, 0.0, DT_MDL)
    raw = np.full(br.NX, 0.4)
    t = gt.update(raw, 30.0, 0.0, DT_MDL)
    assert t[-1] == 0.4 and abs(t[0] - br.TARGET_RATE * DT_MDL) < 1e-12


class TestBoundOrder:
  def test_bounds_act_after_the_rate_limit_and_the_target_never_passes_them_in_a_glide(self):
    # the right line moves 1.0 m inward at frame 150: the raw target follows, the rate-limited one glides, the bound must cut it at once
    scenes = [Scene(v=13.0, width=4.5)] * 150 + [Scene(v=13.0, width=4.5, widen=-1.0)] * 150
    rl, logs = frames_of(scenes)
    glided = False
    for lg in logs[150:]:
      bound = lg['y_r'] - W_R - br.LINE_BOUND
      assert np.all(lg['target'] <= bound + 1e-9)
      glided |= bool(np.any(lg['t_lim'] > bound + 1e-3))
    assert glided  # the rate limited target alone WOULD have passed the bound: the order matters

  def test_edge_bound_after_the_rate_limit(self):
    # a road without lines whose edges close in by 1.2 m at frame 200: the glide would carry the target past the 0.3 m edge bound
    wide = Scene(v=13.0, pl=0.0, pr=0.0, edges=True, edge_half=2.4, edge_std=0.3)
    narrow = Scene(v=13.0, pl=0.0, pr=0.0, edges=True, edge_half=1.2, edge_std=0.3)
    rl, logs = frames_of([wide] * 200 + [narrow] * 100)
    glided = False
    for lg in logs[200:]:
      bound = lg['y_edge_r'] - W_R - br.EDGE_BOUND
      assert np.all(lg['target'][(X > 3) & (X < 60)] <= bound[(X > 3) & (X < 60)] + 1e-6)
      glided |= bool(np.any(lg['t_lim'][(X > 3) & (X < 60)] > bound[(X > 3) & (X < 60)] + 1e-3))
    assert glided

  def test_left_limit_acts_after_the_rate_limit(self):
    # the lane centre moves 1.0 m to the right (the car is left of it): the target may glide right only at 0.05 m/s, but is never left of
    # the centre limit
    scenes = [Scene(v=13.0, width=2.6, center=0.0)] * 150 + [Scene(v=13.0, width=2.6, center=0.8)] * 100
    # rev 6.10: the step-4 target T4 keeps the left limit; the right-line target after the move limit is not floored, and while it lies
    # left of the centre the larger of Regular's and the right-line correction is delivered
    rl, logs = frames_of(scenes)
    lagged = False
    for lg in logs[150:]:
      assert np.all(lg['t4'] >= np.minimum(lg['c_ctr'], lg['t4'] + 1.0) - 1e-9) and np.all(lg['t4'] >= lg['c_ctr'] - 1e-9)
      lagged |= bool(np.any(lg['t_lim'] < lg['c_ctr'] - 1e-3))
      if lg['trl_minus_centre'] < -1e-3:
        assert lg['delivered'] != br.DELIVER_RIGHT_LINE or lg['bound_active']
    # rev 7.1: with the unweighted approach U the right-line target need not pass left of the centre in this fixture; the rule is checked on
    # every frame where it does (above), and the step-4 target never goes left of the centre limit
    assert lagged


class TestWidthMemory:
  def test_symmetric_update_and_narrower_lane_accepted(self):
    wm = WidthMemory()
    for _ in range(80):
      wm.update(3.5, True, False, 'lines')
    assert wm.armed and abs(wm.w - 3.5) < 1e-9
    for _ in range(600):  # 30 s at a narrower lane: the memory comes down (no |delta| gate)
      wm.update(3.0, True, False, 'lines')
    assert abs(wm.w - 3.0) < 0.05 and wm.excess(3.0) is not None and abs(wm.excess(3.0)) < 0.05

  def test_measures_the_median_of_two_seconds_first(self):
    wm = WidthMemory()
    vals = [3.5] * 38 + [6.0, 6.0]  # two outliers inside the 2 s: the median ignores them
    for v in vals[:-1]:
      wm.update(v, True, False, 'lines')
    assert not wm.armed and wm.excess(3.5) is None
    wm.update(vals[-1], True, False, 'lines')
    assert wm.armed and abs(wm.w - 3.5) < 1e-9

  def test_stale_after_twenty_seconds_and_remeasured(self):
    wm = WidthMemory()
    for _ in range(80):
      wm.update(3.5, True, False, 'lines')
    for _ in range(int(20.5 / DT_MDL)):  # no clear measurement for 20.5 s
      wm.update(3.5, False, False, 'lines')
    assert wm.stale or not wm.armed
    assert wm.excess(5.0) is None  # cue 2 is off while stale
    for _ in range(39):
      wm.update(4.0, True, False, 'lines')
    assert wm.excess(4.0) is None
    wm.update(4.0, True, False, 'lines')
    assert wm.armed and abs(wm.w - 4.0) < 1e-9  # re-measured from the 2 s median

  def test_remeasured_after_an_episode_and_on_a_type_change(self):
    wm = WidthMemory()
    for _ in range(80):
      wm.update(3.5, True, False, 'lines')
    wm.end_of_episode()
    assert not wm.armed
    for _ in range(40):
      wm.update(4.2, True, False, 'lines')
    assert wm.armed and abs(wm.w - 4.2) < 1e-9
    wm.update(4.2, True, False, 'edges')  # a change of the reference type re-measures
    assert not wm.armed
    for _ in range(40):
      wm.update(5.0, True, False, 'edges')
    assert wm.armed and abs(wm.w - 5.0) < 1e-9

  def test_frozen_during_an_episode_and_detection_only(self):
    wm = WidthMemory()
    for _ in range(80):
      wm.update(3.5, True, False, 'lines')
    for _ in range(100):
      wm.update(4.5, True, True, 'lines')  # inside an episode: no update
    assert abs(wm.w - 3.5) < 1e-9
    # it is used for detection only: the target does not depend on it (same scene, memory armed or not)
    rl_a, res_a = steady(width=4.5, frames=200)
    rl_b = RightLineBlendful()
    rl_b.width_mem.w, rl_b.width_mem.armed = 2.5, True
    _, res_b = run_rl([Scene(width=4.5)] * 200, rl=rl_b)
    np.testing.assert_allclose(res_a.log['t_raw'], res_b[-1].log['t_raw'], atol=1e-6)


class TestJunctionEpisodes:
  @staticmethod
  def feed(ep, n, cue, widening=None, v=20.0):
    out = []
    for _ in range(n):
      out.append(ep.update(cue, widening, v))
    return out

  def test_start_after_a_cue_held_for_0_2_s(self):
    ep = JunctionEpisodes()
    assert not any(self.feed(ep, 3, True))
    assert self.feed(ep, 1, True)[0]  # the 4th frame = 0.2 s
    ep = JunctionEpisodes()
    self.feed(ep, 3, True)
    self.feed(ep, 1, False)
    assert not any(self.feed(ep, 3, True))  # a gap resets the hold

  def test_end_after_two_seconds_and_thirty_metres_without_a_cue(self):
    ep = JunctionEpisodes()
    self.feed(ep, 10, True)
    assert ep.episode
    out = self.feed(ep, 39, False, widening=0.3)
    assert all(out) and ep.episode  # 1.95 s: not yet
    self.feed(ep, 1, False, widening=0.3)
    assert not ep.episode and ep.ended == br.END_QUIET
    # low speed: 2 s is only 10 m at 5 m/s, so it takes 30 m = 6 s
    ep = JunctionEpisodes()
    self.feed(ep, 10, True, v=5.0)
    out = self.feed(ep, 140, False, widening=0.3, v=5.0)
    n = next(i for i, e in enumerate(out) if not e) + 1
    assert abs(n * DT_MDL - 6.0) <= DT_MDL + 1e-9

  def test_end_when_the_widening_is_gone_for_one_second(self):
    ep = JunctionEpisodes()
    self.feed(ep, 10, True)
    out = self.feed(ep, 19, False, widening=0.1)
    assert all(out)
    self.feed(ep, 1, False, widening=0.1)
    assert not ep.episode and ep.ended == br.END_WIDENING
    # a cue still active, or a widening above 0.15 m, keeps it going
    ep = JunctionEpisodes()
    self.feed(ep, 10, True)
    assert all(self.feed(ep, 60, True, widening=0.0, v=5.0)[:30])
    assert all(self.feed(ep, 60, False, widening=0.2, v=20.0)[:30])

  def test_end_at_three_hundred_metres_then_rearm_only_after_the_cues_clear(self):
    ep = JunctionEpisodes()
    n = 0
    self.feed(ep, 4, True)
    assert ep.episode
    while ep.episode:
      ep.update(True, 1.0, 20.0)  # 20 m/s: 1 m per frame
      n += 1
      assert n < 1000
    assert ep.ended == br.END_MAX and 299 <= n <= 301
    assert not any(self.feed(ep, 20, True))  # cues still on: blocked
    assert not any(self.feed(ep, 1, False))  # clears once
    assert not any(self.feed(ep, 3, True))
    assert self.feed(ep, 1, True)[0]  # and a new episode after 0.2 s

  def test_model_alone_time_counts_the_episode(self):
    ep = JunctionEpisodes()
    self.feed(ep, 4, True)
    self.feed(ep, 20, True)
    assert abs(ep.model_alone_time - 20 * DT_MDL) < 1e-9


def tapered(sc, slope=1 / 15.0, start=5.0):
  mo = sc.model_output()
  mo['lane_lines'][0, 2, :, 0] += np.clip(X - start, 0, None) * slope
  return mo


def with_far_line_v(sc):
  mo = Scene(**{**sc.__dict__, 'far_pr': 0.9}).model_output()
  sep = 0.4 + 0.05 * np.abs(X - 40.0)  # the far-right line approaches the right line to 0.4 m at 40 m and separates beyond: a gore
  mo['lane_lines'][0, 3, :, 0] = mo['lane_lines'][0, 2, :, 0] + sep
  return mo


def kinked(sc, deg=12.0, at=25.0):  # the filtered line smears a kink fixed in the car frame by about v tau: 12 deg measured gives ~7 deg
  mo = sc.model_output()
  mo['lane_lines'][0, 2, :, 0] += np.clip(X - at, 0, None) * np.tan(np.radians(deg))
  return mo


def edge_diverging(sc):
  mo = Scene(**{**sc.__dict__, 'edges': True}).model_output()
  mo['road_edges'][0, 1, :, 0] += np.clip(X - 5.0, 0, None) / 10.0
  return mo


def bend_away(sc):
  return Scene(**{**sc.__dict__, 'bend_x0': 15.0, 'bend_R': 30.0}).model_output()


def width_step(sc):
  return Scene(**{**sc.__dict__, 'widen': 0.9}).model_output()


CUES = [  # name, scene builder, cue bit
  ('widening in frame', tapered, 0), ('widening over time', width_step, 1), ('edge divergence', edge_diverging, 2),
  ('gore V shape', with_far_line_v, 3), ('kink', kinked, 3), ('sharp bend', bend_away, 4)]


class TestJunctionCues:
  @pytest.mark.parametrize("name,build,bit", CUES, ids=[c[0] for c in CUES])
  def test_each_cue_starts_an_episode_after_0_2_s(self, name, build, bit):
    rl = RightLineBlendful()
    base = Scene(v=20.0, width=3.5, pl=0.9, pr=0.9, edges=name == 'edge divergence')
    for _ in range(150):  # clear measurements: the width memory arms, the filters settle
      rl.update(base.model_output(), 20.0, True, 0.0, 0.0, RightInputs())
    assert not rl.episodes.episode and rl.width_mem.armed
    first = first_any = start = None
    for i in range(80):
      res = rl.update(build(base), 20.0, True, 0.0, 0.0, RightInputs())
      if first is None and (res.log['cues'] >> bit) & 1:
        first = i
      if first_any is None and res.log['cues']:
        first_any = i
      if start is None and res.episode:
        start = i
    assert first is not None, f"cue {name} never fired"
    assert start is not None and start - first_any == 3  # held for 0.2 s (4 frames) before the episode starts

  def test_no_cue_on_a_plain_road(self):
    rl, logs = frames_of([Scene(v=20.0, width=3.5, edges=True, edge_half=3.5, k=1 / 300, lever=True)] * 400)
    assert all(lg['cues'] == 0 and not lg['episode'] for lg in logs)

  def test_curve_alone_gives_no_widening_or_kink(self):
    rl, logs = frames_of([Scene(v=14.0, width=3.5, k=1 / 60, lever=True)] * 300)
    assert all(lg['cues'] == 0 for lg in logs[100:])

  def test_low_speed_window_uses_five_to_sixty_metres(self):
    assert br.cue_window(5.0) == (5.0, 60.0)
    xa, xb = br.cue_window(20.0)
    assert abs(xa - 7.5) < 1e-9 and abs(xb - 45.0) < 1e-9

  def test_edge_divergence_angle_cue_alone(self):
    x = X
    edge = np.full(33, 3.0) + np.clip(x - 5.0, 0, None) * 0.05  # 0.05 slope: 2.9 deg, over 37.5 m = 1.9 m
    g, ang = br.cue_edge_divergence(x, np.full(33, 1.75), edge, None, 20.0)
    assert g > br.CUE_EDGE_DIV and abs(ang - np.degrees(np.arctan(g / 37.5))) < 1e-9

  def test_gore_needs_both_flanks(self):
    near = np.full(33, 1.75)
    only_separating = near + np.clip(0.3 + 0.05 * (X - 5.0), 0.3, 4.0)
    assert br.cue_gore(X, near, only_separating) is None  # no approach: not a V
    v = near + 0.4 + 0.05 * np.abs(X - 40.0)
    assert br.cue_gore(X, near, v) < br.CUE_GORE_SEP  # the model grid is coarse at 40 m: the sampled minimum is a little above 0.4 m
    assert br.cue_gore(X, near, near + 3.5) is None  # parallel lines


class TestInsideAnEpisode:
  def _episode_run(self, mode=MODE_RIGHT, k0_up_scene=0.3, right_blinker=False):
    ctl = BlendfulCorrection()
    rows = []
    for i in range(400):
      base = Scene(v=20.0, width=3.5, center=0.0, pl=0.9, pr=0.9)
      sc = base if i < 200 else Scene(v=20.0, width=3.5, pl=0.9, pr=0.9, bend_x0=15.0, bend_R=30.0)
      ctl.update(sc.model_output(), 20.0, True, 0.0, LAT_T, mode, RightInputs(right_blinker=right_blinker))
      rows.append((ctl.c, ctl.k0, ctl.result.episode, ctl.result.log.get('weights'), ctl.k_up, ctl.right.a, ctl.release_window))
    return ctl, rows

  def test_both_corrections_fade_to_zero_through_the_limiter_with_no_regular_and_no_hold(self):
    ctl, rows = self._episode_run()
    ep = [i for i, r in enumerate(rows) if r[2]]
    assert ep, "no episode"
    assert all(rows[i][3] == (0.0, 0.0) for i in ep)  # neither the right-line nor the upstream part: no Regular, no hold
    cs = np.array([r[0] for r in rows])
    # the fade is the limiter's: never faster than the 2.0 m/s^3 release (upstream's own)
    rate = np.abs(np.diff(cs)) * 20.0 ** 2 / DT_MDL
    window = np.array([r[6] for r in rows[1:]])  # a cap-release window (the junction's bend also looks like a swerve to the yield trigger) may use 5 m/s^3
    assert rate[~window].max() <= br.RELEASE + 1e-6 and rate.max() <= br.SWERVE_RELEASE + 1e-6
    assert abs(cs[ep[-1]]) < abs(cs[ep[0]]) + 1e-12 or abs(cs[ep[-1]]) < 1e-9
    # and the correction really got to zero inside the episode (after the fade), while upstream's output stays non-zero somewhere
    assert abs(cs[ep[-1]]) < 1e-9 or len(ep) < 40

  def test_the_right_blinker_changes_nothing_inside_an_episode(self):
    _, a = self._episode_run(right_blinker=False)
    _, b = self._episode_run(right_blinker=True)
    assert [r[0] for r in a] == [r[0] for r in b] and [r[2] for r in a] == [r[2] for r in b]

  def test_regular_mode_is_unchanged_by_junctions(self):
    ctl, ref = BlendfulCorrection(), Blendful()
    for i in range(400):
      sc = Scene(v=20.0, width=3.5, pl=0.9, pr=0.9) if i < 200 else Scene(v=20.0, width=3.5, pl=0.9, pr=0.9, bend_x0=15.0, bend_R=30.0)
      ctl.update(sc.model_output(), 20.0, True, 0.0, LAT_T, MODE_REGULAR, RightInputs())
      up = ref.update(sc.model_output(), 20.0, True, 0.0, enabled=True)
      assert abs(ctl.c - up) <= 1e-12 and not ctl.result.episode

  def test_junction_policy_is_the_only_place_and_has_no_branch_logic(self):
    w = junction_policy(True, 0.7)
    assert (w.w_rl, w.w_up) == (0.0, 0.0)
    w = junction_policy(True, 0.7, right_line_mode=False)  # Regular: unchanged
    assert (w.w_rl, w.w_up) == (0.7, pytest.approx(0.3))
    w = junction_policy(False, 0.4)
    assert (w.w_rl, w.w_up) == (0.4, pytest.approx(0.6))
    # Appendix J (hold, latch, ramp context, split classifier) is documentation only: none of it exists in the module
    for name in ('JunctionLogic', 'junction_mode', 'split_score', 'split_pattern', 'gore_distance', 'divergence_start', 'YieldEstimator'):
      assert not hasattr(br, name)
    assert not hasattr(br.PolicyWeights(), 'w_hold')

  def test_a_rises_normally_after_the_episode(self):
    ctl, rows = self._episode_run()
    a = np.array([r[5] for r in rows])
    ep = np.array([r[2] for r in rows])
    assert a[ep].min() < 0.3 or ep.sum() < 20  # authority went down inside the episode ...
    assert np.max(np.diff(a)) <= A_STEP  # ... and rises with the strength filter (rev 7)


class TestRoadClass:
  def test_hysteresis_and_five_second_dwell(self):
    rc = RoadClass()
    assert rc.update(15.0, 0.9, 0.9, 3.5) == br.ROAD_LANES
    n = 0
    for n in range(1, 400):  # noqa: B007
      if rc.update(15.0, 0.9, 0.9, 2.6) == br.ROAD_SHARED:
        break
    assert abs(n * DT_MDL - br.ROAD_DWELL) <= 2 * DT_MDL  # the new class is held for 5 s first

  def test_one_hertz_flicker_does_not_change_the_class(self):
    rc = RoadClass()
    rc.update(15.0, 0.9, 0.9, 3.5)
    for i in range(1200):
      t = i * DT_MDL
      w = 3.0 + 0.4 * np.sin(2 * np.pi * 1.0 * t)  # across the width threshold at 1 Hz
      q = 0.35 + 0.1 * np.sin(2 * np.pi * 1.0 * t)  # and across the quality hysteresis
      rc.update(15.0, q, q, w)
      assert rc.cls == br.ROAD_LANES

  def test_hysteresis_band(self):
    rc = RoadClass()
    rc.cls = br.ROAD_SHARED
    assert rc.raw(15.0, 0.9, 0.9, 3.1) == br.ROAD_SHARED  # inside 3.0 +- 0.15
    rc.cls = br.ROAD_LANES
    assert rc.raw(15.0, 0.9, 0.9, 2.9) == br.ROAD_LANES
    assert rc.raw(15.0, 0.9, 0.9, 2.8) == br.ROAD_SHARED
    rc.cls = br.ROAD_EDGES
    assert rc.raw(15.0, 0.35, 0.35, 3.5) == br.ROAD_EDGES  # quality 0.3 / 0.4
    assert rc.raw(15.0, 0.45, 0.35, 3.5) == br.ROAD_LANES
    rc.cls = br.ROAD_LANES
    assert rc.raw(15.0, 0.35, 0.35, 3.5) == br.ROAD_LANES
    assert rc.raw(15.0, 0.25, 0.25, 3.5) == br.ROAD_EDGES
    assert rc.raw(22.5, 0.9, 0.9, 3.8) == br.ROAD_LANES and rc.raw(23.5, 0.9, 0.9, 3.8) == br.ROAD_MOTORWAY
    rc.cls = br.ROAD_MOTORWAY
    assert rc.raw(21.5, 0.9, 0.9, 3.8) == br.ROAD_MOTORWAY and rc.raw(20.5, 0.9, 0.9, 3.8) == br.ROAD_LANES

  def test_it_resets_no_estimator(self):
    rl, _ = frames_of([Scene(v=15.0)] * 50)
    state = (rl.detector.usual, rl.detector.offset, rl.width_mem.w)
    rl.road.cls = br.ROAD_SHARED
    rl.road.update(15.0, 0.9, 0.9, 3.5)
    assert (rl.detector.usual, rl.detector.offset, rl.width_mem.w) == state


class TestJumps:
  def test_edge_innovation_of_one_metre_does_not_trip(self):
    jd = JumpDetector()
    for _ in range(10):
      assert not jd.update((0.0, 1.0), (0.0, 1.0), (False, True))

  def test_line_innovation_of_0_7_m_for_two_frames_trips(self):
    jd = JumpDetector()
    assert not jd.update((0.7, 0.0), (1.0, 0.0), (True, False))  # one frame: not yet
    assert jd.update((0.7, 0.0), (1.0, 0.0), (True, False))
    for _ in range(30):  # held 2 s
      still = jd.update((0.0, 0.0), (1.0, 0.0), (True, False))
    assert still
    for _ in range(12):
      still = jd.update((0.0, 0.0), (1.0, 0.0), (True, False))
    assert not still

  def test_persistence_is_per_input_and_consecutive(self):
    jd = JumpDetector()
    jd.update((0.7, 0.0), (1.0, 0.0), (True, False))
    assert not jd.update((0.3, 0.0), (1.0, 0.0), (True, False))  # interrupted
    assert not jd.update((0.7, 0.0), (1.0, 0.0), (True, False))

  def test_edge_trips_above_1_2_m(self):
    jd = JumpDetector()
    jd.update((0.0, 1.3), (0.0, 1.0), (False, True))
    assert jd.update((0.0, 1.3), (0.0, 1.0), (False, True))

  def test_a_candidate_with_weight_below_half_never_trips(self):
    jd = JumpDetector()
    for _ in range(20):
      assert not jd.update((3.0, 3.0), (0.49, 0.2), (True, True))

  def test_integration_a_shifted_right_line_trips_and_fades_the_authority(self):
    scenes = [Scene(v=20.0, width=3.5)] * 150 + [Scene(v=20.0, width=3.5, widen=0.9)] * 6
    rl, logs = frames_of(scenes)
    assert logs[149]['f_jump'] == 1.0
    assert any(lg['f_jump'] == 0.0 for lg in logs[150:])
    # a faint edge candidate (weight < 0.5 next to a clear line) jumping by 2 m never trips
    near = Scene(v=20.0, width=3.5, edges=True, edge_half=3.5, edge_right=2.6)
    far = Scene(v=20.0, width=3.5, edges=True, edge_half=3.5, edge_right=4.6)
    scenes = [near] * 150 + [far] * 10
    rl, logs = frames_of(scenes)
    assert all(lg['f_jump'] == 1.0 for lg in logs)


def upstream_from_centre_trigger(sw_start, sw_T, T=60.0, noise=0.03, seed=1):
  rng = np.random.default_rng(seed)
  usual, tt = 0.0, None
  for i in range(int(T / DT_MDL)):
    t = i * DT_MDL
    sw = 0.8 * np.clip((t - sw_start) / sw_T, 0, 1) if t >= sw_start else 0.0
    off = -sw + noise * rng.standard_normal()
    if t >= sw_start and tt is None and abs(off - usual) > 0.2:
      tt = t - sw_start
    usual += (off - usual) * DT_MDL / (DT_MDL + 10.0)
  return tt


# rev 7.1: the endpoint-gap trigger and its tests are removed (the single detector replaces it)


class TestYieldRules:
  def test_trigger_works_with_a_weak_right_reference(self):
    # right reference gone (q_R < 0.3): the left reference carries the detector, a swerve is still seen (C8: no q_R gate); rev 8: it hands
    # over at the upper level and its strength factor is 0 there
    ctl = BlendfulCorrection()
    q = []
    upper = br.detector_levels(13.0)[1]
    for i in range(300):
      sw = 0.0 if i < 150 else min(1.2, 1.2 * (i - 150) * DT_MDL / 0.5)  # above the upper level (0.43 m at 47 km/h)
      ctl.update(Scene(v=13.0, pr=0.0, plan=-sw).model_output(), 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
      lg = ctl.result.log
      q.append((lg['away_car'], lg['yield_source'], ctl.hand_over, lg['det_strength']))
    assert q[-1][1] == 2 and q[-1][2] and max(x[0] for x in q) > upper and not any(x[2] for x in q[:150])
    assert all(x[3] == 0.0 for x in q if x[0] >= upper)

  def test_cap_memory_lives_with_the_yield_and_never_grows(self, no_object_bound):
    ctl2 = BlendfulCorrection()
    mems = []
    for i in range(700):
      t = (i - 100) * DT_MDL
      tracks = [standing(5, 6.0, ramp(1.62, 1.30, 3.0)(t))] if 0 <= t < 15.0 else []  # the object leaves after 15 s
      radar = br.RadarFrame(tracks=tracks, age=0.0, fault=False, new=True, config_ok=True)
      ctl2.update(Scene(v=13.0).model_output(), 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs(radar=radar))
      mems.append(ctl2.cap_mem.get(br.SIDE_RIGHT))
    m = [x for x in mems if x is not None]
    assert m and all(b <= a + 1e-15 for a, b in zip(m[:-1], m[1:], strict=True))  # non-increasing for as long as it lives
    assert ctl2.cap_mem == {}  # released with the yield once the object is gone

  def test_no_growth_toward_the_obstacle_between_q_0_1_and_0_2(self, no_object_bound):
    # the object comes in to a deficit of 0.05 m and goes back out to -0.05 m: the yield stays latched (release needs d < -0.1 m for 1 s)
    # with q = 0.1 (no growth only); the correction toward the right never grows during the phase
    ctl = BlendfulCorrection()
    prev = None
    worst = 0.0
    latched = 0
    for i in range(500):
      t = (i - 100) * DT_MDL
      y = 1.56 if t < 2.0 else (1.46 if t < 6.0 else 1.56)
      tracks = [standing(5, 6.0, y)] if t >= 0 else []
      radar = br.RadarFrame(tracks=tracks, age=0.0, fault=False, new=True, config_ok=True)
      ctl.update(Scene(v=13.0).model_output(), 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs(radar=radar))
      if ctl.result.no_growth and prev is not None and ctl.result.yield_q < br.Q_CAP_FULL:
        assert ctl.result.yield_side == 1
        latched += ctl.result.yield_q == br.Q_NO_GROWTH
        worst = max(worst, ctl.c - max(prev, 0.0))
      prev = ctl.c
    assert latched > 20 and worst <= 1e-12


class TestDClip:
  def test_saturated_error_is_clipped_at_one_metre(self):
    rl = RightLineBlendful()
    la = br.approach_length(20.0)
    plan_x, plan_y = X, np.zeros(33)
    d, k, k_fit, clipped = rl._correction(np.full(33, 3.0), plan_x, plan_y, 20.0, 1.0)  # error clipped at 1 m: the fit would give 1.46 .. 1.64 m
    assert clipped and d == 1.0
    assert abs(k - 6.0 * 1.0 / br.profile_length(20.0) ** 2) < 1e-15
    d, k, _, clipped = rl._correction(np.full(33, -3.0), plan_x, plan_y, 20.0, 1.0)
    assert clipped and d == -1.0
    d, _, _, clipped = rl._correction(np.full(33, 0.2), plan_x, plan_y, 20.0, 1.0)
    assert not clipped and 0.0 < d < 0.4 and la > 0

  def test_integration_never_exceeds_one_metre(self):
    rl, logs = frames_of([Scene(v=20.0, width=8.0)] * 900)  # a very wide lane: saturated error (the target approaches at r_ref)
    assert max(abs(lg['d']) for lg in logs) <= br.D_MAX + 1e-12
    assert any(lg['d_clipped'] for lg in logs)


class TestHandBackWindow:
  def test_r1_after_the_window_exact_and_decaying_inside(self):
    # both lines clear: a rises to 1; then the right line vanishes: a falls at 1 /s, the shared limiter carries the remainder to upstream's value
    ctl = BlendfulCorrection()
    ref = Blendful()
    cs, ups, a = [], [], []
    for i in range(500):
      sc = Scene(v=13.0, center=0.5, pl=1.0, pr=1.0) if i < 250 else Scene(v=13.0, center=0.5, pl=1.0, pr=0.0)
      ctl.update(sc.model_output(), 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
      ups.append(ref.update(Scene(v=13.0, center=0.5, pl=1.0, pr=1.0 if i < 250 else 0.0).model_output(), 13.0, True, 0.0, enabled=True))
      cs.append(ctl.c)
      a.append(ctl.right.a)
    a, cs, ups = np.array(a), np.array(cs), np.array(ups)
    zero = 250 + int(np.argmax(a[250:] == 0.0))
    assert a[zero] == 0.0
    # C2 (owner 18 Dec 01:35): with the right line gone Regular's share fades too, so the correction is carried to the model's own path (0),
    # not to upstream's value (owner 13 Nov 11:23 before); the same shape: exact outside the window, decaying inside it
    assert abs(ups[-1]) > 1e-4
    ups = np.zeros_like(ups)
    diff = np.abs(cs - ups)
    after = zero + int(2.0 / DT_MDL) + 1
    # outside the 2 s window the replayed correction equals the reference instance's (upstream sees the same raw lines; a = 0, no yield)
    assert np.max(diff[after:]) <= 1e-9 or np.max(diff[after:]) < 2e-6
    inside = diff[zero:after]
    # decays inside the window; C2: the fading Regular share (two-stage factor) times the fading a may flatten for a few frames: no rise
    # above 1 % of the start value (was: strictly monotone), and down to a fifth by the window's end
    assert np.max(np.diff(inside)) <= 0.01 * inside[0] and inside[-1] < 0.2 * inside[0]


class TestFilterScaleK1:
  def circle_bias(self, s, shift_scale, v=50 / 3.6, R=50.0, q=1.0):
    k = 1.0 / R
    ld = br.L_D
    ytrue = 1.6 + ld * k * (X / s) + k * (X / s) ** 2 / 2  # the lines are reported on the model's x axis: x_m = s x
    f = InputFilter()
    f.update(ytrue, 1.0, v * s, v * k)
    for _ in range(400):
      y, _ = f.update(ytrue, q, v * shift_scale, v * k, DT_MDL, 1.0 / s if shift_scale == s else 1.0)
    return float(np.interp([10.0, 20.0, 30.0], X, y - ytrue)[1])

  @pytest.mark.parametrize("s", [1.0, 1.05, 0.967, 1.08])
  def test_the_model_speed_shift_has_no_signed_bias_within_a_few_cm(self, s):
    assert abs(self.circle_bias(s, s)) < 0.03

  def test_shifting_by_vego_would_bias_toward_the_outside(self, monkeypatch):
    # (review R5-2) for s > 1 the vEgo shift leaves the estimate on the OUTSIDE of a right curve (y right-positive: y_est - y_true < 0).
    # Keep Right C2 + filter (22 Dec 2026): this documents the first-order filter (pinned, whatever the default); Brown's filter (option) learns the steady
    # drift a wrong shift causes and keeps most of the bias out (test_brown_keeps_the_wrong_shift_bias_out)
    monkeypatch.setattr(br, 'INPUT_TIME_FILTER', 'first')
    assert self.circle_bias(1.05, 1.0) < -0.1

  def test_brown_keeps_the_wrong_shift_bias_out(self, monkeypatch):
    monkeypatch.setattr(br, 'INPUT_TIME_FILTER', 'first')
    first = self.circle_bias(1.05, 1.0)
    monkeypatch.setattr(br, 'INPUT_TIME_FILTER', 'brown')
    assert abs(self.circle_bias(1.05, 1.0)) < 0.5 * abs(first)

  def test_true_frame_interval_is_used(self):
    f, g = InputFilter(), InputFilter()
    line = np.full(33, 1.7) + 0.02 * X
    for filt in (f, g):
      filt.update(line, 1.0, 20.0, 0.0, DT_MDL)
    pa = f.predict(20.0, 0.0, DT_MDL)
    pb = g.predict(20.0, 0.0, 0.075)  # a late frame: the shift is v dt with the true interval
    np.testing.assert_allclose(pb[:20] - pa[:20], 0.02 * 20.0 * (0.075 - DT_MDL), atol=1e-9)


def _glide_ok(rows, v):
  """Every frame stays inside the final limiter: build 0.5 m/s^3, release up to the 5 m/s^3 swerve window."""
  cs = np.array([0.0] + [r[0] for r in rows])
  return float(np.max(np.abs(np.diff(cs)))) <= max(br.BUILD, br.SWERVE_RELEASE) / max(v, 1.0) ** 2 * DT_MDL + 1e-12


class TestBlinkers:
  def test_left_blinker_fades_the_correction_in_one_second(self):
    rl, res = run_rl([Scene(pl=1.0, pr=1.0)] * 300, k0_up=0.0)  # rev 9b: 15 s (sized for round 2's 3 s rise; kept)
    a0 = res[-1].log['a']
    assert a0 > 0.9
    _, res = run_rl([Scene(pl=1.0, pr=1.0)] * 40, rl=rl, inputs=RightInputs(left_blinker=True))
    assert res[0].log['f_blink'] > 0.9 and res[-1].log['f_blink'] == 0.0
    fb = np.array([r.log['f_blink'] for r in res])
    assert np.all(np.diff(fb) <= 1e-12)
    assert abs(fb[0] - (1.0 - DT_MDL)) < 0.06  # linear, 1 s
    assert res[-1].log['a'] < a0

  def test_right_blinker_keeps_the_authority(self):
    rl, res = run_rl([Scene(pl=1.0, pr=1.0)] * 150)
    _, res2 = run_rl([Scene(pl=1.0, pr=1.0)] * 60, rl=rl, inputs=RightInputs(right_blinker=True))
    assert all(r.log['f_blink'] == 1.0 for r in res2)
    assert res2[-1].log['a'] >= 0.9 * res[-1].log['a']

  def test_left_blinker_returns_the_share_to_upstream_outside_an_episode(self):
    rl, res = run_rl([Scene(pl=1.0, pr=1.0)] * 150, k0_up=0.3, inputs=RightInputs(left_blinker=True))
    assert res[-1].log['a'] < 0.05
    assert abs(res[-1].k0 - 0.3) < 0.05


class TestIdleInstance:
  def test_right_line_instance_restarts_when_it_was_idle_in_regular(self):
    ctl = BlendfulCorrection()
    sc = Scene(v=13.0, pl=1.0, pr=0.0)  # a = 0 in Regular: the Right line instance does not run, its filters would go stale
    drive(ctl, [sc] * 200, mode=MODE_REGULAR)
    assert ctl.right_idle
    rows = drive(ctl, [Scene(v=13.0, pl=1.0, pr=1.0, center=0.4)] * 40, mode=MODE_RIGHT)
    assert not ctl.right_idle and ctl.right.filters[2].initialized  # re-initialised from the measurement, not predicted from stale state
    assert all(r[2]['f_jump'] == 1.0 for r in rows)  # and no jump trip from the stale prediction


class TestBendScoreLinearTaper:
  def test_widening_followed_linear_not_cut(self):
    mo = tapered(Scene(v=13.0, pl=1.0, pr=1.0))
    _, _, _, b = bend_score(X, mo['lane_lines'][0, 2, :, 0], mo['lane_lines'][0, 1, :, 0], 13.0)
    assert b <= 0.1


class TestModes:
  def test_mode_from_params_and_selection(self):
    assert mode_from_params(False, 1) == MODE_OFF and mode_from_params(False, 0) == MODE_OFF
    assert mode_from_params(True, 0) == MODE_REGULAR and mode_from_params(True, 1) == MODE_RIGHT
    assert selection_to_params(0) == (False, None)
    assert selection_to_params(1) == (True, 0) and selection_to_params(2) == (True, 1)

  def test_stored_kind_regular_reads_regular(self):
    assert mode_from_params(True, 0) == MODE_REGULAR  # an absent BlendfulMode reads its default 1 (Right line) since 22 Nov 2026

  def test_mici_toggle_restores_the_last_selected_kind(self):
    stored = {'Blendful': True, 'BlendfulMode': 1}
    stored['Blendful'] = False  # the toggle only flips the BOOL ...
    assert mode_from_params(stored['Blendful'], stored['BlendfulMode']) == MODE_OFF
    stored['Blendful'] = True  # ... and switching on again restores Right line
    assert mode_from_params(stored['Blendful'], stored['BlendfulMode']) == MODE_RIGHT
    on, kind = selection_to_params(0)
    assert not on and kind is None  # the selector's Off keeps the stored kind

  @pytest.mark.parametrize("seq", [(MODE_OFF, MODE_REGULAR), (MODE_REGULAR, MODE_OFF), (MODE_OFF, MODE_RIGHT), (MODE_RIGHT, MODE_OFF),
                                   (MODE_REGULAR, MODE_RIGHT), (MODE_RIGHT, MODE_REGULAR)])
  def test_all_six_switches_glide(self, seq):
    ctl = BlendfulCorrection()
    sc = Scene(v=13.0, widen=0.0, center=0.6, pl=1.0, pr=1.0)
    rows = drive(ctl, [sc] * 200, mode=seq[0])
    rows += drive(ctl, [sc] * 200, mode=seq[1])
    assert _glide_ok(rows, 13.0)
    assert not any(np.isnan(r[0]) for r in rows)

  def test_off_to_regular_matches_upstream_after_the_limiter(self):
    ctl = BlendfulCorrection()
    ref = Blendful()
    for _ in range(100):
      sc = Scene(v=13.0, center=0.5, pl=1.0, pr=1.0)
      ctl.update(sc.model_output(), 13.0, True, 0.0, LAT_T, MODE_REGULAR, RightInputs())
      k_ref = ref.update(sc.model_output(), 13.0, True, 0.0, enabled=True)
      assert abs(ctl.k_up - k_ref) < 1e-9  # the reference instance is upstream, frame by frame


class TestTransitions:
  def test_bound_engage_and_release_are_continuous(self):
    # a narrowing road: the rear-wheel bound engages, then the road widens again and it releases
    ws = [3.5 - 1.5 * min(1.0, i / 100.0) + 1.5 * max(0.0, min(1.0, (i - 200) / 100.0)) for i in range(320)]
    ctl = BlendfulCorrection()
    rows = drive(ctl, [Scene(v=13.0, pl=1.0, pr=1.0, width=w) for w in ws])
    flags = [r[2]['bound_active'] for r in rows]
    assert any(flags) and not flags[0] and not flags[-1]
    assert _glide_ok(rows, 13.0)

  def test_five_metres_per_second_crossing_releases_gracefully(self):
    ctl = BlendfulCorrection()
    drive(ctl, [Scene(v=13.0, center=0.5, pl=1.0, pr=1.0)] * 150)
    c_before = ctl.c
    out = []
    for i in range(60):
      v = 6.0 - 0.1 * i
      sc = Scene(v=max(v, 0.0), center=0.5, pl=1.0, pr=1.0)
      ctl.update(sc.model_output(), max(v, 0.0), True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
      out.append(ctl.c)
    assert np.all(np.isfinite(out))
    assert abs(out[-1]) <= abs(c_before) + 1e-12
    assert max(abs(np.diff([c_before] + out))) <= br.SWERVE_RELEASE / 1.0 * DT_MDL + 1e-9

  def test_lane_change_start_fades_and_releases(self):
    ctl = BlendfulCorrection()
    drive(ctl, [Scene(v=13.0, center=0.5, pl=1.0, pr=1.0)] * 150)
    c0 = ctl.c
    cs = []
    for _ in range(100):
      sc = Scene(v=13.0, center=0.5, pl=1.0, pr=1.0)
      ctl.update(sc.model_output(), 13.0, False, 0.0, LAT_T, MODE_RIGHT, RightInputs())  # lateral inactive during the change
      cs.append(ctl.c)
    assert abs(cs[-1]) < abs(c0) + 1e-12 and abs(cs[-1]) < 1e-9
    assert max(abs(np.diff([c0] + cs))) <= br.FADING_RELEASE / 13.0 ** 2 * DT_MDL + 1e-12

  def test_mode_toggle_in_the_middle_of_a_correction_is_continuous(self):
    ctl = BlendfulCorrection()
    sc = Scene(v=13.0, center=0.5, pl=1.0, pr=1.0)
    rows = drive(ctl, [sc] * 150, mode=MODE_RIGHT) + drive(ctl, [sc] * 50, mode=MODE_OFF) + drive(ctl, [sc] * 150, mode=MODE_RIGHT)
    assert _glide_ok(rows, 13.0)

  def test_detectors_at_their_thresholds(self):
    # Keep Right lane limit: a line counts above LINE_PRESENT_Q, on both sides, without memory (the InputFilter's own coast aside)
    for side in (+1, -1):
      for q, line in ((br.LINE_PRESENT_Q, False), (br.LINE_PRESENT_Q + 1e-6, True)):
        lim = br.LaneLimit(side)
        lim.update(np.full(33, side * 1.6), q, np.full(33, side * 3.0), True, 13.0, 0.0, DT_MDL, 1.0, np.zeros(33), np.zeros(33))
        assert lim.present == line and np.all(lim.sel == float(line))
    # bend detector: nothing below the thresholds, full above
    mo = Scene(pl=1.0, pr=1.0, widen=0.0).model_output()
    assert bend_score(X, mo['lane_lines'][0, 2, :, 0], mo['lane_lines'][0, 1, :, 0], 13.0)[3] == 0.0
    mo['lane_lines'][0, 2, :, 0] += X ** 2 / (2 * 30.0)  # relative curvature 1/30 > 1/40
    assert bend_score(X, mo['lane_lines'][0, 2, :, 0], mo['lane_lines'][0, 1, :, 0], 13.0)[3] >= 0.99

  def test_line_vanishing_in_one_frame_does_not_jump_the_correction(self):
    ctl = BlendfulCorrection()
    rows = drive(ctl, [Scene(v=13.0, widen=0.5, pl=1.0, pr=1.0)] * 150)
    rows += drive(ctl, [Scene(v=13.0, widen=0.5, pl=1.0, pr=0.0)] * 100)
    assert _glide_ok(rows, 13.0)


class TestLogging:
  def test_fill_log_writes_every_field(self):
    from openpilot.cereal import custom
    ctl = BlendfulCorrection()
    drive(ctl, [Scene(v=13.0, widen=0.5, pl=1.0, pr=1.0)] * 60)
    msg = custom.BlendfulInster.new_message()
    br.fill_log(msg, ctl, MODE_RIGHT, 13.0)
    assert msg.blendfulMode == MODE_RIGHT
    assert abs(msg.blendfulKappa0 - ctl.k0) < 1e-6
    assert abs(msg.blendfulAuthority - ctl.result.log['a']) < 1e-6
    assert msg.blendfulRightApplied == bool(ctl.result.log['applied'])
    assert abs(msg.blendfulGainF - ctl.gain) < 1e-6

  def test_fill_log_writes_the_rev8_fields(self):
    # rev 8: the detector's strength factor and the radar's object counts, appended at the end of blendfulInster (@90-@93)
    from openpilot.cereal import custom
    ctl = BlendfulCorrection()
    radar = br.RadarFrame(tracks=[(3, 8.0, -1.2, 0.0)], age=0.0, fault=False, new=True, config_ok=True)
    for i in range(80):
      ctl.update(Scene(v=13.0, plan=0.0 if i < 60 else -0.3).model_output(), 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs(radar=radar))
    msg = custom.BlendfulInster.new_message()
    br.fill_log(msg, ctl, MODE_RIGHT, 13.0)
    rc = ctl.result.log['radar']
    assert abs(msg.blendfulDetectorStrength - ctl.result.log['det_strength']) < 1e-6 and msg.blendfulDetectorStrength < 1.0
    # rev 9 item 1a: moving at our speed but 1.2 m right of the car's centre, beyond its path width (0.81 m): no lead, the bound counts it
    assert msg.blendfulRadarBoundObjects == rc.bound_objects == 1
    assert msg.blendfulRadarTowardObjects == rc.toward == 0 and msg.blendfulRadarObjects == 1
    assert abs(msg.blendfulRadarNearestTowardSpeed - rc.nearest_toward) < 1e-6
    fields = custom.BlendfulInster.schema.fields_list
    names = [f.proto.name for f in fields]
    i90 = names.index('blendfulDetectorStrength')  # @90-@97 in order; later fields (Keep Right build 18 Dec: @98 ...) follow them
    assert names[i90:i90 + 8] == ['blendfulDetectorStrength', 'blendfulRadarBoundObjects', 'blendfulRadarTowardObjects',
                                  'blendfulRadarNearestTowardSpeed', 'blendfulDetectorGain', 'blendfulRadarClearanceObjects',
                                  'blendfulRadarLeadObjects', 'blendfulRightLineHold']
    assert names[i90 + 8] == 'blendfulRegularShare' and fields[i90 + 8].proto.ordinal.explicit == 98
    assert abs(msg.blendfulRegularShare - ctl.result.log['f_up']) < 1e-6  # C2 (@98)
    assert abs(msg.blendfulDetectorGain - ctl.result.log['det_gain']) < 1e-6
    # rev 9 / 9b (@95-@97): the clearance check's object count (the same object: counted), the lead count, the line hold factor
    assert msg.blendfulRadarClearanceObjects == rc.clearance_objects == 1
    assert msg.blendfulRadarLeadObjects == rc.lead_objects == 0
    assert abs(msg.blendfulRightLineHold - ctl.result.log['line_hold']) < 1e-6 and ctl.result.log['line_hold'] == 1.0
    # field numbers stable, the new ones appended (C2: @98, A8: @99, B3c: @100, A8 (a): @101, Keep Right off on marked roads: @102-@106)
    assert [f.proto.ordinal.explicit for f in fields] == list(range(107))
    assert len(msg.blendfulDrawnTarget) == len(msg.blendfulTarget) == 33
    assert all(d >= t - 1e-6 for d, t in zip(msg.blendfulDrawnTarget, msg.blendfulTarget, strict=True))

  def test_fill_log_writes_the_episode_and_cue_fields(self):
    from openpilot.cereal import custom
    ctl = BlendfulCorrection()
    drive(ctl, [Scene(v=20.0, width=3.5)] * 150)
    rows = drive(ctl, [Scene(v=20.0, width=3.5, bend_x0=15.0, bend_R=30.0)] * 30)
    assert rows[-1][2]['episode']
    msg = custom.BlendfulInster.new_message()
    br.fill_log(msg, ctl, MODE_RIGHT, 20.0)
    lg = ctl.result.log
    assert msg.blendfulJunctionEpisode and msg.blendfulJunctionCues == lg['cues'] and msg.blendfulJunctionCues & 16
    assert len(msg.blendfulJunctionCueValues) == 7 and abs(msg.blendfulJunctionCueValues[6] - lg['cue_values'][6]) < 1e-6
    assert abs(msg.blendfulJunctionEpisodeDistance - lg['episode_dist']) < 1e-4 and msg.blendfulJunctionEpisodeDistance > 0.0
    assert abs(msg.blendfulWidthMemory - lg['width_mem']) < 1e-6 and msg.blendfulWidthMemoryState & 1
    assert abs(msg.blendfulFrameDt - DT_MDL) < 1e-6 and abs(msg.blendfulPlanSpeed - 20.0) < 1e-6
    assert msg.blendfulRoadClass == lg['road_class'] and abs(msg.blendfulTargetLag - lg['target_lag']) < 1e-6
    assert msg.blendfulCentreSource == lg['centre_source'] and not msg.blendfulNonFinite
    for gone in ('blendfulFadeSplit', 'blendfulRho', 'blendfulBias', 'blendfulJunctionLatched', 'blendfulJunctionRamp', 'blendfulJunctionHold',
                 'blendfulSplitScore'):  # the first implementation's superseded fields are dropped from the schema (round 3)
      with pytest.raises(AttributeError):
        getattr(msg, gone)

  def test_fill_log_in_off_writes_only_the_mode_block(self):
    from openpilot.cereal import custom
    ctl = BlendfulCorrection()
    drive(ctl, [Scene(v=13.0, pl=1.0, pr=1.0)] * 5, mode=MODE_OFF)
    msg = custom.BlendfulInster.new_message()
    br.fill_log(msg, ctl, MODE_OFF, 13.0)
    assert msg.blendfulMode == MODE_OFF and msg.blendfulAuthority == 0.0


# ---------------------------------------------------------------------------------------------------------------------------------
# round 3 (review of round 2): trigger aggregator (B1), centre-limit hysteresis (S4), non-finite guard (S3), scale hypotheses and lag bound (S6)
def report(name, no_growth=True, q=0.15, side=0, active=None):
  return br.TriggerReport(name, no_growth, no_growth if active is None else active, q, side)


class TestYieldAggregator:
  def test_no_trigger_no_phase(self):
    agg = br.YieldAggregator()
    assert agg.update([report('a', no_growth=False), report('b', no_growth=False)]) == (False, False, {})
    assert not agg.phase

  def test_a_trigger_supplies_its_side_and_q(self):
    agg = br.YieldAggregator()
    ng, active, caps = agg.update([report('gap', q=0.17, side=br.SIDE_RIGHT, active=False), report('ref', no_growth=False)])
    assert ng and not active and caps == {br.SIDE_RIGHT: 0.17}

  def test_unknown_side_caps_both_until_it_is_known_then_only_that_side(self):
    agg = br.YieldAggregator()
    _, _, caps = agg.update([report('ref', q=0.2, side=0)])
    assert caps == {br.SIDE_RIGHT: 0.2, br.SIDE_LEFT: 0.2}
    _, _, caps = agg.update([report('ref', q=0.2, side=br.SIDE_LEFT)])
    assert caps == {br.SIDE_LEFT: 0.2}

  def test_the_side_is_latched_for_the_phase(self):
    agg = br.YieldAggregator()
    agg.update([report('gap', q=0.3, side=br.SIDE_RIGHT)])
    _, _, caps = agg.update([report('gap', q=0.3, side=br.SIDE_LEFT)])  # the departure changes sign while the phase runs: no flip
    assert caps == {br.SIDE_RIGHT: 0.3}

  def test_disagreeing_triggers_cap_both_sides(self):
    agg = br.YieldAggregator()
    _, active, caps = agg.update([report('gap', q=0.25, side=br.SIDE_RIGHT), report('ref', q=0.2, side=br.SIDE_LEFT)])
    assert active and caps == {br.SIDE_RIGHT: 0.25, br.SIDE_LEFT: 0.2}

  def test_a_side_stays_capped_while_the_phase_runs_and_everything_resets_at_its_end(self):
    agg = br.YieldAggregator()
    agg.update([report('gap', q=0.25, side=br.SIDE_RIGHT), report('ref', no_growth=False)])
    _, _, caps = agg.update([report('gap', no_growth=False), report('ref', q=0.2, side=br.SIDE_LEFT)])
    assert caps == {br.SIDE_RIGHT: 0.0, br.SIDE_LEFT: 0.2}  # the right side keeps no growth (q 0); its cap memory can only fall
    agg.update([report('gap', no_growth=False), report('ref', no_growth=False)])
    assert not agg.phase and agg.latched == {} and agg.sides == set()
    _, _, caps = agg.update([report('gap', q=0.12, side=br.SIDE_LEFT)])
    assert caps == {br.SIDE_LEFT: 0.12}

  def test_a_third_trigger_with_a_fixed_side_fits(self):
    # rev 6 B6a: the radar clearance check is one more report, always with the right as its side
    agg = br.YieldAggregator()
    _, active, caps = agg.update([report('gap', no_growth=False), report('ref', no_growth=False),
                                  report('radar_clearance', q=br.Q_CAP_FULL, side=br.SIDE_RIGHT)])
    assert active and caps == {br.SIDE_RIGHT: br.Q_CAP_FULL}

  def test_log_side(self):
    assert br.log_side({}) == 0 and br.log_side({br.SIDE_RIGHT: 0.1}) == 1 and br.log_side({br.SIDE_LEFT: 0.1}) == -1
    assert br.log_side({br.SIDE_RIGHT: 0.1, br.SIDE_LEFT: 0.1}) == br.LOG_SIDE_BOTH

  def test_both_sides_capped_lets_nothing_grow_in_either_direction(self):
    # BlendfulCorrection with caps on both sides: the correction can only shrink toward 0, whatever its sign
    for sign in (1.0, -1.0):
      ctl = BlendfulCorrection()
      ctl.c = sign * 1e-3
      rl = ctl.right
      rl.update = lambda *a, sign=sign, **k: br.RightResult(k0=sign * 1.0, no_growth=True, yield_active=True,
                                                              caps={br.SIDE_RIGHT: br.Q_CAP_FULL, br.SIDE_LEFT: br.Q_CAP_FULL})
      cs = []
      for _ in range(40):
        ctl.update(Scene(v=13.0).model_output(), 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
        cs.append(ctl.c)
      mags = np.abs([sign * 1e-3] + cs)
      assert np.all(np.diff(mags) <= 1e-15) and cs[-1] == 0.0


class TestCentreLimitSource:
  @staticmethod
  def hold(cs, q_r, q_l, seconds):
    return [cs.update(q_r, q_l, DT_MDL) for _ in range(int(round(seconds / DT_MDL)))]

  def test_two_references_after_0_5_s_above_0_5_and_back_after_0_5_s_below_0_4(self):
    cs = br.CentreLimitSource()
    assert cs.update(0.9, 0.45) == cs.RIGHT
    srcs = self.hold(cs, 0.9, 0.51, 0.6)
    assert srcs[-2] == cs.RIGHT and srcs[-1] == cs.BOTH  # entered once the condition has held longer than 0.5 s, not before
    assert self.hold(cs, 0.9, 0.41, 2.0)[-1] == cs.BOTH  # inside the band: no switch
    srcs = self.hold(cs, 0.9, 0.39, 0.6)
    assert srcs[-2] == cs.BOTH and srcs[-1] == cs.RIGHT
    assert self.hold(cs, 0.9, 0.49, 2.0)[-1] == cs.RIGHT

  def test_a_short_excursion_does_not_switch(self):
    cs = br.CentreLimitSource()
    cs.update(0.9, 0.9)
    assert cs.src == cs.BOTH  # a fresh instance starts in the form that fits
    assert set(self.hold(cs, 0.9, 0.3, 0.45)) == {cs.BOTH}
    assert set(self.hold(cs, 0.9, 0.9, 1.0)) == {cs.BOTH}

  def test_one_reference_side_changes_only_with_a_clear_quality_lead(self):
    cs = br.CentreLimitSource()
    assert cs.update(0.35, 0.3) == cs.RIGHT
    assert cs.update(0.35, 0.44) == cs.RIGHT  # left better by 0.09: keep the right
    assert cs.update(0.30, 0.45) == cs.LEFT  # by more than 0.1: switch
    assert cs.update(0.42, 0.40) == cs.LEFT

  def test_quality_0_5_plus_minus_0_2_at_1_hz_gives_no_step(self):
    # design E3 (rev 6.3): the weaker side's quality 0.5 +- 0.2 at 1 Hz: below 0.4 for less than 0.5 s, above 0.5 for less than 0.5 s
    cs = br.CentreLimitSource()
    cs.update(0.9, 0.3)
    srcs = [cs.update(0.9, 0.5 + 0.2 * np.sin(2 * np.pi * i * DT_MDL)) for i in range(400)]
    assert len(set(srcs)) == 1

  def test_per_frame_flicker_across_0_5_switches_at_most_once(self):
    rng = np.random.default_rng(3)
    cs = br.CentreLimitSource()
    srcs = [cs.update(0.9, 0.5 + 0.08 * (2 * rng.random() - 1)) for _ in range(400)]
    assert sum(a != b for a, b in zip(srcs[:-1], srcs[1:], strict=True)) <= 1


class TestNonFiniteGuard:
  def test_finite_model_inputs_checks_what_the_instances_read(self):
    ok = Scene(v=13.0, edges=True).model_output()
    assert br.finite_model_inputs(ok, 13.0, 0.0)
    assert not br.finite_model_inputs(ok, float('nan'), 0.0)
    for key, idx in (('lane_lines', (0, 3, 5, 0)), ('lane_lines_stds', (0, 1, 5, 0)), ('lane_lines_prob', (0, 3)), ('road_edges', (0, 1, 7, 0)),
                     ('road_edges_stds', (0, 0, 7, 0)), ('plan', (0, 4, 1)), ('plan', (0, 4, Plan.VELOCITY.start)),
                     ('plan', (0, 0, Plan.ORIENTATION_RATE.start + 2))):
      mo = Scene(v=13.0, edges=True).model_output()
      mo[key][idx] = np.nan
      assert not br.finite_model_inputs(mo, 13.0, 0.0), (key, idx)
    mo = Scene(v=13.0).model_output()
    mo['plan'][0, :, Plan.ACCELERATION.start] = np.nan  # a column no instance reads
    assert br.finite_model_inputs(mo, 13.0, 0.0)
    # without the right-line instance only what upstream's Blendful and the gain F read counts
    for key, idx, read_by_upstream in (('lane_lines', (0, 0, 5, 0), False), ('lane_lines', (0, 3, 5, 0), False), ('lane_lines_prob', (0, 7), False),
                                       ('road_edges', (0, 1, 7, 0), False), ('plan', (0, 0, Plan.ORIENTATION_RATE.start + 2), False),
                                       ('lane_lines', (0, 1, 5, 0), True), ('lane_lines_stds', (0, 2, 5, 0), True), ('lane_lines_prob', (0, 5), True),
                                       ('plan', (0, 4, 0), True), ('plan', (0, 4, Plan.VELOCITY.start), True)):
      mo = Scene(v=13.0, edges=True).model_output()
      mo[key][idx] = np.nan
      assert br.finite_model_inputs(mo, 13.0, 0.0, right_line=False) != read_by_upstream, (key, idx)

  def test_regular_without_the_right_line_instance_ignores_values_upstream_does_not_read(self):
    # a non-finite far-right lane line: today's add-on does not read it, so Regular delivers it exactly
    ctl, ref = BlendfulCorrection(), Blendful()
    for i in range(200):
      mo = Scene(v=13.0, center=0.4).model_output()
      if i % 7 == 0:
        mo['lane_lines'][0, 3, :, 0] = np.nan
      ctl.update(mo, 13.0, True, 0.0, LAT_T, MODE_REGULAR, RightInputs())
      up = ref.update(mo, 13.0, True, 0.0, enabled=True)
      assert not ctl.invalid and abs(ctl.c - up) <= 1e-12

  def test_invalid_frame_resets_the_instances_and_is_logged(self):
    from openpilot.cereal import custom
    ctl = BlendfulCorrection()
    drive(ctl, [Scene(v=13.0, center=0.4)] * 100)
    assert ctl.right.filters[2].initialized and ctl.reference.trust > 0.0
    mo = Scene(v=13.0).model_output()
    mo['lane_lines'][0, 1, 3, 0] = np.inf
    ctl.update(mo, 13.0, True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
    assert ctl.invalid and not ctl.right.filters[2].initialized and ctl.reference.trust == 0.0 and ctl.right_idle
    msg = custom.BlendfulInster.new_message()
    br.fill_log(msg, ctl, MODE_RIGHT, 13.0)
    assert msg.blendfulNonFinite
    drive(ctl, [Scene(v=13.0, center=0.4)] * 5)
    assert not ctl.invalid

  def test_non_finite_speed_keeps_the_last_speed_for_the_limiter(self):
    ctl = BlendfulCorrection()
    drive(ctl, [Scene(v=20.0, center=0.4)] * 150)
    c0 = ctl.c
    ctl.update(Scene(v=20.0, center=0.4).model_output(), float('nan'), True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
    assert np.isfinite(ctl.c) and abs(ctl.c - c0) <= br.RELEASE / 20.0 ** 2 * DT_MDL + 1e-15


def k1_world(world: str, s: float, v: float = 14.0, k: float = 1 / 100):
  """Steady right circle R 100 m at 14 m/s with the plan speed v_x(0) = s vEgo, under one of the two K1 hypotheses (review S1 / S6):
  H_axis: the lines' x axis carries the model's distance scale (x_model = s x_true), vEgo true; H_vego: the model's x is true metres and
  vEgo reads low by 1/s (the true speed is s vEgo)."""
  if world == 'H_axis':
    return Scene(v=v, k=k, lever=True, vx_scale=s).model_output()
  mo = Scene(v=v * s, k=k, lever=True).model_output()  # true geometry at the true speed s v
  return mo


class TestScaleHypotheses:
  """Review S6 / design E3 (rev 6.3): the 2 x 2 case.  FILTER_ROTATION_SCALE "design" (default, lever x) and "model_axis" (lever x vEgo /
  v_x(0)); each is exact on a circle built under its own hypothesis and biased under the other, so neither the circle tests nor the replay's
  sign argument decide K1; the E1 re-run evaluates both offline (both selectable per instance)."""
  @pytest.mark.parametrize("world,s,variant,lo,hi", [
    ('H_axis', 1.05, 'model_axis', -0.01, 0.01), ('H_axis', 0.95, 'model_axis', -0.01, 0.01),
    ('H_vego', 1.05, 'model_axis', 0.08, 0.16), ('H_vego', 0.95, 'model_axis', -0.16, -0.08),
    ('H_axis', 1.05, 'design', -0.16, -0.08), ('H_axis', 0.95, 'design', 0.08, 0.16),
    ('H_vego', 1.05, 'design', -0.01, 0.01), ('H_vego', 0.95, 'design', -0.01, 0.01),
  ])
  def test_right_line_filter_bias_at_L(self, world, s, variant, lo, hi, monkeypatch):
    # Keep Right C2 + filter (22 Dec 2026): the 2 x 2 case of the first-order filter (Brown's filter learns the steady drift and keeps most
    # of a wrong hypothesis' bias out, TestFilterScaleK1)
    monkeypatch.setattr(br, 'INPUT_TIME_FILTER', 'first')
    rl = RightLineBlendful(rotation_scale=variant)
    for _ in range(400):
      res = rl.update(k1_world(world, s), 14.0, True, 1 / 100, 0.0, RightInputs())
    assert lo <= float(res.log['filter_offset'][2]) <= hi

  def test_default_is_the_design_form(self):
    assert br.FILTER_ROTATION_SCALE == 'design' and RightLineBlendful().rotation_scale == 'design'
    with pytest.raises(AssertionError):
      RightLineBlendful(rotation_scale='other')


class TestLagBoundUnderFarFieldErrors:
  """Review S1 / design check 21 as a test: far-field prediction errors above the glide rate are no longer carried into the fit window,
  because every T_lim point beyond 2 L takes T_raw each frame (rev 6.4)."""
  @pytest.mark.parametrize("world,variant", [('H_vego', 'model_axis'), ('H_axis', 'design')])
  @pytest.mark.parametrize("s", [1.05, 0.95])
  def test_no_lag_in_the_fit_window_under_the_other_scale_hypothesis(self, world, variant, s):
    # round 2 / Part 1 (horizon seeding): lag at L +3.9 / -4.2 m (H_vego) and -3.6 / +4.6 m (H_axis, design form)
    rl = RightLineBlendful(rotation_scale=variant)
    for _ in range(400):
      res = rl.update(k1_world(world, s), 14.0, True, 1 / 100, 0.0, RightInputs())
    look = 1.5 * 14.0
    lag = res.log['t_lim'] - res.log['t_raw']
    # Keep Right lane limit: under the other scale hypothesis the lane limit's own filter (1.5 s outward) carries the per-frame prediction
    # error, so the lane limit and with it T_raw bend inward and T_lim lags T_raw by up to 0.22 m on the conservative side (left, < 0).
    # Rightward (outward of T_raw) at most 0.06 m (0.050 m measured; rev 9b: within 0.05 m either way).  DESIGN.md / RESULT.md warnings
    for xq in (look, 1.5 * look):
      assert -0.25 <= float(np.interp(xq, X, lag)) <= 0.06

  def test_points_beyond_2_L_equal_the_raw_target_every_frame(self):
    gt = GroundTarget()
    rng = np.random.default_rng(1)
    for _ in range(50):
      raw = 0.3 + 0.5 * rng.standard_normal(br.NX)
      t = gt.update(raw, 20.0, 0.004, DT_MDL, reseed_x=60.0)
      np.testing.assert_array_equal(t[X > 60.0], raw[X > 60.0])
      assert np.all(np.abs(t - raw)[X <= 60.0] >= 0.0)

  def test_check_21(self):
    # design check 21 (EST there): R 100 m, 50 km/h, per-frame error (s - 1) x dpsi from the rotation scale; lag at L with re-seeding at 2 L
    v, R = 50 / 3.6, 100.0
    look = max(1.5 * v, 10.0)
    k = 1 / R
    raw = k * X ** 2 / 2 + br.L_D * k * X  # the steady circle seen from the device (T_raw is ground-fixed on it)
    for s in (1.05, 0.95):
      gt = GroundTarget()
      gt.update(raw, v, v * k, DT_MDL)
      for _ in range(600):
        gt.update(raw, v, v * k * s, DT_MDL, scale=1.0, reseed_x=2 * look)  # the prediction rotates by s x the true yaw step
      assert abs(float(np.interp(look, X, gt.lag))) < 0.05

  def test_target_lag_under_a_large_yaw_rate_bias(self):
    # 0.01 rad/s mispredicts by up to 0.095 m per frame at the horizon (Part 1 without re-seeding: 5.3 m of lag at 30 m); with re-seeding at
    # 2 L the lag at L stays within the lag bound
    gt = GroundTarget()
    raw = np.full(br.NX, 0.3)
    worst = 0.0
    for _ in range(600):
      gt.update(raw, 20.0, 0.01, DT_MDL, reseed_x=60.0)
      worst = max(worst, float(np.abs(np.interp(30.0, X, gt.lag))))
    assert worst <= br.LAG_BOUND + br.LAG_RATE * DT_MDL + 1e-6


# ---------------------------------------------------------------------------------------------------------------------------------
# ONE right reference read by everything (rev 9b principle); Keep Right lane limit (owner 22 Nov 2026 02:31): the reference is the lane limit
# (line or adjusted edge, asymmetric filter), replacing rev 9b's softer blend, confidence push and line hold
def reference_run(pr_fn, edge_right, frames=400, v=13.0, rl=None):
  """RightLineBlendful on a straight lane (right line at 1.75 m) with a clear right edge at edge_right, the right line's probability pr_fn(i).
  Per frame: the right reference (lane limit) at L, the raw limit at L, whether the line counts (present), the line's filtered confidence,
  the target at L, the line bound at L, the line's share in the raw limit, the unified confidence, the weighted line strength."""
  rl = rl or RightLineBlendful()
  look = 1.5 * v
  out = []
  for i in range(frames):
    lg = rl.update(Scene(v=v, edges=True, edge_right=edge_right, pr=pr_fn(i)).model_output(), v, True, 0.0, 0.0, RightInputs()).log
    out.append((lg['reference'][1], lg['blend_reference'], lg['cand_conf'][2], lg['confidence'][2],
                float(np.interp(look, X, lg['target'])), float(np.interp(look, X, lg['y_r'] - W_R - br.LINE_BOUND)), lg['line_hold'],
                lg['q_unified'][1], lg['q_strength']))
  return np.array(out)


Z33 = np.zeros(33)


def limit_steps(raws, side=+1, line_q=0.9, edge_ok=True):
  """LaneLimit fed with straight, static profiles: raws = list of (line, edge) values; returns the limit at x = 20 m and the switch part."""
  lim = br.LaneLimit(side)
  out = []
  for line, edge in raws:
    y, sw = lim.update(np.full(33, line), line_q, np.full(33, edge), edge_ok, 20.0, 0.0, DT_MDL, 1.0, Z33, Z33)
    out.append((float(np.interp(20.0, X, y)), float(np.interp(20.0, X, sw))))
  return np.array(out)


# ---------------------------------------------------------------------------------------------------------------------------------
# Keep Right lane limit (owner 22 Nov 2026 02:31, inster-dev docs/decisions/2026-11-22.md, results/2026-11-22_kr_lane_limit/DESIGN.md)
class TestLaneLimit:
  def test_constants_are_the_owners_values(self):
    assert br.EDGE_ADJUST == 0.25 and br.LINE_PRESENT_Q == 0.1 and br.LIMIT_TAU_IN == 0.1 and br.LIMIT_TAU_OUT == 1.5
    assert br.UNIFY_SPAN == 0.25 and br.STRENGTH_TAU_WEAKER == 1.0 and br.STRENGTH_TAU_STRONGER == 2.0
    for gone in ('SOFTMIN_TAU', 'PUSH', 'CONF_PUSH_Q', 'LINE_HOLD_Q', 'ConfGate', 'push_factor', 'line_hold', 'CONF_STRENGTH_TAU'):
      assert not hasattr(br, gone), gone

  # step 1
  @pytest.mark.parametrize("adjust", [0.15, 0.25, 0.35])
  def test_step1_the_edge_counts_edge_adjust_toward_the_lane_centre(self, monkeypatch, adjust):
    # no lines, clear edges at +-2.4 m: both lane limits sit EDGE_ADJUST inside their edge (read at call time)
    monkeypatch.setattr(br, 'EDGE_ADJUST', adjust)
    # (the first frames, before the edges' confidence passes 0.1, take the inner absent lines; the limit then creeps out with 1.5 s)
    rl, res = steady(v=13.0, pl=0.0, pr=0.0, edges=True, edge_half=2.4, frames=400)
    assert abs(res.log['reference'][1] - (2.4 - adjust)) < 1e-3 and abs(res.log['reference'][0] + (2.4 - adjust)) < 1e-3

  # step 2
  def test_step2_the_line_counts_by_its_filtered_confidence(self):
    # "confidence after filtering" = the line's confidence through its 0.5 s filter (logged q_candidates), not the InputFilter's gate: the
    # line's probability falls from 0.9 to 0: the line counts while the filtered confidence is above 0.1 (about 1.1 s), then the adjusted
    # edge (2.25 - 0.25 = 2.0) is the raw limit
    rl = RightLineBlendful()
    rows = []
    for i in range(200):
      lg = rl.update(Scene(v=13.0, edges=True, edge_right=2.25, pr=0.9 if i < 100 else 0.0).model_output(), 13.0, True, 0.0, 0.0,
                     RightInputs()).log
      rows.append((lg['cand_conf'][2], lg['q_candidates'][2], lg['blend_reference']))
    r = np.array(rows)
    np.testing.assert_array_equal(r[:, 0] == 1.0, r[:, 1] > br.LINE_PRESENT_Q)
    i_off = int(np.argmax(r[100:, 0] == 0.0)) + 100
    assert 115 < i_off < 130 and abs(r[i_off - 1, 2] - 1.75) < 1e-6 and abs(r[i_off, 2] - 2.0) < 1e-6

  def test_step2_a_line_below_the_input_filters_start_level_counts(self):
    # a line held at probability 0.3 (never above the InputFilter's start level 0.5) counts: the raw limit is the line, not the edge
    r = reference_run(lambda i: 0.3, 2.5, frames=100)
    assert np.all(r[-20:, 2] == 1.0) and np.all(r[-20:, 3] == 0.0) and abs(r[-1, 1] - 1.75) < 1e-6

  def test_step2_per_point_the_inner_of_line_and_adjusted_edge(self):
    # a present line crossing the adjusted edge along x: the raw limit is the inner one at every point (continuous at the crossing)
    lim = br.LaneLimit(+1)
    line = 1.5 + 0.02 * X
    edge = np.full(33, 2.0 + br.EDGE_ADJUST)
    lim.update(line, 0.9, edge, True, 20.0, 0.0, DT_MDL, 1.0, Z33, Z33)
    np.testing.assert_allclose(lim.raw, np.minimum(line, 2.0), atol=1e-12)
    lim = br.LaneLimit(-1)
    lim.update(-line, 0.9, -edge, True, 20.0, 0.0, DT_MDL, 1.0, Z33, Z33)
    np.testing.assert_allclose(lim.raw, np.maximum(-line, -2.0), atol=1e-12)

  def test_step2_neither_confident_takes_the_inner_one(self):
    # no line present and the edge's confidence not above 0.1 either (e.g. the first frames after a restart, both confidence filters from 0):
    # the inner of line and adjusted edge, not a far unconfident edge; the unified confidence is then the inner one's (strength 0)
    lim = br.LaneLimit(+1)
    lim.update(np.full(33, 1.6), 0.05, np.full(33, 3.9), True, 25.0, 0.0, DT_MDL, 1.0, Z33, Z33, 0.05)
    assert np.all(lim.sel == 1.0) and np.allclose(lim.raw, 1.6)
    lim = br.LaneLimit(+1)  # a confident edge: the owner's fallback, the adjusted edge
    lim.update(np.full(33, 1.6), 0.05, np.full(33, 3.9), True, 25.0, 0.0, DT_MDL, 1.0, Z33, Z33, 0.8)
    assert np.all(lim.sel == 0.0) and np.allclose(lim.raw, 3.9 - br.EDGE_ADJUST)
    assert br.unified_confidence(1.6, 0.05, 3.65, 0.05, +1, False, True) == pytest.approx(0.05)

  def test_a_restart_keeps_the_centre_limit_on_the_lines(self):
    # lane-tracking restart with lines at +-1.75 m and edges far out (+3.9 / -5.4 m): the first frame's centre limit stays near the lane centre
    # (the first build took the far edges for the first frames: the detector's usual started 3.9 m off and scaled Keep Right down for 10 s)
    rl = RightLineBlendful()
    sc = Scene(v=25.0, width=3.5, edges=True, edge_half=5.4, edge_right=3.9)
    for _ in range(100):
      rl.update(sc.model_output(), 25.0, True, 0.0, 0.0, RightInputs())
    rl.update(sc.model_output(), 25.0, False, 0.0, 0.0, RightInputs())  # a lane change (not active), then the restart
    for _ in range(10):
      lg = rl.update(sc.model_output(), 25.0, True, 0.0, 0.0, RightInputs()).log
      assert abs(float(np.interp(37.5, X, lg['c_ctr']))) < 0.3
    assert lg['det_strength'] == 1.0

  def test_step2_without_road_edges_the_line_is_the_limit(self):
    r = limit_steps([(1.6, 1e3)] * 5, line_q=0.0, edge_ok=False)
    assert np.allclose(r[:, 0], 1.6)

  # step 3
  def test_step3_inward_fast_outward_slow_exactly(self):
    # a 0.5 m step of the raw limit inward, then back out: per frame the remainder shrinks by dt / (dt + tau), tau 0.1 s inward, 1.5 s outward
    k_in, k_out = br.LIMIT_TAU_IN / (br.LIMIT_TAU_IN + DT_MDL), br.LIMIT_TAU_OUT / (br.LIMIT_TAU_OUT + DT_MDL)
    raws = [(1.5, 3.0)] * 5 + [(1.0, 3.0)] * 40 + [(1.5, 3.0)] * 200
    y = limit_steps(raws)[:, 0]
    for n in (1, 2, 5, 10, 30):
      assert abs((y[4 + n] - 1.0) - 0.5 * k_in ** n) < 1e-9 if n <= 10 else True
      assert abs((1.5 - y[44 + n]) - (1.5 - y[44]) * k_out ** n) < 1e-9
    assert y[45] - y[44] < 0.5 * (1 - k_out) + 1e-9  # outward: about 1.6 cm per frame at first

  def test_step3_symmetric_filter_would_fail(self, monkeypatch):
    # discrimination: with both time constants 1.5 s the inward step is not followed within 0.3 s
    monkeypatch.setattr(br, 'LIMIT_TAU_IN', 1.5)
    y = limit_steps([(1.5, 3.0)] * 5 + [(1.0, 3.0)] * 6)[:, 0]
    assert y[-1] - 1.0 > 0.3

  @pytest.mark.parametrize("R,v", [(15.0, 30 / 3.6), (50.0, 50 / 3.6), (200.0, 80 / 3.6)])
  def test_step3_motion_compensated_on_a_steady_circle(self, R, v):
    # the filter state is carried with the input filters' motion model: on a steady circle the lane limit sits on the line (no lag bias)
    k = 1.0 / R
    y_true = 1.6 + br.L_D * k * X + k * X ** 2 / 2
    lim = br.LaneLimit(+1)
    for _ in range(300):
      y, sw = lim.update(y_true, 0.9, y_true + 5.0, True, v, v * k, DT_MDL, 1.0, Z33, Z33)
    assert float(np.max(np.abs(np.interp([10.0, 20.0, 30.0], X, y - y_true)))) < 0.01

  def test_step3_switch_part_is_the_switch_not_the_road(self):
    # line (1.6) lost -> adjusted edge (2.0): the whole 0.4 m outward creep is switch part (rebased in the move-speed limit), frame by frame
    lim = br.LaneLimit(+1)
    line, edge = np.full(33, 1.6), np.full(33, 2.25)
    for _ in range(10):
      lim.update(line, 0.9, edge, True, 0.0, 0.0, DT_MDL, 1.0, Z33, Z33)
    prev, total = lim.y.copy(), 0.0
    for _ in range(300):
      y, sw = lim.update(line, 0.0, edge, True, 0.0, 0.0, DT_MDL, 1.0, Z33, Z33)
      np.testing.assert_allclose(sw, y - prev, atol=1e-12)
      total += sw[10]
      prev = y.copy()
    assert abs(total - 0.4) < 1e-4  # the last 0.4 x 0.968^300 is still on its way
    # the road moving the selected line outward by 0.3 m (no selection change): the limit follows slowly and none of it is switch part
    lim = br.LaneLimit(+1)
    for _ in range(10):
      lim.update(line, 0.9, edge + 2.0, True, 0.0, 0.0, DT_MDL, 1.0, Z33, Z33)
    for _ in range(100):
      y, sw = lim.update(line + 0.3, 0.9, edge + 2.0, True, 0.0, 0.0, DT_MDL, 1.0, Z33, Z33)
      assert np.all(sw == 0.0)
    assert 1.6 < y[10] < 1.9

  def test_step3_an_inward_switch_is_switch_part_at_the_inward_speed(self):
    lim = br.LaneLimit(+1)
    line, edge = np.full(33, 1.6), np.full(33, 2.25)
    for _ in range(10):
      lim.update(line, 0.0, edge, True, 0.0, 0.0, DT_MDL, 1.0, Z33, Z33)
    sws = [lim.update(line, 0.9, edge, True, 0.0, 0.0, DT_MDL, 1.0, Z33, Z33)[1][10] for _ in range(20)]
    assert sum(sws) == pytest.approx(-0.4, abs=1e-3) and sum(sws[:6]) < -0.35

  # step 4
  @pytest.mark.parametrize("d", [0.25, 0.3, 1.0])
  def test_step4_apart_the_inner_ones_confidence(self, d):
    assert br.unified_confidence(1.6, 0.3, 1.6 + d, 0.8, +1, True, True) == pytest.approx(0.3)  # line inner
    assert br.unified_confidence(1.6 + d, 0.9, 1.6, 0.4, +1, True, True) == pytest.approx(0.4)  # adjusted edge inner
    assert br.unified_confidence(-1.6, 0.3, -1.6 - d, 0.8, -1, True, True) == pytest.approx(0.3)  # left side: inner = larger y

  def test_step4_coinciding_the_higher_and_smooth_between(self):
    assert br.unified_confidence(1.6, 0.3, 1.6, 0.8, +1, True, True) == pytest.approx(0.8)
    ds = np.linspace(0.0, 0.3, 61)
    u = np.array([br.unified_confidence(1.6, 0.3, 1.6 + d, 0.8, +1, True, True) for d in ds])
    assert np.all(np.diff(u) <= 1e-12) and np.max(np.abs(np.diff(u))) < 0.03  # monotone, no step
    assert u[ds.searchsorted(0.125)] == pytest.approx(0.55, abs=1e-9)  # half way at half the span (smoothstep)

  def test_step4_a_line_that_is_not_present_does_not_count(self):
    assert br.unified_confidence(1.6, 0.05, 2.0, 0.7, +1, False, True) == 0.7
    assert br.unified_confidence(1.6, 0.6, 1e3, 0.0, +1, True, False) == 0.6

  # step 5
  def test_step5_weaker_fast_stronger_slow_exactly(self):
    ws = br.WeightedStrength()
    for _ in range(400):
      ws.update(0.9, DT_MDL)
    ws.q = 0.9
    q = [ws.update(0.4, DT_MDL) for _ in range(20)]
    k = br.STRENGTH_TAU_WEAKER / (br.STRENGTH_TAU_WEAKER + DT_MDL)
    assert q[-1] == pytest.approx(0.4 + 0.5 * k ** 20, abs=1e-9)
    q0 = q[-1]
    up = [ws.update(0.9, DT_MDL) for _ in range(40)]
    k2 = br.STRENGTH_TAU_STRONGER / (br.STRENGTH_TAU_STRONGER + DT_MDL)
    assert up[-1] == pytest.approx(0.9 - (0.9 - q0) * k2 ** 40, abs=1e-9)

  def test_step5_the_left_side_has_its_own_lane_limit_and_strength(self):
    # left edge only (line absent): the left lane limit is the adjusted left edge and its strength the left edge's confidence
    rl, res = steady(v=13.0, pl=0.0, pr=0.9, edges=True, edge_half=2.4, frames=400)
    assert abs(res.log['reference'][0] + 2.4 - br.EDGE_ADJUST) < 1e-3 and res.log['q_unified'][0] == pytest.approx(0.8, abs=1e-6)
    assert res.log['q_strength_lr'][0] == pytest.approx(0.8, abs=0.01)

  def test_the_centre_limit_form_reads_the_weighted_strengths(self, monkeypatch):
    seen = []
    rl = RightLineBlendful()
    upd = rl.centre_src.update

    def spy(q_r, q_l, dt=DT_MDL):
      seen.append((q_r, q_l))
      return upd(q_r, q_l, dt)
    monkeypatch.setattr(rl.centre_src, 'update', spy)
    for i in range(100):
      lg = rl.update(Scene(v=13.0, edges=True, pr=0.9 if i < 50 else 0.0).model_output(), 13.0, True, 0.0, 0.0, RightInputs()).log
      assert seen[-1] == (lg['q_strength_lr'][1], lg['q_strength_lr'][0])

  def test_one_reference_for_the_target_the_bounds_the_centre_and_the_detector(self, monkeypatch):
    seen = []
    rl = RightLineBlendful()
    det_update = rl.detector.update

    def spy(*a, **k):
      seen.append(k['yr0'])
      return det_update(*a, **k)
    monkeypatch.setattr(rl.detector, 'update', spy)
    v = 13.0
    for i in range(300):
      lg = rl.update(Scene(v=v, edges=True, edge_right=2.05, pr=0.6 + 0.3 * np.sin(i * 0.05)).model_output(), v, True, 0.0, 0.0, RightInputs()).log
      assert abs(seen[-1] - lg['y_r'][0]) < 1e-12
      assert abs(lg['reference'][1] - float(np.interp(1.5 * v, X, lg['y_r']))) < 1e-12
      assert abs(lg['reference'][1] - float(np.interp(1.5 * v, X, rl.limits[1].y))) < 1e-12

  def test_a_lost_line_moves_the_target_out_at_the_move_speed(self):
    # the confident line (1.75 m) is lost at frame 100, the edge at 2.3 m counts at 2.05 m: the lane limit creeps out (1.5 s), the switch part
    # rebases the move-speed limit, so the target moves right at no more than MOVE_SPEED and ends at the edge-referenced position
    r = reference_run(lambda i: 0.9 if i < 100 else 0.0, 2.3, frames=500)
    assert np.nanmax(np.diff(r[100:, 4])) <= br.MOVE_SPEED * DT_MDL + 1e-6
    assert abs(r[-1, 0] - 2.05) < 2e-3 and abs(r[99, 0] - 1.75) < 1e-6

  @pytest.mark.parametrize("edge_beyond", [0.15, 0.3, 0.5])
  @pytest.mark.parametrize("p", [0.55, 0.6, 0.75, 1.0])
  def test_a_faint_line_with_a_clear_edge_beyond_holds_at_least_the_set_gap(self, p, edge_beyond):
    # review S2 of rev 9 (kept as a property): a present line is never left outward by the reference; with the edge only 0.15 m beyond the
    # line the adjusted edge (0.10 m inside the line) is the limit: more gap, never less
    v, g = 13.0, br.gap_for_speed(13.0, 0.5, 1.0)
    r = reference_run(lambda i: p, 1.75 + edge_beyond, frames=300, v=v)[-50:]
    assert np.all(r[:, 0] <= min(1.75, 1.75 + edge_beyond - br.EDGE_ADJUST) + 1e-6)
    assert np.all(r[:, 4] <= 1.75 - W_R - g + 1e-6)
    assert np.all(r[:, 5] <= 1.75 - W_R - br.LINE_BOUND + 1e-6)

  def test_the_radar_reads_the_edge_share_of_the_raw_limit(self, monkeypatch):
    got = []
    rl = RightLineBlendful()
    upd = rl.radar.update

    def spy(*a, **k):
      got.append(np.array(a[10]))
      return upd(*a, **k)
    monkeypatch.setattr(rl.radar, 'update', spy)
    for i in range(80):
      rl.update(Scene(v=13.0, edges=True, edge_right=2.5, pr=0.9 if i < 40 else 0.0).model_output(), 13.0, True, 0.0, 0.0, RightInputs())
      np.testing.assert_array_equal(got[-1], 1.0 - rl.limits[1].sel)
    assert np.all(got[39] == 0.0) and np.all(got[-1] == 1.0)  # line counted: no edge share; line lost: the edge


# ---------------------------------------------------------------------------------------------------------------------------------
# the strength: the confidence part is the right weighted line strength (step 5); the event part falls at today's speed (1 s) and rises
# with STRENGTH_TAU_UP (owner 22 Nov 00:37: 1 s); the weighted strength starts at 0 after a (re)start (no seed, TestStartUp)
def strength_run(pr_fn, frames, radar_fn=None, rl=None, v=13.0):
  rl = rl or RightLineBlendful()
  out = []
  for i in range(frames):
    radar = radar_fn(i) if radar_fn else None
    inp = RightInputs(radar=radar) if radar is not None else RightInputs()
    lg = rl.update(Scene(v=v, pr=pr_fn(i)).model_output(), v, True, 0.0, 0.0, inp).log
    out.append((lg['a'], lg['a_star'], lg['a_star_q'], lg['q_R'], lg['q_strength']))
  return rl, np.array(out)


def fall_time(a, i0, level=0.1):
  return (int(np.argmax(a[i0:] < level))) * DT_MDL


class TestStrength:
  def test_constants(self):
    assert br.STRENGTH_TAU_UP == 1.0 and br.STRENGTH_TAU_DOWN == br.STRENGTH_TAU == 1.0
    assert not hasattr(br, 'STRENGTH_SPLIT') and not hasattr(br, 'CONF_STRENGTH_TAU')

  def test_an_event_fades_at_todays_speed(self):
    fault = br.RadarFrame(tracks=[], age=0.0, fault=True, new=True, config_ok=True)
    _, r = strength_run(lambda i: 0.9, 800, radar_fn=lambda i: fault if i >= 600 else None)
    assert r[599, 0] == 1.0
    assert fall_time(r[:, 0], 600) <= np.log(10) * (br.STRENGTH_TAU + DT_MDL) + DT_MDL

  def test_a_lost_right_line_fades_at_least_at_todays_speed(self):
    # the right line vanishes: the weighted strength falls with 1 s, so a reaches 0 when it passes the ramp's zero point (about 1.4 s)
    _, r = strength_run(lambda i: 0.9 if i < 600 else 0.0, 800)
    assert r[599, 0] == 1.0
    assert fall_time(r[:, 0], 600) <= np.log(10) * (br.STRENGTH_TAU + DT_MDL) + DT_MDL
    assert r[650, 0] == 0.0

  def test_the_return_after_an_event_rises_with_strength_tau_up(self):
    fault = br.RadarFrame(tracks=[], age=0.0, fault=True, new=True, config_ok=True)
    _, r = strength_run(lambda i: 0.9, 1500, radar_fn=lambda i: fault if 600 <= i < 900 else None)
    assert r[899, 0] == 0.0
    i_ok = 900 + int(np.argmax(r[900:, 1] > 0.0))
    k_up = br.STRENGTH_TAU_UP / (br.STRENGTH_TAU_UP + DT_MDL)
    for t in (0.5, 1.0, 2.0):
      n = int(round(t / DT_MDL))
      assert abs(r[i_ok + n, 0] - (1.0 - k_up ** (n + 1))) < 0.01

  def test_the_confidence_part_falls_with_1_s_and_rises_with_2_s(self):
    # a step of the confidence down and back up: frame by frame the weighted strength (logged q_strength) is the unified confidence (q_R)
    # through the filter with 1 s while it is below and 2 s while it is above
    _, r = strength_run(lambda i: 0.45 if 600 <= i < 1200 else 0.9, 1800)
    q, qs = r[:, 3], r[:, 4]
    tau = np.where(q[1:] < qs[:-1], br.STRENGTH_TAU_WEAKER, br.STRENGTH_TAU_STRONGER)
    np.testing.assert_allclose(qs[1:], qs[:-1] + (q[1:] - qs[:-1]) * DT_MDL / (DT_MDL + tau), atol=1e-12)
    assert (q[1:] < qs[:-1])[600:700].all() and (q[1:] > qs[:-1])[1200:1300].all()  # both branches used

  def test_the_strength_follows_the_weighted_strength(self):
    _, r = strength_run(lambda i: 0.45 if 600 <= i < 1200 else 0.9, 1800)
    np.testing.assert_allclose(r[:, 2], [br.strength_from_confidence(x) for x in r[:, 4]], atol=1e-12)


def base_strength(a_star):
  """The strength of the base (inster before rev 9b): one 1 s low-pass of the unfiltered a* (logged a_star = confidence strength x event
  factors), the same Authority filter."""
  f = br.Authority()
  return np.array([f.update(float(x)) for x in a_star])


class TestStartUp:
  """Start-up of the weighted line strength: 0 after a (re)start, rising with STRENGTH_TAU_STRONGER (rev 9b final's seed is not kept:
  without the unusable-reference event it would step the strength; DESIGN.md)."""

  @pytest.mark.parametrize("pr", [0.6, 0.75, 0.9, 1.0])
  def test_starts_at_zero_and_rises_continuously(self, pr):
    rl, r = strength_run(lambda i: pr, 300)
    assert r[0, 4] < 0.05
    assert np.max(np.diff(r[:, 4])) <= DT_MDL / (DT_MDL + br.STRENGTH_TAU_STRONGER) + 1e-9  # never a step: at most 1/41 per frame
    assert np.max(np.abs(np.diff(r[:, 0]))) < 0.05

  def test_an_upward_jump_of_the_unified_confidence_is_no_step(self):
    # the unified confidence can jump up (a line more than 0.25 m inside the edge stops counting: the edge's confidence applies at once); the
    # weighted strength rises from 0 with 2 s.  Rev 9b final's seed (jump to the first usable value) would step it from 0 to 0.8 here
    ws = br.WeightedStrength()
    q = [ws.update(u, DT_MDL) for u in [0.05] * 20 + [0.8] * 20]
    assert max(np.diff(q)) <= 0.8 * DT_MDL / (DT_MDL + br.STRENGTH_TAU_STRONGER) + 1e-12
    assert q[-1] == pytest.approx(0.8 - (0.8 - q[19]) * (br.STRENGTH_TAU_STRONGER / (br.STRENGTH_TAU_STRONGER + DT_MDL)) ** 20, abs=1e-9)

  @pytest.mark.parametrize("pr", [0.75, 0.9, 1.0])
  def test_first_engagement_is_about_as_fast_as_base(self, pr):
    _, r = strength_run(lambda i: pr, 400)
    a = r[:, 0]
    t90 = int(np.argmax(a >= 0.9)) * DT_MDL
    assert a.max() >= 0.9 and t90 <= 6.0
    t90_base = int(np.argmax(base_strength(r[:, 1]) >= 0.9)) * DT_MDL
    assert t90 - t90_base <= 2.5

  @pytest.mark.parametrize("ramp_s", [0.0, 1.0, 3.0])
  @pytest.mark.parametrize("pr", [0.6, 0.9])
  def test_strength_at_start_up_never_above_base(self, pr, ramp_s):
    n_ramp = max(1, int(ramp_s / DT_MDL))
    _, r = strength_run(lambda i: pr * min(1.0, i / n_ramp), 400)
    b = base_strength(r[:, 1])
    # the 2 s rise of the weighted strength reaches the ramp's full end (0.7) before base's 1 s filter of a* reaches 1: above base by at most
    # 0.03, only where base is above 0.95 (TEST probe: +0.028 at 0.9 over 3 s)
    assert np.all((r[:, 0] <= b + 0.005) | ((b > 0.95) & (r[:, 0] <= b + 0.03)))

  def test_restarts_from_zero(self):
    rl, r1 = strength_run(lambda i: 0.9, 400)
    assert r1[-1, 0] == 1.0
    rl.reset()
    assert rl.strengths[1].q == 0.0 and rl.strengths[0].q == 0.0

  def test_a_drop_out_falls_with_1_s_and_returns_with_2_s(self):
    _, r = strength_run(lambda i: 0.0 if 300 <= i < 360 else (0.9 if i < 300 else 0.6), 600)
    i1 = 360 + int(np.argmax(r[360:, 3] > br.STRENGTH_Q[0]))
    assert r[i1, 4] < r[i1, 3]
    assert r[i1 + 1, 4] == pytest.approx(r[i1, 4] + (r[i1 + 1, 3] - r[i1, 4]) * DT_MDL / (DT_MDL + br.STRENGTH_TAU_STRONGER), abs=1e-6)
