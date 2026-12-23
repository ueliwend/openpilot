"""Keep Right off on marked roads (owner 23 Dec 2026 11:54; inster-dev results/2026-12-23_kr_marked_road_gate): RoadGate, gate_evidence,
map_marked_hint, the wiring through BlendfulCorrection and the log fields."""
import time

import numpy as np
import pytest

from openpilot.cereal import messaging
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2 import blendful_right as br
from openpilot.sunnypilot.modeld_v2.blendful_right import (MODE_REGULAR, MODE_RIGHT, BlendfulCorrection, RoadGate, fill_log, gate_evidence,
                                                           map_marked_hint)
from openpilot.sunnypilot.modeld_v2.tests.test_blendful_right import LAT_T, RightInputs, Scene

V = 15.0
DS = V * DT_MDL


def evid(**kw):
  mo = Scene(**kw).model_output()
  return gate_evidence(mo['lane_lines'][0, :, :, 0], mo['lane_lines_prob'][0, 1::2],
                       mo['road_edges'][0, :, :, 0] if 'road_edges' in mo else None)


class TestEvidence:
  def test_lane_with_centre_line_is_marked(self):
    assert evid(width=3.5, pl=0.9, pr=0.9) == pytest.approx(1.0)

  def test_no_left_line_is_unmarked(self):
    assert evid(width=3.5, pl=0.1, pr=0.9) == 0.0

  def test_core_lane_or_edge_lines_only_is_unmarked(self):
    # dashed cycle-lane lines on both sides of a 4.8 m core lane, or edge lines only on a 5 m road: no centre line
    assert evid(width=4.8, pl=0.9, pr=0.9) == pytest.approx(0.0)

  def test_right_edge_when_no_right_line(self):
    # centre line, no right line, right road edge 3.4 m from the centre line (minus EDGE_ADJUST 0.25 = 3.15 m): a lane
    e = evid(width=3.4, pl=0.9, pr=0.1, edges=True, edge_half=1.7, edge_right=1.7)
    assert e == pytest.approx(1.0)
    # same with the edge 5.5 m away: the whole road, no lane
    assert evid(width=3.4, pl=0.9, pr=0.1, edges=True, edge_half=1.7, edge_right=3.8) == pytest.approx(0.0)

  def test_no_right_reference_holds(self):
    assert evid(width=3.4, pl=0.9, pr=0.1) == 0.5

  def test_nonfinite_holds(self):
    mo = Scene().model_output()
    probs = mo['lane_lines_prob'][0, 1::2].copy()
    probs[1] = np.nan
    assert gate_evidence(mo['lane_lines'][0, :, :, 0], probs, None) == 0.5


def run_gate(evidences, ds=DS, maph=False, enabled=True, gate=None):
  gate = gate or RoadGate()
  gs, st = [], []
  for e in evidences:
    gs.append(gate.update(e, maph, ds, enabled))
    st.append(gate.state)
  return gate, np.array(gs), np.array(st)


def frames(m):
  return int(np.ceil(m / DS))


class TestRoadGate:
  def test_exactly_one_until_closed(self):
    n = frames(br.GATE_CLOSE) - 2
    _, g, st = run_gate([1.0] * n)
    assert np.all(g == 1.0) and np.all(st == br.GATE_KR_ON)

  def test_closes_after_close_distance_and_fades_over_fade_distance(self):
    _, g, st = run_gate([1.0] * frames(br.GATE_CLOSE + br.GATE_FADE + 20))
    i_close = int(np.argmax(st == br.GATE_KR_OFF))
    assert i_close * DS == pytest.approx(br.GATE_CLOSE, abs=2 * DS)
    i_zero = int(np.argmax(g == 0.0))
    assert (i_zero - i_close) * DS == pytest.approx(br.GATE_FADE, abs=2 * DS)
    assert np.all(np.diff(g) <= 0.0)

  def test_reopens_after_open_distance(self):
    gate, _, _ = run_gate([1.0] * frames(br.GATE_CLOSE + br.GATE_FADE + 50))
    _, g, st = run_gate([0.0] * frames(br.GATE_OPEN + br.GATE_FADE + 20), gate=gate)
    i_open = int(np.argmax(st == br.GATE_KR_ON))
    assert i_open * DS == pytest.approx(br.GATE_OPEN, abs=2 * DS)
    assert g[-1] == 1.0

  def test_junction_gap_does_not_reopen(self):
    gate, _, _ = run_gate([1.0] * frames(br.GATE_CLOSE + br.GATE_FADE + 50))
    _, g, st = run_gate([0.0] * frames(60) + [1.0] * frames(100), gate=gate)
    assert np.all(st == br.GATE_KR_OFF) and np.all(g == 0.0)

  def test_uncertain_holds(self):
    gate, _, _ = run_gate([1.0] * frames(80))
    z = gate.z
    run_gate([0.5] * frames(500), gate=gate)
    assert gate.z == z and gate.state == br.GATE_KR_ON

  def test_standing_still_moves_nothing(self):
    gate, _, _ = run_gate([1.0] * frames(80))
    z = gate.z
    run_gate([1.0] * 2000, ds=0.0, gate=gate)
    assert gate.z == z

  def test_map_hint_closes_over_its_distance(self):
    _, _, st = run_gate([0.5] * frames(br.GATE_MAP_CLOSE + 10), maph=True)
    assert (int(np.argmax(st == br.GATE_KR_OFF)) * DS) == pytest.approx(br.GATE_MAP_CLOSE, abs=2 * DS)

  def test_map_hint_does_not_override_an_unmarked_camera(self):
    # review S2: a 100 km/h limit on an unmarked rural road (Austria) must not switch Keep Right off
    _, g, st = run_gate([0.0] * frames(500), maph=True)
    assert np.all(st == br.GATE_KR_ON) and np.all(g == 1.0)

  def test_reversal_mid_fade_stays_bounded(self):
    # the road changes back while Keep Right fades out: g turns around without a step, its slope stays within the fade's peak slope
    gate, g1, _ = run_gate([1.0] * frames(br.GATE_CLOSE + br.GATE_FADE / 2))
    _, g2, _ = run_gate([0.0] * frames(br.GATE_OPEN + br.GATE_FADE + 20), gate=gate)
    g = np.r_[g1, g2]
    assert np.max(np.abs(np.diff(g))) <= 1.875 * DS / br.GATE_FADE * 1.01 and g[-1] == 1.0

  def test_no_flip_within_min_distance(self):
    rng = np.random.default_rng(3)
    ev = np.repeat(rng.choice([0.0, 1.0], 400), rng.integers(1, 60, 400))
    _, _, st = run_gate(ev)
    flips = np.where(np.diff(st) != 0)[0]
    assert len(flips) >= 2
    assert np.min(np.diff(flips)) * DS >= min(br.GATE_CLOSE, br.GATE_OPEN) - DS

  def test_disabled_fades_back_smoothly(self):
    gate, g0, _ = run_gate([1.0] * frames(br.GATE_CLOSE + br.GATE_FADE + 20))
    assert g0[-1] == 0.0
    _, g, st = run_gate([1.0] * frames(br.GATE_FADE + 20), enabled=False, gate=gate)
    assert np.all(st == br.GATE_KR_OFF)  # the road's state is kept
    assert np.all(np.diff(g) >= 0.0) and g[-1] == 1.0
    assert np.max(np.abs(np.diff(g))) < 2.0 * DS / br.GATE_FADE  # no step: at most the fade's peak slope (1.875 / fade) per frame

  def test_fade_is_c2_in_distance(self):
    _, g, _ = run_gate([1.0] * frames(br.GATE_CLOSE + br.GATE_FADE + 40))
    d1 = np.diff(g) / DS
    d2 = np.diff(d1) / DS
    # smootherstep: peak slope 1.875 / L, peak curvature 5.77 / L^2, both start and end at 0 (no step in value, slope or curvature)
    assert np.max(np.abs(d1)) <= 1.875 / br.GATE_FADE * 1.01
    assert np.max(np.abs(d2)) <= 5.78 / br.GATE_FADE ** 2 * 1.05
    i = np.nonzero(d1)[0]
    assert abs(d2[i[0] - 1]) < 1e-3 / br.GATE_FADE ** 2 * 100 and abs(d1[i[0]]) < 1e-3 / br.GATE_FADE
    # the curvature changes per frame by at most the smootherstep's third derivative (60 / L^3) x the frame's distance: no step
    assert np.max(np.abs(np.diff(d2))) <= 60.0 / br.GATE_FADE ** 3 * DS * 1.05


class FakeSM:
  def __init__(self, msg, age=0.1, seen=True):
    self.msg, self.seen, self.recv_time = msg, {'liveMapDataSP': seen}, {'liveMapDataSP': time.monotonic() - age}

  def __getitem__(self, k):
    return self.msg


def lmd(**kw):
  m = messaging.new_message('liveMapDataSP').liveMapDataSP
  for k, v in kw.items():
    setattr(m, k, v)
  return m


class TestMapHint:
  def test_speed_limit(self):
    assert map_marked_hint(FakeSM(lmd(speedLimitValid=True, speedLimit=120 / 3.6)))
    assert not map_marked_hint(FakeSM(lmd(speedLimitValid=True, speedLimit=80 / 3.6)))
    assert not map_marked_hint(FakeSM(lmd(speedLimitValid=False, speedLimit=120 / 3.6)))

  def test_exit_ahead(self):
    assert map_marked_hint(FakeSM(lmd(motorwayExitAheadRight=True)))
    assert map_marked_hint(FakeSM(lmd(motorwayExitAheadLeft=True)))

  def test_old_or_missing(self):
    assert not map_marked_hint(FakeSM(lmd(speedLimitValid=True, speedLimit=120 / 3.6), age=br.GATE_MAP_AGE + 1))
    assert not map_marked_hint(FakeSM(lmd(speedLimitValid=True, speedLimit=120 / 3.6), seen=False))


def drive_ctl(scenes, mode=MODE_RIGHT, **kw):
  ctl = BlendfulCorrection()
  out = []
  for sc in scenes:
    p = RightInputs(**kw)
    ctl.update(sc.model_output(), sc.v, True, sc.k, LAT_T, mode, p)
    out.append((ctl.c, p.gate_factor, ctl.right.a))
  return ctl, np.array(out)


class TestWiring:
  def test_unmarked_road_bit_identical(self):
    # core lane without a centre line, the car off centre: the gate stays open, every frame the car as before, bit for bit
    sc = [Scene(v=V, width=4.8, center=-0.4, edges=True, edge_half=3.2)] * frames(br.GATE_CLOSE + br.GATE_FADE + 200)
    _, a = drive_ctl(sc, road_gate=True)
    _, b = drive_ctl(sc, road_gate=False)
    assert np.array_equal(a, b)
    assert np.all(a[:, 1] == 1.0)

  def test_marked_road_hands_back_to_regular(self):
    n = frames(br.GATE_CLOSE + br.GATE_FADE + 400)
    sc = [Scene(v=V, width=3.5, center=-0.3, edges=True, edge_half=5.5)] * n
    ctl_on, a = drive_ctl(sc, road_gate=True)
    _, b = drive_ctl(sc, road_gate=False)
    _, reg = drive_ctl(sc, mode=MODE_REGULAR, road_gate=False)
    i_close = frames(br.GATE_CLOSE)
    assert np.array_equal(a[:i_close - 2, 0], b[:i_close - 2, 0])  # identical until the gate closes
    assert a[-1, 1] == 0.0 and a[-1, 2] == pytest.approx(0.0, abs=1e-6)  # Keep Right's share gone
    assert abs(b[-1, 0] - reg[-1, 0]) > 1e-5  # without the gate Right line differs from Regular here ...
    assert a[-1, 0] == pytest.approx(reg[-1, 0], abs=1e-6)  # ... with it, Right line drives as Regular
    # no step in the delivered correction or its rate while the gate fades
    dc = np.diff(a[:, 0])
    # FINAL_SHAPE: the rate of c changes by at most max(BUILD, RELEASE) / v^2 / SHAPE_SNAP_TIME per second
    assert np.max(np.abs(np.diff(dc))) <= max(br.BUILD, br.RELEASE) / V ** 2 / br.SHAPE_SNAP_TIME * DT_MDL * DT_MDL * 1.01

  def test_log_fields(self):
    ctl, _ = drive_ctl([Scene(v=V, width=3.5)] * frames(br.GATE_CLOSE + 30), road_gate=True)
    msg = messaging.new_message('blendfulInster')
    fill_log(msg.blendfulInster, ctl, MODE_RIGHT, V)
    bi = msg.blendfulInster
    assert bi.blendfulRoadGateState == br.GATE_KR_OFF
    assert 0.0 < bi.blendfulRoadGate < 1.0
    assert bi.blendfulRoadGateEvidence == 1.0 and bi.blendfulRoadGateFrame == pytest.approx(1.0) and not bi.blendfulRoadGateMap

  def test_car_message_from_bytes(self):
    """The message as loggerd writes it: serialised and read back from bytes (the car's reader), new fields and the old-log default."""
    ctl, _ = drive_ctl([Scene(v=V, width=3.5)] * frames(br.GATE_CLOSE + 30), road_gate=True)
    msg = messaging.new_message('blendfulInster')
    fill_log(msg.blendfulInster, ctl, MODE_RIGHT, V)
    back = messaging.log_from_bytes(msg.to_bytes()).blendfulInster
    assert back.blendfulRoadGate == pytest.approx(ctl.gate.g, rel=1e-6) and back.blendfulRoadGateState == ctl.gate.state
    assert back.blendfulRoadGateEvidence == pytest.approx(ctl.gate.z) and back.blendfulRoadGateFrame == pytest.approx(ctl.gate.e)
    old = messaging.new_message('blendfulInster')  # a message written before the gate existed: the gate reads 'allowed'
    old.blendfulInster.blendfulMode = MODE_RIGHT
    back_old = messaging.log_from_bytes(old.to_bytes()).blendfulInster
    assert back_old.blendfulRoadGate == 1.0 and back_old.blendfulRoadGateState == br.GATE_KR_ON
