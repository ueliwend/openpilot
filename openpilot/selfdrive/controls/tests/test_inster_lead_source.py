"""Tests of the Inster lead source (selfdrive/controls/lib/inster_lead.py): S3radn, the owner's conservative rule with the
confidence band (S7c), the still-target fix, the release after a lost reading, the 3C flag and the low-speed override exception."""
import math
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib import inster_lead as il

DT = 0.05
RADAR_TO_CAMERA = 1.52


class FakeTrack:
  def __init__(self, tid, d, v_lead, v_ego, y=0.0, cnt=200):
    self.identifier, self.dRel, self.yRel, self.cnt = tid, d, y, cnt
    self.vRel = v_lead - v_ego
    self.vLead = v_lead

  def get_RadarState(self, model_prob=0.0):
    return {"dRel": self.dRel, "yRel": self.yRel, "vRel": self.vRel, "vLead": self.vLead, "vLeadK": self.vLead, "aLeadK": 0.0,
            "aLeadTau": 1.5, "present": True, "modelProb": model_prob, "radar": True, "radarTrackId": self.identifier}


def lead_msg(d, v, a=0.0):
  return SimpleNamespace(x=[d + RADAR_TO_CAMERA] * 6, y=[0.0] * 6, v=[v] * 6, a=[a] * 6, xStd=[59874.14] * 6, vStd=[59874.14] * 6,
                         yStd=[0.5] * 6)


def vision(msg, v_ego, model_v_ego, prob):
  rel = msg.v[0] - model_v_ego
  return {"dRel": msg.x[0] - RADAR_TO_CAMERA, "yRel": -msg.y[0], "vRel": rel, "vLead": v_ego + rel, "vLeadK": v_ego + rel,
          "aLeadK": msg.a[0], "aLeadTau": 0.3, "modelProb": prob, "present": True, "radar": False, "radarTrackId": -1}


def yrel(CP, CP_SP, d, msg):
  return d


PATH = SimpleNamespace(x=list(np.linspace(0, 200, 33)), y=[0.0] * 33)


def run(src, steps, v_ego, track, cam_d, cam_v, matched=True, prob=1.0):
  """steps cycles with a fixed scene; matched = radard's own match (else today flipped to the camera's estimate)"""
  out = None
  for _ in range(steps):
    tracks = {track.identifier: track} if track is not None else {}
    lead_one = track.get_RadarState(prob) if (matched and track is not None) else vision(lead_msg(cam_d, cam_v), v_ego, v_ego, prob)
    out = src.update(lead_one, tracks, lead_msg(cam_d, cam_v), v_ego, v_ego, prob, True, PATH, None, None, DT)
  return out


def new():
  return il.InsterLeadSource(vision, yrel)


def test_smootherstep_c2_ends():
  for x in (0.0, 1.0):
    h = 1e-6
    d1 = (il.smootherstep(x + h) - il.smootherstep(x - h)) / (2 * h)
    d2 = (il.smootherstep(x + h) - 2 * il.smootherstep(x) + il.smootherstep(x - h)) / h ** 2
    assert abs(d1) < 1e-4 and abs(d2) < 1e-2
  assert il.smootherstep(0.5) == 0.5


def test_far_from_the_band_is_s3radn():
  # TTC 20 s (radar), camera 4 m nearer and 1 m/s slower: no conservative mode, radar followed
  v = 25.0
  out = run(new(), 40, v, FakeTrack(1, 60.0, 22.0, v), 56.0, 21.0)
  assert out["radar"] and abs(out["dRel"] - 60.0) < 1e-9


def test_rule_takes_the_shorter_ttc_reading_as_a_whole():
  # radar 30 m at 20 m/s (TTC 6 s from 25 m/s), camera 26 m at 19 m/s (TTC 4.3 s): the camera's distance AND speed
  v = 25.0
  src = new()
  out = run(src, 60, v, FakeTrack(1, 30.0, 20.0, v, cnt=5), 26.0, 19.0)
  assert abs(out["dRel"] - 26.0) < 0.05 and abs(out["vLead"] - 19.0) < 0.05
  assert src.rule.w > 0.99 and src.rule.s > 0.99
  # the output is nearer than the radar, the base is that radar track: radar-type for 3C
  assert out["radar"] and out["radarTrackId"] == 1


def test_confident_radar_lowers_the_band():
  # TTC 4.5 s on the camera only: S7c with a confident radar (old track, matched, in path, trend = Doppler) stays on the radar
  v = 20.0
  src = new()
  tr = FakeTrack(1, 40.0, 20.0, v, cnt=200)       # radar: not closing
  out = run(src, 60, v, tr, 36.0, 12.0)             # camera: TTC 36 / 8 = 4.5 s
  assert src.conf
  assert src.rule.w < 0.01 and out["dRel"] == 40.0
  src2 = new()
  out2 = run(src2, 60, v, FakeTrack(2, 40.0, 20.0, v, cnt=5), 36.0, 12.0)   # young track: not confident -> 7 -> 5 s band
  assert not src2.conf and src2.rule.w > 0.5 and out2["dRel"] < 39.0


def test_hysteresis_leaves_later_without_a_step():
  h = il.Hyst()
  assert h.update(6.0, 7.0, 5.0, 0.5) == il.smootherstep(0.5)
  u = h.update(7.2, 7.0, 5.0, 0.5)            # back above the entry band: still in (leave curve 7.5 -> 5.5)
  assert u > 0.0 and abs(u - il.smootherstep((7.5 - 7.2) / 2.0)) < 1e-12
  assert h.update(7.6, 7.0, 5.0, 0.5) == 0.0


def test_still_radar_the_camera_does_not_confirm_takes_no_part():
  # radar track still at 40 m (TTC 2.9 s at 14 m/s), camera sees the car at 38 m moving 12 m/s: never the still reading
  v = 14.0
  src = new()
  tr = FakeTrack(1, 40.0, 0.0, v, cnt=200)
  out_m = run(src, 10, v, tr, 38.0, 12.0, matched=True)   # today matched the still track: the build follows it as today
  assert out_m["radar"] and out_m["radarTrackId"] == 1 and out_m["dRel"] == 40.0 and out_m["vLead"] == 0.0
  out = run(src, 60, v, tr, 38.0, 12.0, matched=False)
  assert out["vLead"] > 10.0
  assert not out["radar"]


def test_s3radn_continues_the_same_car_within_the_gate_only_if_plausible():
  v = 20.0
  src = new()
  tr = FakeTrack(1, 50.0, 19.0, v)
  run(src, 10, v, tr, 50.0, 19.0, matched=True)              # sane match: association
  out = run(src, 5, v, tr, 46.0, 19.0, matched=False)        # today flips to the camera (4 m, inside 25 %): radar kept
  assert out["radar"] and out["dRel"] == 50.0
  src2 = new()
  tr2 = FakeTrack(2, 50.0, 1.5, v)                           # radar 1.5 m/s, model 19 m/s: implausible as in radard
  run(src2, 10, v, tr2, 50.0, 19.0, matched=True)
  out2 = run(src2, 5, v, tr2, 46.0, 19.0, matched=False)
  assert not out2["radar"] and abs(out2["dRel"] - 46.0) < 1e-9


def test_release_after_a_lost_reading_starts_at_the_last_value_and_never_exceeds_the_base():
  v = 25.0
  src = new()
  tr = FakeTrack(1, 30.0, 20.0, v, cnt=5)
  last = run(src, 60, v, tr, 26.0, 19.0)                     # in conservative mode on the camera's 26 m
  # the camera's lead disappears (prob 0): radard's lead is the radar at 30 m; the output starts near 26 m and rises smoothly;
  # the camera read the car accelerating (+1.0 m/s^2): in the release the acceleration is capped at the radar's 0.0 as well
  src.rule.last["aLeadK"] = 1.0
  outs = []
  for _ in range(30):
    out = src.update(tr.get_RadarState(0.0), {1: tr}, lead_msg(26.0, 19.0), v, v, 0.0, True, PATH, None, None, DT)
    outs.append(out["dRel"])
    assert out["dRel"] <= 30.0 + 1e-9 and out["vLead"] <= 20.0 + 1e-9 and out["aLeadK"] <= 0.0 + 1e-9
  assert abs(outs[0] - last["dRel"]) < 0.5
  assert np.all(np.diff(outs) >= -1e-9) and outs[-1] > 29.9


def test_no_release_from_a_small_weight():
  r = il.ConsRule()
  base = {"present": True, "dRel": 30.0, "vLead": 20.0, "vLeadK": 20.0, "aLeadK": 0.0, "radar": True, "radarTrackId": 1}
  cam = dict(base, dRel=34.0, vLead=15.0, vLeadK=15.0, radar=False, radarTrackId=-1)
  radar = dict(base)
  r.update(base, cam, radar, False, 20.0, DT)   # camera TTC 6.8 s: weight smootherstep(0.1) ~ 0.009, in mode but small
  assert 1e-6 < r.w < il.REL_W_MIN
  assert r.last is None
  out = r.update(base, None, radar, False, 20.0, DT)
  assert out is base


def test_low_speed_override_by_another_nearer_track_stays():
  v = 2.0
  src = new()
  tr = FakeTrack(1, 10.0, 0.0, v)
  other = FakeTrack(7, 6.0, 0.0, v)
  run(src, 5, v, tr, 10.0, 0.0)
  out = src.update(tr.get_RadarState(1.0), {1: tr, 7: other}, lead_msg(10.0, 0.0), v, v, 1.0, True, PATH, None, None, DT)
  assert out["radarTrackId"] == 7 and out["modelProb"] == 0.0


def test_low_speed_override_not_by_the_same_cars_track_within_half_a_metre():
  # at 2 m/s camera and radar give the stopped car the same TTC (2.5 s), the camera 0.3 m farther: the rule blends to ~5.15 m;
  # today's override would replace that by the radar-only pick (modelProb 0: 3C drops its shift); the same car's own track
  # within 0.5 m does not
  v = 2.0
  src = new()
  tr = FakeTrack(1, 5.0, 0.0, v)
  out = run(src, 80, v, tr, 5.3, -0.12)
  assert 5.0 < out["dRel"] < 5.3
  assert out["modelProb"] == 1.0 and out["radar"] and out["radarTrackId"] == 1


def test_weights_have_no_step():
  # a TTC ramp through the band: the weight's per-cycle change stays small (smootherstep + two lags), no step
  r = il.ConsRule(conf_band=False)
  ws = []
  for i in range(200):
    d = 60.0 - 0.25 * i
    base = {"present": True, "dRel": d, "vLead": 15.0, "vLeadK": 15.0, "aLeadK": 0.0, "radar": True, "radarTrackId": 1}
    r.update(base, dict(base, radar=False, radarTrackId=-1), dict(base), False, 20.0, DT)
    ws.append(r.w)
  dw = np.abs(np.diff(ws))
  assert max(ws) > 0.99 and dw.max() < 0.06
  assert not math.isnan(ws[-1])
