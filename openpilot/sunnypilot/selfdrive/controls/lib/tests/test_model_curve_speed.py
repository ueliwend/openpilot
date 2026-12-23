"""Curve speed from the driving model's path (Inster O5): the curve-speed law, the optional confirmation over CONFIRM_T, targets at a
known distance, the hold in the curve, the planner glue (SCC Vision's target replaced, setting off = nothing) and C2 of the braking
in a closed loop. Synthetic model paths. Offline only; not validated on the car."""
import math
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib import model_curve_speed as M
from openpilot.sunnypilot.selfdrive.controls.lib.known_distance_brake import KnownDistanceBrake, KdSource, A_LATE, SNAP_LATE
from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP, LongitudinalPlanSource

DT = 0.05


def path(v, curve_at=None, k=0.0, half=15.0):
  """33 points over 10 s at speed v; curvature k within +-half m of curve_at"""
  xs = [v * i * 0.3125 for i in range(33)]
  rates = [k * v if (curve_at is not None and abs(x - curve_at) <= half) else 0.0 for x in xs]
  return xs, rates, [v] * 33


def test_law_speed_rises_with_radius_and_is_capped():
  last = 0.0
  for r in [5, 10, 20, 22.6, 30, 40.4, 50, 61.4, 75, 90.5, 100, 115.45, 140, 166.8, 200, 227.15, 300, 400, 600, 750, 2000]:
    v = M.curve_speed(1.0 / r)
    assert v >= last - 1e-9
    assert M.lat_law(r) <= M.A_LAT_MAX
    last = v
  assert M.lat_law(22.6) == pytest.approx(2.2579, abs=5e-4)    # results/2026-12-23_curve_law_c2: the owner's upper quartile there
  assert M.lat_law(40.4) == pytest.approx(2.0948, abs=5e-4)
  assert M.lat_law(1e4) == 2.0


def law_grid(r0=5.0, r1=1500.0, n=60001):
  return [r0 + (r1 - r0) * i / (n - 1) for i in range(n)]


def test_law_is_one_monotone_c2_curve_with_the_floor():
  """owner 22 Dec 2026: one C2 curve, no plateau or bump. a falls with the radius, never below the floor 2.0 nor above his 90th
  percentile 2.45; exactly 2.0 from R 70 m (63.7 m); the curve speed rises; no step in the second derivative of a (finite differences on a
  fine grid: the largest change between neighbouring steps is a small fraction of the largest value)"""
  rs = law_grid()
  a = [M.lat_law(r) for r in rs]
  assert all(x2 <= x1 + 1e-12 for x1, x2 in zip(a, a[1:], strict=False))
  assert min(a) == 2.0 and max(a) <= 2.45
  assert all(x == 2.0 for r, x in zip(rs, a, strict=True) if r >= 70.0)
  v = [math.sqrt(x * r) for r, x in zip(rs, a, strict=True)]
  assert all(v2 > v1 for v1, v2 in zip(v, v[1:], strict=False))
  h = rs[1] - rs[0]
  d2 = [(a[i + 1] - 2 * a[i] + a[i - 1]) / h ** 2 for i in range(1, len(a) - 1)]
  steps = [abs(y - x) for x, y in zip(d2, d2[1:], strict=False)]
  assert max(steps) < 1e-2 * max(abs(x) for x in d2)   # 3e-3 measured; the old table's knots: steps of order 1


def test_smooth_max_is_c2_and_never_below_either_input():
  for x in [1.8, 1.9, 1.95, 2.0, 2.05, 2.1, 2.2]:
    y = M.smooth_max(2.0, x, 0.1)
    assert y >= max(2.0, x) - 1e-15
  assert M.smooth_max(2.0, 1.9, 0.1) == 2.0 and M.smooth_max(2.0, 2.1, 0.1) == pytest.approx(2.1, abs=1e-15)
  # value, slope and curvature match at both ends of the blend
  e = 1e-6
  for s_end, slope, val in ((-1.0, 0.0, 2.0), (1.0, 1.0, 2.1)):
    x = 2.0 + 0.1 * s_end
    assert M.smooth_max(2.0, x, 0.1) == pytest.approx(val, abs=1e-12)
    assert (M.smooth_max(2.0, x + e, 0.1) - M.smooth_max(2.0, x - e, 0.1)) / (2 * e) == pytest.approx(slope, abs=1e-6)
    c = (M.smooth_max(2.0, x + e, 0.1) - 2 * M.smooth_max(2.0, x, 0.1) + M.smooth_max(2.0, x - e, 0.1)) / e ** 2
    assert abs(c) < 1e-2


def test_straight_no_target():
  m = M.ModelCurveSpeed()
  for i in range(40):
    xs, r, v = path(14.0)
    assert m.update(xs, r, v, 14.0, DT, i, 20.0) == []


def test_single_frame_curve_does_not_brake(monkeypatch):
  monkeypatch.setattr(M, 'CONFIRM_T', 0.6)
  m = M.ModelCurveSpeed()
  out = []
  for i in range(40):
    xs, r, v = path(14.0, curve_at=80.0, k=1 / 40.0) if i == 10 else path(14.0)
    out += m.update(xs, r, v, 14.0, DT, i, 20.0)
  assert not [t for t in out if t.key == M.KEY_AHEAD]


def test_confirmed_curve_gives_target_at_its_distance(monkeypatch):
  monkeypatch.setattr(M, 'CONFIRM_T', 0.6)
  m = M.ModelCurveSpeed()
  odo = 0.0
  got = None
  for i in range(30):
    odo += 14.0 * DT
    xs, r, v = path(14.0, curve_at=100.0 - odo, k=1 / 40.0)
    out = m.update(xs, r, v, 14.0, DT, i, 20.0)
    ahead = [t for t in out if t.key == M.KEY_AHEAD]
    if i < int(M.CONFIRM_T / DT) - 6:
      assert not ahead                          # not before CONFIRM_T of frames agreed
    if ahead:
      got = ahead[0]
  assert got is not None and got.source == KdSource.modelCurve
  assert got.v == pytest.approx(M.curve_speed(1 / 40.0), rel=1e-6)
  # the nearest point of the window, about (100 - 15) m from where the car was then
  assert 60.0 < got.d < 100.0


def test_moving_curve_position_is_not_confirmed(monkeypatch):
  monkeypatch.setattr(M, 'CONFIRM_T', 0.6)
  m2 = M.ModelCurveSpeed()
  out2 = []
  for i in range(30):
    xs, r, v = path(14.0, curve_at=30.0 + 60.0 * (i % 2), k=1 / 40.0, half=3.0)   # jumps 60 m: never one place
    out2 += [t for t in m2.update(xs, r, v, 14.0, DT, i, 20.0) if t.key == M.KEY_AHEAD]
  assert not out2


def test_hold_in_the_curve_only_below_the_set_speed():
  m = M.ModelCurveSpeed()
  xs, r, v = path(8.0, curve_at=0.0, k=1 / 30.0, half=20.0)
  here = [t for t in m.update(xs, r, v, 8.0, DT, 0, 20.0) if t.key == M.KEY_HERE]
  assert here and here[0].hold and here[0].v == pytest.approx(M.curve_speed(1 / 30.0))
  m = M.ModelCurveSpeed()
  here = [t for t in m.update(xs, r, v, 8.0, DT, 0, 5.0) if t.key == M.KEY_HERE]
  assert not here
  # well below the curve speed (more than HOLD_MARGIN): no hold, so the rule does not cap the car's acceleration
  m = M.ModelCurveSpeed()
  vh = M.curve_speed(1 / 30.0)
  here = [t for t in m.update(xs, r, v, vh - M.HOLD_MARGIN - 0.2, DT, 0, 20.0) if t.key == M.KEY_HERE]
  assert not here


def test_hold_allows_at_most_half_a_metre_per_second_squared_when_it_starts():
  """where the hold starts (HOLD_MARGIN below the curve speed) its speed law allows +0.5 m/s^2, at the curve speed 0"""
  from openpilot.sunnypilot.selfdrive.controls.lib.known_distance_brake import speed_law
  vh = M.curve_speed(1 / 30.0)
  t = [x for x in M.ModelCurveSpeed().update(*path(8.0, curve_at=0.0, k=1 / 30.0, half=20.0), vh - M.HOLD_MARGIN + 0.01, DT, 0, 20.0)
       if x.key == M.KEY_HERE][0]
  assert speed_law(t, vh - M.HOLD_MARGIN) == pytest.approx(0.5, abs=1e-6)
  assert speed_law(t, vh) == pytest.approx(0.0, abs=1e-9)


def test_model_frames_stop_after_confirmation_no_exception(monkeypatch):
  """the model's frames stop coming (same id) after a curve was confirmed, longer than TARGET_T: the target takes the newest
  frame's value, no error (with the shipped constants the confirmation lapses first; a shorter TARGET_T reaches this path)"""
  monkeypatch.setattr(M, 'TARGET_T', 0.05)
  monkeypatch.setattr(M, 'CONFIRM_T', 0.6)
  m = M.ModelCurveSpeed()
  for i in range(20):
    xs, r, v = path(14.0, curve_at=100.0 - 14.0 * DT * i, k=1 / 40.0)
    m.update(xs, r, v, 14.0, DT, i, 20.0)
  for _ in range(3):                            # 0.15 s without a new frame (> TARGET_T, the window still confirms)
    out = [t for t in m.update(xs, r, v, 14.0, DT, 19, 20.0) if t.key == M.KEY_AHEAD]
  assert out and out[0].v == pytest.approx(M.curve_speed(1 / 40.0))


def test_without_confirmation_the_newest_point_is_the_target(monkeypatch):
  """CONFIRM_T = 0 (option O5 of results/2026-12-20_curves, shipped): target from the first frame on"""
  assert M.CONFIRM_T == 0.0
  monkeypatch.setattr(M, 'CONFIRM_T', 0.0)
  m = M.ModelCurveSpeed()
  xs, r, v = path(14.0, curve_at=80.0, k=1 / 40.0)
  out = [t for t in m.update(xs, r, v, 14.0, DT, 0, 20.0) if t.key == M.KEY_AHEAD]
  assert out and out[0].v == pytest.approx(M.curve_speed(1 / 40.0))
  out = [t for t in m.update(xs, r, v, 14.0, DT, 0, 20.0) if t.key == M.KEY_AHEAD]   # the same frame again: still there
  assert out


def test_stale_frame_gives_no_target_without_confirmation(monkeypatch):
  """no confirmation: when the model's frames stop, the last frame's curve stops being a target after FRAME_MAX_AGE"""
  monkeypatch.setattr(M, 'CONFIRM_T', 0.0)
  m = M.ModelCurveSpeed()
  xs, r, v = path(14.0, curve_at=80.0, k=1 / 40.0)
  assert [t for t in m.update(xs, r, v, 14.0, DT, 0, 20.0) if t.key == M.KEY_AHEAD]
  n = int(M.FRAME_MAX_AGE / DT) + 2
  for _ in range(n):                            # the same frame id: no new frame
    out = [t for t in m.update(xs, r, v, 14.0, DT, 0, 20.0) if t.key == M.KEY_AHEAD]
  assert not out


def test_odd_model_values_no_exception_and_no_stop_request():
  """NaN / inf in the model's path: no exception; an infinite rate is taken as R 5 m, never as a request to stop"""
  m = M.ModelCurveSpeed()
  xs, r, v = path(14.0)
  r = list(r)
  r[5], r[6] = float('nan'), float('inf')
  vv = list(v)
  vv[7] = float('nan')
  out = m.update(xs, r, vv, 14.0, DT, 0, 20.0)
  assert all(math.isfinite(t.v) and t.v >= M.curve_speed(M.K_MAX) - 1e-9 for t in out)
  assert M.lat_law(float('nan')) == M.LAW_FLOOR   # a finite value: taken as straight
  assert M.lat_law(float('inf')) == M.LAW_FLOOR
  assert M.lat_law(1e300) == M.LAW_FLOOR           # no OverflowError in the power
  assert M.curve_speed(float('inf')) == pytest.approx(M.curve_speed(M.K_MAX))


def test_no_target_while_the_curve_speed_is_above_the_cars_speed():
  m = M.ModelCurveSpeed()
  xs, r, v = path(8.0, curve_at=60.0, k=1 / 300.0)         # R 300 m: curve speed ~24 m/s, car at 8 m/s
  assert not [t for t in m.update(xs, r, v, 8.0, DT, 0, 30.0) if t.key == M.KEY_AHEAD]


def test_rule_switches_off_between_curves():
  """after braking for a tight curve, a later mild curve needing less than the 0.5 m/s^2 start gives no braking (the rule's
  state does not stay on from one curve to the next; opus review)"""
  m = M.ModelCurveSpeed()
  kd = KnownDistanceBrake(0.5, DT)
  v, a_prev, i = 14.0, 0.0, 0
  for _ in range(60):                                       # a tight curve 60 m ahead: the rule brakes
    xs, r, vv = path(v, curve_at=60.0 - 14.0 * DT * i, k=1 / 40.0)
    kd.update(m.update(xs, r, vv, v, DT, i, 20.0), v, a_prev, 0.0, True)
    a_prev = min(kd.a_out if kd.has_candidate else 0.0, 0.0)
    i += 1
  assert kd.has_candidate
  v = 14.0                                                  # later: straight road back at speed (the first curve is over) ...
  for _ in range(80):
    xs, r, vv = path(v)
    kd.update(m.update(xs, r, vv, v, DT, i, 20.0), v, a_prev, 0.0, True)
    a_prev = kd.a_out if kd.has_candidate else 0.0
    i += 1
  assert not kd.has_candidate                               # released
  outs = []
  for _ in range(80):                                       # ... then a mild curve: R 90 m at 150 m, 13.4 m/s, need ~0.05 m/s^2
    xs2, r2, vv2 = path(v, curve_at=150.0, k=1 / 90.0)
    kd.update(m.update(xs2, r2, vv2, v, DT, i, 20.0), v, a_prev, 0.0, True)
    a_prev = kd.a_out if kd.has_candidate else 0.0
    outs.append(a_prev)
    i += 1
  assert min(outs) > -0.05                                  # no braking below the start threshold: the state did not carry over


def test_repeated_frame_is_counted_once(monkeypatch):
  monkeypatch.setattr(M, 'CONFIRM_T', 0.6)
  m = M.ModelCurveSpeed()
  xs, r, v = path(14.0, curve_at=80.0, k=1 / 40.0)
  for _ in range(40):                           # the same frame id for 2 s: one frame only, never confirmed
    out = m.update(xs, r, v, 14.0, DT, 7, 20.0)
  assert not [t for t in out if t.key == M.KEY_AHEAD]


def test_closed_loop_braking_is_c2_and_reaches_the_curve_speed():
  """50 km/h towards a curve of R 40 m first seen 120 m ahead: braking within A_LATE, the jerk changes at most SNAP_LATE per s,
  at the curve within 1.5 km/h of its curve speed"""
  m = M.ModelCurveSpeed()
  kd = KnownDistanceBrake(0.5, DT)
  v, s, a_prev = 50 / 3.6, 0.0, 0.0
  curve = 120.0
  acc = []
  for i in range(400):
    d = curve - s
    xs, r, vv = path(v, curve_at=d if d > -15 else None, k=1 / 40.0)
    kd.update(m.update(xs, r, vv, v, DT, i, 50 / 3.6), v, a_prev, 0.0, True)
    a = kd.a_out if kd.has_candidate else 0.0
    a = min(a, 0.0)
    acc.append(a)
    a_prev = a
    v = max(0.0, v + a * DT)
    s += v * DT
    if s >= curve:
      break
  assert min(acc) >= -A_LATE - 1e-6
  jerk = [(b - a) / DT for a, b in zip(acc, acc[1:], strict=False)]
  snap = [(b - a) / DT for a, b in zip(jerk, jerk[1:], strict=False)]
  assert max(abs(x) for x in snap) <= SNAP_LATE + 1e-6
  assert v * 3.6 <= M.curve_speed(1 / 40.0) * 3.6 + 1.5


class FakeSM(dict):
  def __init__(self, **kw):
    super().__init__(**kw)
    self.updated = dict.fromkeys(kw, True)
    self.recv_frame = dict.fromkeys(kw, 1)
    self.logMonoTime = dict.fromkeys(kw, 1_000_000_000)


@pytest.fixture
def planner():
  params = Params()
  params.put_bool("RoundaboutSlowdown", False)
  CP = structs.CarParams(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.5)
  p = LongitudinalPlannerSP(CP, structs.CarParamsSP(), None)
  p.roundabout.list.loaded = False
  p.scc.map.enabled = False
  return p


def make_sm(planner, i, v, d_curve):
  xs, r, vv = path(v, curve_at=d_curve, k=1 / 40.0)
  sm = FakeSM(**{
    planner.gps_service: SimpleNamespace(latitude=0.0, longitude=0.0, bearingDeg=0.0, horizontalAccuracy=0.0, verticalAccuracy=1.1, hasFix=True),
    'carControl': SimpleNamespace(enabled=True, cruiseControl=SimpleNamespace(override=False)),
    'carState': SimpleNamespace(gasPressed=False, vEgo=v, aEgo=0.0, vCruise=80.0),
    'modelV2': SimpleNamespace(position=SimpleNamespace(x=xs), orientationRate=SimpleNamespace(z=r), velocity=SimpleNamespace(x=vv)),
  })
  sm.logMonoTime['modelV2'] = 1_000_000_000 + i * 50_000_000
  return sm


def test_planner_model_curve_candidate(planner):
  planner.scc.vision.enabled = True
  out = None
  for i in range(30):
    out = planner.update_known_distance(make_sm(planner, i, 14.0, 70.0 - 14.0 * DT * i), 14.0, 0.0, 0.0)
  assert out is not None and out < 0.0
  assert planner.kd.source == KdSource.modelCurve
  assert planner.model_curve.v_target == pytest.approx(M.curve_speed(1 / 40.0))


def test_planner_model_curve_with_capnp_readers(planner):
  """the car's SubMaster gives modelV2 as a capnp reader (decoded from bytes); its lists do not slice in pycapnp 2.1.0. The planner
  must run on them and give the same result as on Python lists (22 Dec 2026: push 10 raised TypeError here, plannerd crash)"""
  from openpilot.cereal import log
  import openpilot.cereal.messaging as messaging
  planner.scc.vision.enabled = True
  outs = []
  for i in range(30):
    sm = make_sm(planner, i, 14.0, 70.0 - 14.0 * DT * i)
    m = messaging.new_message('modelV2')
    m.modelV2.position.x = sm['modelV2'].position.x
    m.modelV2.orientationRate.z = sm['modelV2'].orientationRate.z
    m.modelV2.velocity.x = sm['modelV2'].velocity.x
    with log.Event.from_bytes(m.to_bytes()) as ev:
      sm['modelV2'] = ev.modelV2
      outs.append(planner.update_known_distance(sm, 14.0, 0.0, 0.0))
  assert outs[-1] is not None and outs[-1] < 0.0
  assert planner.kd.source == KdSource.modelCurve
  assert planner.model_curve.v_target == pytest.approx(M.curve_speed(1 / 40.0), rel=1e-5)   # float32 in the message


def test_planner_setting_off_no_model_curve(planner):
  planner.scc.vision.enabled = False
  out = None
  for i in range(30):
    out = planner.update_known_distance(make_sm(planner, i, 14.0, 70.0 - 14.0 * DT * i), 14.0, 0.0, 0.0)
  assert out is None


def test_screen_mark_follows_the_model_curve_rule(planner):
  """the 'SCC-V' mark shows the rule that acts: active while the known-distance rule follows a model-curve target"""
  assert planner.model_curve_replaces_vision()
  planner.kd.active, planner.kd.source = True, KdSource.modelCurve
  assert planner.model_curve_acting()
  planner.kd.source = KdSource.roundabout
  assert not planner.model_curve_acting()
  planner.kd.active, planner.kd.source = False, KdSource.modelCurve
  assert not planner.model_curve_acting()


def test_scc_vision_target_no_longer_used(planner):
  planner.scc.vision.output_v_target = 3.0    # what SCC Vision would ask: far below the set speed
  planner.scc.update = lambda *a, **k: None
  sm = {'carState': SimpleNamespace(vCruiseCluster=80.0), 'carControl': SimpleNamespace(enabled=True, cruiseControl=SimpleNamespace(override=False))}
  planner.resolver = SimpleNamespace(update=lambda *a, **k: None, speed_limit=0.0, speed_limit_final_last=0.0, distance=0.0,
                                     speed_limit_valid=False, speed_limit_last_valid=False)
  planner.sla.update = lambda *a, **k: None
  planner.sla.output_v_target = 1e3
  planner.scc.map.output_v_target = 1e3
  v, _ = planner.update_targets(sm, 14.0, 0.0, 80 / 3.6)
  assert v == pytest.approx(80 / 3.6)
  assert planner.source == LongitudinalPlanSource.cruise
