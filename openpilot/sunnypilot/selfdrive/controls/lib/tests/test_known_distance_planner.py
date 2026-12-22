"""Planner glue of the known-distance braking rule (Inster 2A / 1A): settings off = no candidate, map-curve targets with
the model check (latched, tied to the point's distance), 20 km/h floor, events. Synthetic positions near (0, 0).
Offline only; not validated on the car."""
import math
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP, A_MAP_UNCONFIRMED
from openpilot.sunnypilot.selfdrive.controls.lib.known_distance_brake import A_COMF, KdSource
from openpilot.sunnypilot.selfdrive.controls.lib.roundabout import GPS_FIX_LATENCY, VDOP_MAX, RoundaboutList, RbState, \
  encode_list

M = 1.0 / 111319.49


class FakeSM(dict):
  def __init__(self, gps_svc, **kw):
    super().__init__(**kw)
    self.updated = {k: True for k in kw}
    self.recv_frame = {k: 1 for k in kw}
    self.logMonoTime = {k: 1_000_000_000 for k in kw}
    self.gps_svc = gps_svc

  def all_checks(self, service_list=None):
    return True


def model(curv_at=None, k=0.0, v=14.0):
  xs = [v * t for t in [i * 0.3125 for i in range(33)]]
  rates = [(k * v if (curv_at is not None and abs(x - curv_at) <= 15.0) else 0.0) for x in xs]
  return SimpleNamespace(position=SimpleNamespace(x=xs), orientationRate=SimpleNamespace(z=rates),
                         velocity=SimpleNamespace(x=[v] * 33))


def make_sm(planner, north=0.0, v=14.0, mdl=None, enabled=True):
  gps = SimpleNamespace(latitude=north * M, longitude=0.0, bearingDeg=0.0, horizontalAccuracy=0.0, verticalAccuracy=1.1, hasFix=True)
  return FakeSM(planner.gps_service, **{
    planner.gps_service: gps,
    'carControl': SimpleNamespace(enabled=enabled, cruiseControl=SimpleNamespace(override=False)),
    'carState': SimpleNamespace(gasPressed=False, vEgo=v, aEgo=0.0),
    'modelV2': mdl or model(v=v),
  })


@pytest.fixture
def planner():
  params = Params()
  params.put_bool("RoundaboutSlowdown", False)
  CP = structs.CarParams(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.5)
  CP_SP = structs.CarParamsSP()
  p = LongitudinalPlannerSP(CP, CP_SP, None)
  p.roundabout.list = RoundaboutList("/nonexistent/roundabouts.bin", load=False)   # no list: never loaded (failed)
  return p


def test_settings_off_no_candidate(planner):
  planner.scc.map.enabled = False
  sm = make_sm(planner)
  for _ in range(40):
    assert planner.update_known_distance(sm, 14.0, 0.0, 0.0) is None


def test_map_curve_unconfirmed_then_confirmed_latched(planner):
  planner.scc.map.enabled = True
  # one mapd point 120 m ahead needing 8 m/s (curvature 2/64)
  planner.scc.map.target_velocities = [{"latitude": 0.0, "longitude": 0.0, "velocity": 14.0},
                                       {"latitude": 120 * M, "longitude": 0.0, "velocity": 8.0}]
  sm = make_sm(planner)                             # model straight: not confirmed
  planner.update_known_distance(sm, 14.0, 0.0, 0.0)
  (key, val), = [(k, v) for k, v in planner.map_points.items() if v[0] < 14.0]
  assert val[2] is False
  # the model shows a curve of the same sharpness far from the point: still not confirmed (tied to the distance)
  sm = make_sm(planner, mdl=model(curv_at=30.0, k=2.0 / 64.0))
  sm.updated[planner.gps_service] = False
  planner.update_known_distance(sm, 14.0, 0.0, 0.0)
  assert planner.map_points[key][2] is False
  # now near the point: confirmed, and it stays confirmed when the model's curve disappears again
  sm = make_sm(planner, mdl=model(curv_at=planner.map_points[key][1], k=2.0 / 64.0))
  sm.updated[planner.gps_service] = False
  planner.update_known_distance(sm, 14.0, 0.0, 0.0)
  assert planner.map_points[key][2] is True
  sm = make_sm(planner)
  sm.updated[planner.gps_service] = False
  planner.update_known_distance(sm, 14.0, 0.0, 0.0)
  assert planner.map_points[key][2] is True and planner.map_curve_confirmed


def test_map_curve_floor_and_nearest_check(planner):
  planner.scc.map.enabled = True
  planner.scc.map.target_velocities = [{"latitude": -50 * M, "longitude": 0.0, "velocity": 14.0},
                                       {"latitude": 60 * M, "longitude": 0.0, "velocity": 3.0}]
  planner.update_known_distance(make_sm(planner), 14.0, 0.0, 0.0)
  assert planner.map_points and all(v[0] >= 20 / 3.6 - 1e-6 for v in planner.map_points.values())
  planner.scc.map.target_velocities = [{"latitude": 0.0, "longitude": 500 * M, "velocity": 14.0},
                                       {"latitude": 300 * M, "longitude": 500 * M, "velocity": 8.0}]
  planner.update_known_distance(make_sm(planner), 14.0, 0.0, 0.0)
  assert planner.map_points == {}                   # mapd's path is 500 m away: its list is not for this road
  # sparse nodes: the path passes 0 m from the car although both nodes are > 50 m away
  planner.scc.map.target_velocities = [{"latitude": -300 * M, "longitude": 0.0, "velocity": 14.0},
                                       {"latitude": 200 * M, "longitude": 0.0, "velocity": 8.0}]
  planner.update_known_distance(make_sm(planner), 14.0, 0.0, 0.0)
  # the fix (age 0 since publication) is GPS_FIX_LATENCY old: the car is v * latency further on
  assert len(planner.map_points) == 1 and abs(next(iter(planner.map_points.values()))[1] - (200.0 - 14.0 * GPS_FIX_LATENCY)) < 1.0


def test_unconfirmed_map_curve_brakes_gently(planner):
  planner.scc.map.enabled = True
  planner.scc.map.target_velocities = [{"latitude": 0.0, "longitude": 0.0, "velocity": 14.0},
                                       {"latitude": 60 * M, "longitude": 0.0, "velocity": 8.0}]
  a = 0.0
  for i in range(60):
    sm = make_sm(planner)
    sm.updated[planner.gps_service] = i % 20 == 0
    out = planner.update_known_distance(sm, 14.0, a, 0.0)
    a = out if out is not None else 0.0
  assert planner.kd.source == KdSource.mapCurve
  assert a >= -A_MAP_UNCONFIRMED - 1e-6 and planner.kd.a_cap <= A_COMF


def test_disengaged_no_candidate(planner):
  planner.scc.map.enabled = True
  planner.scc.map.target_velocities = [{"latitude": 30 * M, "longitude": 0.0, "velocity": 6.0}]
  out = planner.update_known_distance(make_sm(planner, enabled=False), 14.0, 0.0, 0.0)
  assert out is None and not math.isnan(planner.kd.a_out)


class FakePM:
  def __init__(self):
    self.sent = {}

  def send(self, name, msg):
    self.sent[name] = msg


def test_log_fields_filled(planner):
  planner.scc.map.enabled = True
  planner.scc.map.target_velocities = [{"latitude": 0.0, "longitude": 0.0, "velocity": 14.0},
                                       {"latitude": 60 * M, "longitude": 0.0, "velocity": 8.0}]
  sm = make_sm(planner)
  for _ in range(30):
    planner.update_known_distance(sm, 14.0, 0.0, 0.0)
    sm.updated[planner.gps_service] = False
  planner.resolver.distance = 0.0   # set by the resolver's update(), which this test does not run
  pm = FakePM()
  planner.publish_longitudinal_plan_sp(sm, pm)
  kd = pm.sent['longitudinalPlanSP'].longitudinalPlanSP.knownDistance
  assert kd.candidate and str(kd.source) == "mapCurve" and kd.branch in ("plan", "hold")
  assert kd.mapCurve.points >= 1 and kd.roundabout.listLoaded is False and str(kd.roundabout.state) == "unavailable"


def test_passed_map_point_never_comes_back(planner):
  """review round 2 R2-B2: a confirmed curve point at 0 m, the next mapd node 200 m on; the car passes the point and goes on
  with fixes at 1 Hz: the point is never a target again and the rule releases"""
  planner.scc.map.enabled = True
  planner.scc.map.target_velocities = [{"latitude": -300 * M, "longitude": 0.0, "velocity": 14.0},
                                       {"latitude": 0.0, "longitude": 0.0, "velocity": 8.0},
                                       {"latitude": 200 * M, "longitude": 0.0, "velocity": 14.0}]
  north, v, a = -150.0, 12.0, 0.0
  curve_key = ("map", 0.0, 0.0)
  for i in range(int(25 / 0.05)):
    sm = make_sm(planner, north=north, v=v, mdl=model(curv_at=-north if north < 0 else None, k=2.0 / 64.0, v=v))
    sm.updated[planner.gps_service] = i % 20 == 0
    out = planner.update_known_distance(sm, v, a, 1.0)
    a = out if out is not None else 1.0
    if north > 5.0:
      assert curve_key not in planner.map_points
      assert curve_key in planner.map_passed
    north += v * 0.05
  assert north > 140.0
  assert planner.kd_output is None or planner.kd_output > 0.9   # released (others ask +1.0)


def test_lost_fixes_keep_map_points(planner):
  """review round 3 R3-S2: one or two lost GPS messages do not drop the map points (carried by wheel speed)"""
  planner.scc.map.enabled = True
  planner.scc.map.target_velocities = [{"latitude": -50 * M, "longitude": 0.0, "velocity": 14.0},
                                       {"latitude": 150 * M, "longitude": 0.0, "velocity": 8.0}]
  sm = make_sm(planner)
  planner.update_known_distance(sm, 14.0, 0.0, 0.0)
  d0 = next(iter(planner.map_points.values()))[1]
  for _ in range(60):                                  # 3 s without a new fix, the message ages
    sm = make_sm(planner)
    sm.updated[planner.gps_service] = False
    sm.logMonoTime['carState'] += 3_000_000_000
    planner.update_known_distance(sm, 14.0, 0.0, 0.0)
  assert planner.map_points and abs(next(iter(planner.map_points.values()))[1] - (d0 - 60 * 14.0 * 0.05)) < 0.5


def test_map_points_need_a_good_vdop(planner):
  """the map-curve path uses the same fix gate as the roundabouts: VDOP above VDOP_MAX = no new fix taken"""
  planner.scc.map.enabled = True
  planner.scc.map.target_velocities = [{"latitude": 0.0, "longitude": 0.0, "velocity": 14.0},
                                       {"latitude": 120 * M, "longitude": 0.0, "velocity": 8.0}]
  sm = make_sm(planner)
  sm[planner.gps_service].verticalAccuracy = VDOP_MAX + 1.0
  planner.update_known_distance(sm, 14.0, 0.0, 0.0)
  assert planner.map_points == {}


def test_list_loads_in_slices_inside_the_loop_without_a_thread(planner, tmp_path, monkeypatch):
  """the list is loaded in slices by the planner's own cycles (no thread: plannerd runs SCHED_FIFO on one core, a thread held
  the loop for the whole ~6 s load on the car); the roundabout rule is unavailable until the last slice"""
  import threading
  import openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner as lp
  monkeypatch.setattr(lp, "RB_LOAD_BUDGET", 0.0)     # one slice per planner cycle
  south = [[round(-(12.0 + s) * M * 1e6), 0] for s in range(800, -1, -25)]
  path = tmp_path / "rb.bin"
  path.write_bytes(encode_list({"source": {"release": "synthetic", "roads_dat_sha256": "0" * 64}, "rings": [[0, 0, 120]]},
                               [(0, "primary", south, "0" * len(south))]))
  Params().put_bool("RoundaboutSlowdown", True)
  planner.roundabout.list = RoundaboutList(str(path), load=False)
  threads = threading.active_count()
  sm = make_sm(planner, north=-500.0)
  calls = 0
  while not planner.roundabout.list.loaded:
    planner.update_known_distance(sm, 14.0, 0.0, 0.0)
    calls += 1
    assert calls < 1000 and not planner.roundabout.list.failed
    if not planner.roundabout.list.loaded:
      assert planner.roundabout.state == RbState.unavailable and planner.kd_output is None
  assert calls > 3 and threading.active_count() == threads
  for _ in range(10):
    planner.update_known_distance(sm, 14.0, 0.0, 0.0)
  assert planner.roundabout.state != RbState.unavailable
