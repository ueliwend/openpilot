"""Free-road pick-up (Inster 4A-M, owner 21 Dec 2026 10:10): profile, setting off = today, gates, C2 ramp, finish without overshoot,
map gate, planner glue. Synthetic messages. Offline only; not validated on the car."""
from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car import structs
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib import free_road_pickup as frp_mod
from openpilot.sunnypilot.selfdrive.controls.lib.free_road_pickup import FreeRoadPickup, MapAhead, a_max_profile, a_ceiling, a_power, \
  A_ROLL, A_MAX, V_ROLL, V_FULL, T_ON, T_OFF, G_LEAD, G_BRAKE, G_REQUEST, G_PLAN, G_CURVE, G_MAP, G_GAS, G_SPEED, G_TARGET, \
  G_STOP, G_OFF, G_KNOWN

N = 33
T_IDXS = frp_mod.T_IDXS


def model(v, a=0.0, bp=0.02, plan_dv=0.0, wz=0.0, lead_prob=0.0, stop=False, n=N):
  return SimpleNamespace(
    velocity=SimpleNamespace(x=[v + plan_dv * min(t / 6.0, 1.0) for t in T_IDXS][:n]),
    orientationRate=SimpleNamespace(z=[wz] * n),
    leadsV3=[SimpleNamespace(prob=lead_prob)],
    action=SimpleNamespace(desiredAcceleration=a, shouldStop=stop),
    meta=SimpleNamespace(disengagePredictions=SimpleNamespace(brakePressProbs=[bp] * 6)))


def sm_for(v, gas=False, radar_lead=False, **kw):
  return {
    'modelV2': model(v, **kw),
    'carState': SimpleNamespace(vEgo=v, gasPressed=gas),
    'carControl': SimpleNamespace(cruiseControl=SimpleNamespace(override=False)),
    'radarState': SimpleNamespace(leadOne=SimpleNamespace(present=radar_lead)),
  }


def opened(v=15.0, v_t=25.0):
  """a pick-up object whose lead-free time is satisfied and whose ramp is fully open"""
  f = FreeRoadPickup()
  for _ in range(int((5.0 + 1.0 + T_ON) / DT_MDL) + 5):
    f.update(sm_for(v), True, True, 0.0, 0.0, v_t, True)
  assert f.w == 1.0
  return f


def test_profile_values_and_c2():
  assert a_max_profile(0.0) == A_ROLL and a_max_profile(V_ROLL) == A_ROLL == 0.4
  assert a_max_profile(V_FULL) == pytest.approx(A_MAX) and A_MAX == 1.2
  for kph in (35.0, 50.0, 80.0, 120.0, 145.0, 160.0):
    assert a_max_profile(kph * CV.KPH_TO_MS) == pytest.approx(1.2)
  v = np.linspace(0.0, 50.0, 50001)
  a = np.array([a_max_profile(x) for x in v])
  assert np.all(np.diff(a) >= -1e-12)                          # monotone
  dv = v[1] - v[0]
  d1 = np.diff(a) / dv
  d2 = np.diff(d1) / dv
  assert np.max(np.abs(np.diff(d1))) < 1e-3                     # no step in the slope (C1)
  assert np.max(np.abs(np.diff(d2))) < 0.05                     # no step in the curvature (C2): smootherstep's ends are flat to 2nd order
  assert abs(d1[np.searchsorted(v, V_ROLL) + 1]) < 1e-3 and abs(d1[np.searchsorted(v, V_FULL) + 1]) < 1e-3


def test_ceiling_is_what_the_car_can_deliver():
  """below ~90 km/h the owner's profile; above, smoothly capped by the traction-power curve (never above either)"""
  for kph in (5.0, 20.0, 35.0, 60.0, 80.0):
    assert a_ceiling(kph * CV.KPH_TO_MS) == pytest.approx(a_max_profile(kph * CV.KPH_TO_MS), abs=0.01)
  for kph in (100.0, 120.0, 145.0, 160.0):
    v = kph * CV.KPH_TO_MS
    assert a_ceiling(v) <= min(a_max_profile(v), a_power(v)) + 1e-9
  assert a_ceiling(120 * CV.KPH_TO_MS) == pytest.approx(0.86, abs=0.02)
  v = np.linspace(20.0, 45.0, 25001)
  d2 = np.diff([a_ceiling(x) for x in v], 2)
  assert np.max(np.abs(np.diff(d2))) < 1e-6                     # smooth (no kink where the cap takes over)


def test_target_gate_hysteresis():
  f = opened(v=15.0, v_t=25.0)
  f.update(sm_for(15.0), True, True, 0.0, 0.0, 15.5, True)      # 0.5 m/s above: stays open (closes at 0.3)
  assert not f.closed & G_TARGET
  f.update(sm_for(15.0), True, True, 0.0, 0.0, 15.25, True)
  assert f.closed & G_TARGET
  f.update(sm_for(15.0), True, True, 0.0, 0.0, 15.8, True)      # reopens only 1.0 m/s above
  assert f.closed & G_TARGET
  f.update(sm_for(15.0), True, True, 0.0, 0.0, 16.05, True)
  assert not f.closed & G_TARGET


def test_dwell_against_flicker():
  """a gate that opens for single frames never starts the ramp; one that holds 1 s does"""
  f = FreeRoadPickup()
  f.clear_t = 5.0
  for k in range(400):
    f.update(sm_for(15.0, bp=0.02 if k % 10 else 0.2), True, True, 0.0, 0.0, 25.0, True)   # closed one frame in ten (0.5 s)
    assert f.w == 0.0 and not f.open
  for _ in range(int(1.0 / DT_MDL) + 1):
    f.update(sm_for(15.0), True, True, 0.0, 0.0, 25.0, True)
  assert f.open


def test_known_distance_target_closes():
  f = opened()
  for _ in range(int((T_OFF + 0.6) / DT_MDL)):
    f.update(sm_for(15.0), True, True, 0.0, 0.0, 25.0, True, True)
    assert f.closed & G_KNOWN
  assert f.w == 0.0


def test_setting_off_is_today_bit_identical():
  f = FreeRoadPickup()
  rng = np.random.default_rng(1)
  for _ in range(2000):
    a = float(rng.normal(0.0, 0.5))
    assert f.update(sm_for(15.0), False, True, a, a, 30.0, True) == a
    assert f.w == 0.0 and f.extra == 0.0 and f.closed & G_OFF


def test_not_engaged_resets():
  f = opened()
  assert f.update(sm_for(15.0), True, False, 0.0, 0.1, 25.0, True) == 0.1
  assert f.w == 0.0 and f.phase == 0.0 and f.clear_t == 0.0


def test_lift_on_free_road_and_ramp_time():
  f = FreeRoadPickup()
  ws = []
  for _ in range(int(12.0 / DT_MDL)):
    out = f.update(sm_for(15.0), True, True, 0.0, 0.0, 25.0, True)
    ws.append(f.w)
  ws = np.array(ws)
  t_first = np.argmax(ws > 0.0) * DT_MDL
  t_full = np.argmax(ws >= 1.0) * DT_MDL
  assert 5.9 <= t_first <= 6.2                                 # lead-free time first, then the 1 s dwell
  assert T_ON <= t_full - t_first <= T_ON + 0.5
  assert out == pytest.approx(1.2, abs=0.02)                    # a_max at 54 km/h with the target 10 m/s away


@pytest.mark.parametrize("kw, bit", [
  (dict(radar_lead=True), G_LEAD), (dict(lead_prob=0.6), G_LEAD), (dict(bp=0.1), G_BRAKE), (dict(plan_dv=-1.5), G_PLAN),
  (dict(wz=0.05), G_CURVE), (dict(gas=True), G_GAS), (dict(stop=True), G_STOP),
])
def test_each_gate_releases(kw, bit):
  f = opened()
  for _ in range(int((T_OFF + 0.6) / DT_MDL)):
    f.update(sm_for(15.0, **kw), True, True, 0.0, 0.0, 25.0, True)
    assert f.closed & bit
  assert f.w == 0.0 and f.extra == 0.0


@pytest.mark.parametrize("args, bit", [
  (dict(a_model=-0.35), G_REQUEST), (dict(map_clear=False), G_MAP), (dict(v=0.4), G_SPEED), (dict(v_t=15.2), G_TARGET),
  (dict(enabled=False), G_OFF),
])
def test_each_gate_releases_args(args, bit):
  f = opened()
  a = dict(v=15.0, v_t=25.0, a_model=0.0, map_clear=True, enabled=True)
  a.update(args)
  for _ in range(int((T_OFF + 0.6) / DT_MDL)):
    f.update(sm_for(a['v']), a['enabled'], True, a['a_model'], a['a_model'], a['v_t'], a['map_clear'])
    assert f.closed & bit
  assert f.w == 0.0


def test_speed_band_hysteresis_and_slowest_speed():
  f = FreeRoadPickup()
  f.update(sm_for(0.9), True, True, 0.0, 0.0, 10.0, True)
  assert f.closed & G_SPEED
  f.update(sm_for(1.0), True, True, 0.0, 0.0, 10.0, True)
  assert not f.closed & G_SPEED
  f.update(sm_for(0.6), True, True, 0.0, 0.0, 10.0, True)
  assert not f.closed & G_SPEED                                 # stays open down to 0.5 m/s
  f.update(sm_for(0.45), True, True, 0.0, 0.0, 10.0, True)
  assert f.closed & G_SPEED


def test_no_jerk_step_when_gates_flip():
  """w is C1 in time also at reversals: its second difference per frame stays at the phase-velocity limit's size"""
  f = FreeRoadPickup()
  rng = np.random.default_rng(7)
  ws = []
  bp = 0.02
  for k in range(int(120.0 / DT_MDL)):
    if k > 120 and rng.random() < 0.03:
      bp = 0.15 if bp < 0.1 else 0.02
    f.update(sm_for(15.0, bp=bp), True, True, 0.0, 0.0, 25.0, True)
    ws.append(f.w)
  ws = np.array(ws)
  d2 = np.abs(np.diff(ws, 2))
  # bound: smootherstep'' <= 5.78, phase velocity <= 1/T_OFF, phase acceleration <= 1/(T_OFF^2 * P_ACC_S)
  bound = (5.78 / T_OFF ** 2 + 1.875 / (T_OFF ** 2 * frp_mod.P_ACC_S)) * DT_MDL ** 2 * 1.05
  assert d2.max() <= bound
  assert d2.max() < 0.01                                        # at a 1.2 m/s^2 lift: < 0.24 m/s^3 change of jerk per frame


def test_finish_without_overshoot_from_rolling():
  """toy loop: the car does what the model term asks; model request 0; from the slowest rolling speed to 50 km/h"""
  f = FreeRoadPickup()
  f.clear_t = 5.0
  v, v_t = 1.0, 50.0 * CV.KPH_TO_MS
  vs, accs = [], []
  for _ in range(int(60.0 / DT_MDL)):
    a = f.update(sm_for(v), True, True, 0.0, 0.0, v_t, True)
    assert a <= a_ceiling(v) + 0.01                         # softplus / softmin: within 0.01 of the ceiling
    v += a * DT_MDL
    vs.append(v)
    accs.append(a)
  assert max(vs) <= v_t
  assert vs[-1] >= v_t - 0.6
  assert max(accs[:int(4.0 / DT_MDL)]) <= 0.45                  # gentle at rolling speed (0.4 + the profile's slow rise)


def braking_run(f, ramp=1.5, low=-1.5, stop_at=None, n=60):
  """the model starts braking at 0.25 s: request (= its term) falls at `ramp` m/s^3 to `low`; -> outputs, lifts, unlimited lifts"""
  outs, lifts, raws = [], [], []
  for k in range(n):
    t = k * DT_MDL
    a = max(low, -ramp * max(t - 0.25, 0.0))
    stop = stop_at is not None and t >= stop_at
    outs.append(f.update(sm_for(15.0, stop=stop), True, True, a, a, 25.0, True))
    lifts.append(f.extra)
    raws.append(f.raw)
  return np.array(outs), np.array(lifts), np.array(raws)


def unlimited(monkeypatch):
  monkeypatch.setattr(frp_mod, 'R_DROP', 1e9)
  monkeypatch.setattr(frp_mod, 'S_DROP', 1e12)


def test_lift_removal_has_no_jerk_step(monkeypatch):
  """the jerk fix (owner 22 Dec 2026): the model drops its request 1.5 m/s^2 within 1 s; the lift is removed at most R_DROP faster
  than the model's own term falls (no jerk spike), with the removal rate changing at up to S_DROP, and it is gone within ~0.6 s"""
  out, lift, raw = braking_run(opened())
  j = np.diff(out) / DT_MDL
  assert np.max(-j) <= 1.5 + frp_mod.R_DROP + 1e-6              # model's own rate + 2.5 m/s^3
  assert np.max(np.abs(np.diff(j))) <= 1.5 + frp_mod.S_DROP * DT_MDL + 0.05   # the model's own jerk step + one S_DROP frame
  assert np.all(lift >= raw - 1e-12)                            # never removed faster than without the limit
  assert np.all(np.diff(lift)[lift[1:] > raw[1:]] <= 1e-12)     # never rises while it limits
  i0 = np.argmax(raw < 1e-9)                                    # consent gone (request -0.5)
  i1 = np.argmax(lift < 1e-9)
  assert 0.15 <= (i1 - i0) * DT_MDL <= 0.6                      # the lift's extra time (-> extra speed: RESULT)
  assert out[-1] == pytest.approx(-1.5)                         # then the model's term alone
  unlimited(monkeypatch)
  out_u, lift_u, _ = braking_run(opened())
  assert np.max(-np.diff(out_u) / DT_MDL) > 8.0                 # without the limit: the jerk spike of push 8 (RESULT warning 5)
  assert np.trapezoid(lift - lift_u) * DT_MDL < 0.3             # extra speed from the slower removal < 0.3 m/s (~1 km/h)


def test_should_stop_fades_the_lift():
  out, lift, _ = braking_run(opened(), ramp=0.0, low=0.0, stop_at=0.25)
  j = np.diff(out) / DT_MDL
  assert np.max(-j) <= frp_mod.R_DROP + 1e-6 and np.max(np.abs(np.diff(j))) <= frp_mod.S_DROP * DT_MDL * 1.5 + 1e-6
  assert lift[int(0.25 / DT_MDL)] > 1.0 and lift[int(1.0 / DT_MDL)] == 0.0


def test_lift_gives_way_when_the_model_rises(monkeypatch):
  """the model's own term rising fast (up to the profile): the lift shrinks with it at once, the output is the unlimited one"""
  def run():
    f = opened()
    outs = []
    for k in range(40):
      a = min(1.5, 6.0 * max(k * DT_MDL - 0.25, 0.0))
      outs.append(f.update(sm_for(15.0), True, True, a, a, 25.0, True))
    return np.array(outs)
  lim = run()
  unlimited(monkeypatch)
  assert np.array_equal(lim, run())


def test_removal_with_the_model_term_rising_while_its_request_falls(monkeypatch):
  """on the car the model term (a_e2e, after Acceleration Boost) and the request (a_model, consent) differ: the request falls to -0.8
  while the term rises 0 -> 0.8. The rise allowance must not keep the output up: it never rises while the limit acts, the lift is
  never below the unlimited one, and it is gone within 0.6 s"""
  f = opened()
  outs, lifts, raws = [], [], []
  for k in range(40):
    t = k * DT_MDL
    a_model = max(-0.8, -1.6 * max(t - 0.25, 0.0))
    a_e2e = min(0.8, 1.6 * max(t - 0.25, 0.0))
    outs.append(f.update(sm_for(15.0), True, True, a_model, a_e2e, 25.0, True))
    lifts.append(f.extra)
    raws.append(f.raw)
  outs, lifts, raws = np.array(outs), np.array(lifts), np.array(raws)
  limiting = lifts[1:] > raws[1:] + 1e-12
  assert limiting.any()
  assert np.all(np.diff(outs)[limiting] <= 1e-12)
  assert np.all(lifts >= raws - 1e-12)
  i0 = np.argmax(raws < 1e-9)
  i1 = np.argmax(lifts < 1e-9)
  assert 0 < i1 and (i1 - i0) * DT_MDL <= 0.6


def test_removal_limit_is_transparent_without_cuts(monkeypatch):
  """gates flipping and a gently varying request (no fast consent cut): bit-identical to the unlimited lift"""
  def run():
    f = FreeRoadPickup()
    rng = np.random.default_rng(3)
    bp, outs = 0.02, []
    for k in range(int(120.0 / DT_MDL)):
      if k > 120 and rng.random() < 0.03:
        bp = 0.15 if bp < 0.1 else 0.02
      a = 0.2 * np.sin(k * DT_MDL * 0.7)
      outs.append(f.update(sm_for(15.0, bp=bp), True, True, a, a, 25.0, True))
    return np.array(outs)
  lim = run()
  unlimited(monkeypatch)
  assert np.array_equal(lim, run())


def test_removal_limit_random_requests():
  """random requests incl. hard cuts and shouldStop: finite, the lift >= 0 and >= the unlimited lift, never rising while it limits,
  the output's fall beyond the model's own fall <= R_DROP"""
  f = opened()
  rng = np.random.default_rng(11)
  a, prev_out, prev_a = 0.0, None, None
  for k in range(4000):
    if rng.random() < 0.05:
      a = float(rng.uniform(-2.0, 1.0))
    stop = rng.random() < 0.01
    out = f.update(sm_for(15.0, stop=stop), True, True, a, a, 25.0, True)
    assert np.isfinite(out) and f.extra >= f.raw - 1e-12 and f.extra >= 0.0
    if prev_out is not None:
      assert (out - prev_out) - min(a - prev_a, 0.0) >= -frp_mod.R_DROP * DT_MDL - 1e-9
    prev_out, prev_a = out, a


class FakeRb:
  def __init__(self, hit=False, loaded=True):
    self.hit, self.loaded = hit, loaded
    self.calls = []

  def candidates(self, lat, lon, brg, lat_tol, head_tol):
    self.calls.append(brg)
    return [(1.0, 0.0, 0, 300.0, 0)] if self.hit else []


class FakeExits:
  def __init__(self, d=-1.0, ok=True):
    self.d, self.ok = d, ok

  def ahead(self, lat, lon, brg):
    return -1.0, self.d


GPS = SimpleNamespace(latitude=47.0, longitude=9.5, bearingDeg=90.0)


def test_map_gate():
  m = MapAhead()
  assert not m.clear                                            # nothing known before the first fix
  assert m.update(FakeRb(), FakeExits(), GPS, True, 20.0)
  assert not m.update(FakeRb(hit=True), FakeExits(), GPS, True, 20.0) and m.roundabout
  assert not m.update(FakeRb(), FakeExits(d=450.0), GPS, True, 20.0) and m.exit
  assert m.update(FakeRb(), FakeExits(), GPS, True, 20.0)
  for _ in range(int(9.9 / DT_MDL)):                            # 198 m without a fix: still known
    assert m.update(FakeRb(), FakeExits(), GPS, False, 20.0)
  for _ in range(5):
    m.update(FakeRb(), FakeExits(), GPS, False, 20.0)
  assert not m.known and not m.clear                            # > 200 m without a fix: closed
  assert not MapAhead().update(FakeRb(loaded=False), FakeExits(), GPS, True, 20.0)
  assert not MapAhead().update(FakeRb(), FakeExits(ok=False), GPS, True, 20.0)
  rb = FakeRb()
  MapAhead().update(rb, FakeExits(), GPS, True, 2.0)
  assert rb.calls == [None]                                     # below 3 m/s any direction counts


def test_planner_glue_setting_and_logging():
  from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP
  params = Params()
  params.put_bool("FreeRoadPickup", False)
  CP = structs.CarParams(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.5)
  p = LongitudinalPlannerSP(CP, structs.CarParamsSP(), None)
  assert p.motorway_exits.ok                                    # the exit list of the tree loads
  sm = sm_for(15.0)
  sm['selfdriveState'] = SimpleNamespace(enabled=True)
  sm[p.gps_service] = SimpleNamespace(latitude=0.0, longitude=0.0, bearingDeg=0.0, verticalAccuracy=1.0, hasFix=False)
  for _ in range(400):
    assert p.update_free_road_pickup(sm, 0.0, 0.05, 25.0) == 0.05
  assert p.frp.closed & G_OFF and p.frp.closed & G_MAP         # off; and no list / position: the map gate is closed too
