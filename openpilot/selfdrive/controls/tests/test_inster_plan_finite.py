"""Finite plan and fault containment in plannerd / radard (task -1295-, safety review L2 / L3, C2 option C; inster-dev
results/2026-12-23_plan_finite_guards). Needs the compiled long MPC (PC-build tree). Offline only; not validated on the car.

- injection per add-on call site (an exception, or a non-finite result, in one cycle): the process goes on, the plan is finite in
  every cycle, the add-on is off for the rest of the drive (never called again), its name is in longitudinalPlanSP.addOnsOff and the
  visual alert insterAddOnFault is raised;
- non-finite stock terms (lead / MPC, driving model, set speed) and outputs: left out / replaced, the plan stays finite, the planner
  recovers;
- comma's "NaN recovery" maneuver: finite every step, the same stop as base;
- a fuzz over set speed, lead and model inputs with NaN / inf;
- car-message path: every message built with cereal, serialised and decoded (as SubMaster gives them)."""
import math
import random

import numpy as np
import pytest

from openpilot.cereal import log, custom, messaging
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
import openpilot.selfdrive.controls.lib.longitudinal_planner as lp_mod
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState

NAN, INF = math.nan, math.inf
EV_FAULT = custom.OnroadEventSP.EventName.insterAddOnFault
EV_BLIND = custom.OnroadEventSP.EventName.insterPlanBlind


class FakeSM(dict):
  def __init__(self, **kw):
    super().__init__(**kw)
    self.updated = {k: True for k in kw}
    self.recv_frame = {k: 1 for k in kw}
    self.logMonoTime = {k: 1_000_000_000 for k in kw}
    self.valid = {k: True for k in kw}

  def all_checks(self, service_list=None):
    return True


class FakePM:
  def __init__(self):
    self.sent = {}

  def send(self, name, msg):
    self.sent[name] = msg


def make_planner():
  from opendbc.car.honda.values import CAR
  from opendbc.car.honda.interface import CarInterface
  CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)   # as comma's maneuver plant (openpilot longitudinal)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, CAR.HONDA_CIVIC)
  return LongitudinalPlanner(CP, CP_SP, init_v=15.0)


def make_sm(v_ego=15.0, a_ego=0.0, v_cruise_kph=72.0, d_lead=40.0, v_lead=12.0, a_lead=0.0, lead=True, a_model=0.3,
            radar_off=(), via_bytes=False):
  radar = messaging.new_message('radarState')
  ld = log.RadarState.LeadData.new_message()
  ld.dRel, ld.yRel, ld.vRel, ld.vLead, ld.vLeadK, ld.aLeadK = d_lead, 0.0, v_lead - v_ego, v_lead, v_lead, a_lead
  ld.aLeadTau, ld.present, ld.modelProb, ld.radar = 0.3, lead, 1.0 if lead else 0.0, True
  radar.radarState.leadOne = ld
  radar.radarState.leadTwo = ld
  if radar_off:
    radar.radarState.insterAddOnsOff = list(radar_off)
  model = messaging.new_message('modelV2')
  t = np.array(ModelConstants.T_IDXS)
  model.modelV2.position.x = [float(x) for x in (v_ego + 0.5) * t]
  model.modelV2.velocity.x = [float(v_ego)] + [float(v_ego + 0.5)] * (len(t) - 1)
  model.modelV2.acceleration.x = [0.0] * len(t)
  for f in (model.modelV2.position, model.modelV2.velocity, model.modelV2.acceleration, model.modelV2.orientation,
            model.modelV2.orientationRate):
    f.y, f.z = [0.0] * len(t), [0.0] * len(t)
  model.modelV2.orientation.x = model.modelV2.orientationRate.x = [0.0] * len(t)
  model.modelV2.action.desiredAcceleration = a_model
  cs = messaging.new_message('carState')
  cs.carState.vEgo, cs.carState.aEgo, cs.carState.vCruise, cs.carState.vCruiseCluster = v_ego, a_ego, v_cruise_kph, v_cruise_kph
  cs.carState.standstill = v_ego < 0.01
  ctl = messaging.new_message('controlsState')
  ctl.controlsState.longControlState = LongCtrlState.pid
  ss = messaging.new_message('selfdriveState')
  ss.selfdriveState.enabled = True
  cc = messaging.new_message('carControl')
  cc.carControl.enabled = True
  msgs = {'radarState': radar, 'carState': cs, 'carControl': cc, 'controlsState': ctl, 'selfdriveState': ss, 'modelV2': model,
          'carStateSP': messaging.new_message('carStateSP'), 'liveMapDataSP': messaging.new_message('liveMapDataSP'),
          'selfdriveStateSP': messaging.new_message('selfdriveStateSP'), 'gpsLocation': messaging.new_message('gpsLocation'),
          'gpsLocationExternal': messaging.new_message('gpsLocationExternal')}
  if via_bytes:   # car-message path: serialised and decoded as SubMaster gives them
    return FakeSM(**{k: getattr(messaging.log_from_bytes(m.to_bytes()), k) for k, m in msgs.items()})
  return FakeSM(**{k: getattr(m, k) for k, m in msgs.items()})


def step(p, pm, **kw):
  sm = make_sm(**kw)
  p.update(sm)
  p.publish(sm, pm)
  a = float(p.output_a_target)
  sp = pm.sent['longitudinalPlanSP'].longitudinalPlanSP
  plan = pm.sent['longitudinalPlan'].longitudinalPlan
  assert math.isfinite(a) and ACCEL_MIN <= a <= ACCEL_MAX
  assert math.isfinite(plan.aTarget) and plan.aTarget == pytest.approx(a, abs=1e-6)
  return a, sp


def events(sp):
  return [e.name for e in sp.events]


# ---- injection per plannerd call site ----

def _site(p, name):
  """-> (object, attribute) of the function the guard calls for this add-on (patched in place)"""
  return {
    "accelBoost": (p, "accel_boost"),
    "freeRoadPickup": (p.frp, "update"),
    "knownDistance": (p.kd, "update"),
    "stopGap": (p.mpc.stop_gap[0], "update"),
    "smartCruiseControl": (p.scc, "update"),
    "speedLimitAssist": (p.sla, "update"),
    "e2eAlerts": (p.e2e_alerts_helper, "update"),
  }[name]


SITES = ["accelBoost", "freeRoadPickup", "knownDistance", "stopGap", "smartCruiseControl", "speedLimitAssist", "e2eAlerts"]


@pytest.mark.parametrize("fault", ["raise", "nan"])
@pytest.mark.parametrize("name", SITES)
def test_injection_per_site(name, fault):
  p, pm = make_planner(), FakePM()
  n_fault, calls = 60, []
  if name == "accelBoost":
    p.accel_boost_sp.update_params = lambda: False   # keeps the planner from swapping the boost object (params)
    orig = p.accel_boost

    class Boost:
      total_boost = 0.0

      def update(self, *a, **k):
        calls.append(1)
        if len(calls) == n_fault:
          if fault == "raise":
            raise RuntimeError("injected")
          return NAN
        return orig.update(*a, **k)
    p.accel_boost = Boost()
  else:
    obj, attr = _site(p, name)
    orig = getattr(obj, attr)

    def patched(*a, **k):
      calls.append(1)
      if len(calls) == n_fault:
        if fault == "raise":
          raise RuntimeError("injected")
        out = orig(*a, **k)
        if name == "smartCruiseControl":
          p.scc.vision.output_v_target = NAN
          return out
        if name == "speedLimitAssist":
          p.sla.output_v_target = NAN
          return out
        if name == "knownDistance":
          p.kd.a_out, p.kd.has_candidate = NAN, True
          return out
        if name == "e2eAlerts":
          raise FloatingPointError("injected (no numeric output: the NaN case is an exception here)")
        return NAN
      return orig(*a, **k)
    setattr(obj, attr, patched)

  for k in range(200):
    a, sp = step(p, pm, d_lead=60.0 - 0.1 * k, v_lead=13.0)
    if len(calls) < n_fault:
      assert list(sp.addOnsOff) == [] and EV_FAULT not in events(sp), k
    else:
      assert name in list(sp.addOnsOff) and EV_FAULT in events(sp), (k, list(sp.addOnsOff))
  assert len(calls) == n_fault                    # latched off: never called again after the fault
  assert not p.guards.ok(name)


def test_follow_band_site():
  # the following band is off on the car (FOLLOW_BAND = False); switched on here so its two guarded calls are exercised
  p, pm = make_planner(), FakePM()
  p.follow_band.on = True
  orig, calls = p.follow_band.blend, []

  def blend(*a):
    calls.append(1)
    if len(calls) == 30:
      raise RuntimeError("injected")
    return orig(*a)
  p.follow_band.blend = blend
  for k in range(100):
    a, sp = step(p, pm, d_lead=30.0, v_lead=14.0)
    if k >= 29:
      assert "followBand" in list(sp.addOnsOff)
    if k >= 30:
      assert p.mpc.band_lead is None   # the MPC follows the real lead again from the next cycle
  assert len(calls) == 30


def test_radard_faults_reach_the_plan_message_and_alert():
  p, pm = make_planner(), FakePM()
  for via_bytes in (False, True):
    sm = make_sm(radar_off=("leadSource",), via_bytes=via_bytes)
    p.update(sm)
    p.publish(sm, pm)
    sp = messaging.log_from_bytes(pm.sent['longitudinalPlanSP'].to_bytes()).longitudinalPlanSP
    assert list(sp.addOnsOff) == ["radard.leadSource"] and EV_FAULT in events(sp)


# ---- non-finite stock terms and the final check ----

def test_nan_mpc_term_is_left_out_and_counted(monkeypatch):
  p, pm = make_planner(), FakePM()
  orig, n = lp_mod.get_accel_from_plan, [0]

  def gafp(*a, **k):
    n[0] += 1
    return NAN if n[0] in (40, 41) else orig(*a, **k)
  monkeypatch.setattr(lp_mod, "get_accel_from_plan", gafp)
  seen = []
  for k in range(120):
    a_prev = p.a_sent
    a, sp = step(p, pm, d_lead=25.0, v_lead=12.0)
    if n[0] in (40, 41):
      assert a <= min(a_prev, 0.0) + 1e-12          # a left-out term never turns into a push (review R1, 1)
      assert EV_BLIND in events(sp) and EV_FAULT in events(sp)
      seen.append(k)
  assert sp.planFaults == 2 and list(sp.addOnsOff) == [] and len(seen) == 2


@pytest.mark.parametrize("which", ["mpc", "mpc+model"])
def test_dropped_braking_term_never_pushes(monkeypatch, which):
  # review R1 probes P2 / P4: braking behind a close lead, then the lead term (and the model term) non-finite
  p, pm = make_planner(), FakePM()
  for _ in range(60):
    a, _ = step(p, pm, v_ego=15.0, d_lead=18.0, v_lead=10.0, a_model=0.5)
  assert a < -0.5
  monkeypatch.setattr(lp_mod, "get_accel_from_plan", lambda *a, **k: NAN)
  for _ in range(40):
    a_prev = p.a_sent
    a, sp = step(p, pm, v_ego=15.0, d_lead=18.0, v_lead=10.0, a_model=NAN if which == "mpc+model" else 0.5)
    assert a <= min(a_prev, 0.0) + 1e-12 and EV_BLIND in events(sp)


def test_cap_is_lifted_as_a_ramp_after_the_fault():
  # review R2 probe P8: free road, the model term NaN for 20 cycles: held at no push, then back up at no more than
  # KD_FAULT_RELEASE_J (no step from 0 to +0.8 in the first healthy cycle, and no flicker on an alternating fault)
  p, pm = make_planner(), FakePM()
  for _ in range(80):
    a, _ = step(p, pm, d_lead=200.0, lead=False, a_model=0.8)
  assert a > 0.5
  rises = []
  for k in range(120):
    bad = 10 <= k < 30 or (60 <= k < 80 and k % 2 == 0)
    a_prev = p.a_sent
    a, _ = step(p, pm, d_lead=200.0, lead=False, a_model=NAN if bad else 0.8)
    if bad:
      assert a <= min(a_prev, 0.0) + 1e-12
    rises.append(a - a_prev)
  assert max(rises) <= lp_mod.KD_FAULT_RELEASE_J * DT_MDL + 1e-9
  assert a > 0.5   # recovered


def test_nan_lead_is_seen_and_held(monkeypatch):
  # review R1 probe P3: a NaN in the lead (the MPC's solver fails and resets: finite output, lead braking lost) is a fault
  p, pm = make_planner(), FakePM()
  for _ in range(60):
    step(p, pm, v_ego=15.0, d_lead=18.0, v_lead=10.0, a_model=0.5)
  a_prev = p.a_sent
  a, sp = step(p, pm, v_ego=15.0, d_lead=NAN, v_lead=10.0, a_model=0.5)
  assert a <= min(a_prev, 0.0) + 1e-12 and EV_BLIND in events(sp) and sp.planFaults >= 1


def test_known_distance_fault_while_braking_releases_as_a_ramp(monkeypatch):
  # review R1 probe P5: the rule braking at about -1.5, then it raises: the candidate is released at KD_FAULT_RELEASE_J, not stepped
  p, pm = make_planner(), FakePM()
  state = {"raise": False}

  def kd(self, sm, v_ego, a_prev, others_min):
    if state["raise"]:
      raise RuntimeError("injected")
    self.kd_output = -1.5
    return -1.5
  monkeypatch.setattr(lp_mod.LongitudinalPlannerSP, "update_known_distance", kd)
  for _ in range(40):
    a, _ = step(p, pm, d_lead=200.0, lead=False, a_model=0.3)
  assert a == pytest.approx(-1.5)
  state["raise"] = True
  out = []
  for _ in range(60):
    a_prev = p.a_sent
    a, sp = step(p, pm, d_lead=200.0, lead=False, a_model=0.3)
    assert a - a_prev <= lp_mod.KD_FAULT_RELEASE_J * DT_MDL + 1e-9   # no step up
    out.append((a, EV_BLIND in events(sp)))
  assert out[0][1] and out[-1][0] > 0.0 and not out[-1][1]          # prompt while releasing, then back on the other terms
  assert "knownDistance" in p.guards.names and p.kd_output is None and not p.model_curve_acting()


def test_all_terms_non_finite_gives_the_fault_value(monkeypatch):
  p, pm = make_planner(), FakePM()
  for _ in range(40):
    a_prev, _ = step(p, pm, d_lead=200.0, lead=False, a_model=-0.4)
  monkeypatch.setattr(lp_mod, "get_accel_from_plan", lambda *a, **k: NAN)
  a, sp = step(p, pm, v_cruise_kph=NAN, d_lead=200.0, lead=False, a_model=NAN)
  assert a == pytest.approx(min(a_prev, 0.0), abs=1e-9) and sp.planFaults >= 1
  assert EV_FAULT in events(sp)


def test_output_check_is_the_last_line(monkeypatch):
  # the final check is defence in depth: with the guards and the NaN-safe smooth minimum no path gives a non-finite output today.
  # Forced here (the smooth minimum itself made to return NaN once): the output is replaced by the lowest finite candidate, no
  # more than 0, the planner restarts and the alert shows; also a NaN known-distance candidate handed past its guard never wins
  p, pm = make_planner(), FakePM()
  for _ in range(20):
    step(p, pm, d_lead=200.0, lead=False, a_model=0.5)
  orig_smin, n = lp_mod.smin, [0]

  def smin(*a, **k):
    n[0] += 1
    return NAN if n[0] == 2 else orig_smin(*a, **k)   # the second call of the cycle: a_others
  monkeypatch.setattr(lp_mod, "smin", smin)
  a, sp = step(p, pm, d_lead=200.0, lead=False, a_model=0.5)
  assert sp.planFaults == 1 and EV_FAULT in events(sp) and a <= 0.0
  assert math.isfinite(p.v_desired_filter.x) and p.j_cruise == 0.0 and p.cruise_goal is None
  monkeypatch.setattr(lp_mod, "smin", orig_smin)
  orig_call = p.guards.call
  p.guards.call = lambda name, fb, fn, *a, **k: NAN if name == "knownDistance" else orig_call(name, fb, fn, *a, **k)
  for _ in range(5):
    a, sp = step(p, pm, d_lead=200.0, lead=False, a_model=0.5)


def test_nan_set_speed_restarts_the_cruise_term_and_recovers():
  ref, pm_r = make_planner(), FakePM()
  p, pm = make_planner(), FakePM()
  out, out_ref = [], []
  for k in range(400):
    vc = NAN if 20 <= k < 40 else 90.0
    a, sp = step(p, pm, v_cruise_kph=vc, d_lead=200.0, lead=False, a_model=0.8)
    out.append(a)
    out_ref.append(step(ref, pm_r, v_cruise_kph=90.0, d_lead=200.0, lead=False, a_model=0.8)[0])
    assert math.isfinite(p.a_cruise) and math.isfinite(p.j_cruise)
  assert sp.planFaults >= 20
  assert abs(out[-1] - out_ref[-1]) < 1e-3       # back on the healthy plan


# ---- fuzz ----

@pytest.mark.parametrize("seed", range(4))
def test_fuzz_nan_inf_inputs(seed):
  rnd = random.Random(1295 + seed)
  p, pm = make_planner(), FakePM()
  bad = (NAN, INF, -INF)
  for k in range(600):
    kw = dict(v_ego=12.0 + 3.0 * math.sin(0.01 * k), v_cruise_kph=80.0, d_lead=30.0 + 10.0 * math.sin(0.02 * k), v_lead=12.0,
              a_lead=0.0, a_model=0.2 * math.sin(0.05 * k), a_ego=0.0)
    keys = []
    if 100 <= k < 500 and rnd.random() < 0.15:
      keys = rnd.sample(["v_cruise_kph", "d_lead", "v_lead", "a_lead", "a_model", "a_ego"], rnd.randint(1, 3))
      for key in keys:
        kw[key] = rnd.choice(bad)
    a_prev = p.a_sent
    a, _ = step(p, pm, **kw)   # finite, within limits, every cycle (asserted in step)
    # an infinite set speed is no dropped term: +inf is clipped to V_CRUISE_MAX by the stock planner, -inf makes the cruise term
    # brake toward its floor (C2, finite; as in the base); only a NaN set speed restarts the term
    if set(k2 for k2 in keys if not (k2 == "v_cruise_kph" and not math.isnan(kw[k2]))) - {"a_ego"}:
      assert a <= min(a_prev, 0.0) + 1e-12, (k, keys)   # a cycle with a bad term never pushes more than before (R1, 11)
  assert p.guards.names == []   # a stock NaN is never blamed on an add-on (it is skipped in that cycle, not switched off)


# ---- comma's NaN-recovery maneuver ----

def test_comma_nan_recovery_maneuver_finite_and_same_stop():
  from openpilot.selfdrive.test.longitudinal_maneuvers.test_longitudinal import create_maneuvers
  m = [x for x in create_maneuvers({"force_decel": False}) if x.title == "NaN recovery"][0]
  valid, logs = m.evaluate()
  acc, v, d_rel = logs[:, 5], logs[:, 3], logs[:, 6]
  assert valid and np.all(np.isfinite(acc)) and np.all(np.isfinite(v)) and np.all(np.isfinite(d_rel))
  assert v[-1] < 0.1 and abs(d_rel[-1] - 3.27) < 0.3, (v[-1], d_rel[-1])   # base (push 17, no C2): stopped 3.27 m behind
