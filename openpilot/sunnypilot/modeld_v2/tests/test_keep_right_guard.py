"""
Fault containment of Keep Right in modeld (keep_right_guard.py, inster-dev task controller-tuning 2026-12-23-04; hazard LAT-6, scenario
S-FAULT-4): healthy frames bit for bit as before, an injected exception / NaN in every Keep Right call site keeps modeld's frame alive,
the correction glides out without a step, then the stock path (Blendful Off) exactly; the log field and the car message.
get_action_from_model is the real method (modeld.py imported with tinygrad stubbed, as test_plan_correction.py).
Offline only; not validated on the car.
"""
import math

import numpy as np
import pytest

from openpilot.cereal import custom, log, messaging
from openpilot.sunnypilot.modeld_v2 import blendful_right as br
from openpilot.sunnypilot.modeld_v2 import keep_right_guard as krg
from openpilot.sunnypilot.modeld_v2.blendful import Blendful
from openpilot.sunnypilot.modeld_v2.blendful_right import MODE_RIGHT, BlendfulCorrection, fill_log
from openpilot.sunnypilot.modeld_v2.keep_right_guard import G_KEEP_RIGHT, G_KEEP_RIGHT_LOG, KeepRightGuard
from openpilot.sunnypilot.modeld_v2.tests.test_blendful_right import LAT_T, RightInputs, Scene
from openpilot.sunnypilot.modeld_v2.tests.test_plan_correction import fake_state, load_modeld

V = 15.0
N = 240  # frames (12 s)
SNAP_MAX = 0.5  # m/s^3 per frame: change of lateral jerk between frames at the fault (a dropped correction of 1e-3 1/m would be ~4.5)


def scene(i):
  # a lane the car sits left of (Keep Right pulls right), a gentle bend in the middle, the driver's hand for a while
  return Scene(v=V, center=0.4, width=3.4, edges=True, k=(1 / 300 if 80 <= i < 160 else 0.0))


class Car:
  """modeld's Keep Right part of one frame: the old code (plain call) or the guarded one, with an optional injected fault"""
  def __init__(self, guarded=True, fault=None, at=100, state=None):
    self.m = load_modeld()
    self.state = state or fake_state()
    self.blendful = Blendful()
    self.ctl = BlendfulCorrection(reference=self.blendful)
    self.guard = KeepRightGuard() if guarded else None
    self.prev = log.ModelDataV2.Action()
    self.fault, self.at, self.i = fault, at, 0

  def correction(self, mo):
    def f(kappa_m):
      if self.fault == 'raise' and self.i >= self.at:
        raise RuntimeError("injected fault in Keep Right")
      k0 = self.ctl.update(mo, V, True, kappa_m, LAT_T, MODE_RIGHT, RightInputs(lat_active=True, driver_torque=0.0))
      if self.fault == 'nan_k0' and self.i == self.at:
        k0 = math.nan
      gain = math.nan if (self.fault == 'nan_gain' and self.i == self.at) else self.ctl.gain
      return k0, gain
    return f

  def stock(self, mo):
    return lambda: self.m.ModelState.get_action_from_model(self.state, mo, self.prev, LAT_T, 0.3, V,
                                                           lambda c: self.blendful.update(mo, V, True, c, enabled=False))

  def step(self, mo):
    if self.guard is None:
      act = self.m.ModelState.get_action_from_model(self.state, mo, self.prev, LAT_T, 0.3, V, correction=self.correction(mo))
    elif not self.guard.ok:
      act = self.guard.release_action(_Bound(self.m, self.state), mo, self.prev, LAT_T, 0.3, V, self.stock(mo))
    else:
      act = self.guard.action(_Bound(self.m, self.state), mo, self.prev, LAT_T, 0.3, V, self.correction(mo), self.stock(mo))
    self.prev = act
    self.i += 1
    return act


class _Bound:
  """the `model` object modeld passes: get_action_from_model bound to the fake state"""
  def __init__(self, m, state):
    self.m, self.state = m, state

  def get_action_from_model(self, *a, **k):
    return self.m.ModelState.get_action_from_model(self.state, *a, **k)


def run(car, n=N, mutate=None):
  out = []
  for i in range(n):
    mo = scene(i).model_output()
    if mutate is not None:
      mutate(i, mo)
    act = car.step(mo)
    out.append((act.desiredCurvature, act.desiredAcceleration, mo['plan'][0].copy()))
  return out


def test_healthy_is_bit_identical_to_the_plain_call():
  old, new = run(Car(guarded=False)), run(Car(guarded=True))
  for (c0, a0, p0), (c1, a1, p1) in zip(old, new, strict=True):
    assert c0 == c1 and a0 == a1
    assert np.array_equal(p0, p1)  # the published plan too
  assert any(abs(c) > 0 for c, _, _ in old)


@pytest.mark.parametrize('fault', ['raise', 'nan_k0', 'nan_gain'])
def test_fault_contained_released_without_a_step_then_stock(fault):
  at = 100
  car = Car(fault=fault, at=at)
  out = run(car)
  assert not car.guard.ok and car.guard.guards.names == [G_KEEP_RIGHT]
  curv = np.array([c for c, _, _ in out])
  assert np.all(np.isfinite(curv)) and all(np.all(np.isfinite(p)) for _, _, p in out)
  # the delivered correction (desired curvature minus the stock path's) glides out: no step in its value, lateral jerk at most Keep
  # Right's own release limit (2 m/s^3), the change of lateral jerk per frame small at the fault (no step in the curvature rate), then 0
  stock = np.array([c for c, _, _ in run(_StockOnly())])
  corr = curv - stock
  assert abs(corr[at - 1]) > 1e-5  # there was a correction to release
  jerk_lat = np.diff(corr) / krg.DT_FRAME * V ** 2  # m/s^3, per frame
  assert np.max(np.abs(jerk_lat[at - 1:])) <= krg.RELEASE_JERK * 1.05
  snap = np.abs(np.diff(jerk_lat))  # m/s^3 per frame
  assert np.max(snap[at - 2:at + 2]) <= SNAP_MAX, snap[at - 4:at + 4]
  assert car.guard.c == 0.0  # the glide has ended
  # after the glide: exactly the stock path (Blendful Off) of the same frames
  k_end = next(i for i in range(at, N) if corr[i] == 0.0)
  assert k_end < N - 20
  assert np.array_equal(curv[k_end:], stock[k_end:])
  print(fault, 'release frames', k_end - at, 'max |jerk| m/s^3', float(np.max(np.abs(jerk_lat[at - 1:]))),
        'max jerk change per frame at the fault', float(np.max(snap[at - 2:at + 2])), 'healthy', float(np.max(snap[:at - 2])))


class _StockOnly(Car):
  """the stock path every frame (Blendful Off) from the same state machine (prev action chain)"""
  def __init__(self):
    super().__init__(guarded=False)

  def step(self, mo):
    act = self.stock(mo)()
    self.prev = act
    self.i += 1
    return act


def test_model_nan_during_the_glide_does_not_drop_it():
  """review R1 S1: a non-finite model frame during the release glide: that frame is the stock path on the model's own plan, the glide
  goes on afterwards (no drop of the rest of the correction in one frame)"""
  car = Car(fault='raise', at=100)
  run(car, n=103)
  c_before = car.guard.c
  assert c_before != 0.0

  def nan_plan(i, mo):
    if i == 0:
      mo['plan'][0, :, :] = np.nan
  out = run(car, n=2, mutate=nan_plan)
  assert not np.isfinite(out[0][0])  # the model's own NaN (controlsd's zeroing handles it, as today)
  assert car.guard.c != 0.0 and abs(car.guard.c) < abs(c_before)  # still gliding
  assert np.isfinite(out[1][0])


def test_plan_shift_raising_goes_to_stock_at_once(monkeypatch):
  m = load_modeld()
  car = Car()
  out = run(car, n=50)
  calls = {'n': 0}
  orig = m.shift_plan

  def bad(*a, **k):
    calls['n'] += 1
    raise ValueError("injected fault in shift_plan")
  monkeypatch.setattr(m, 'shift_plan', bad)
  mo = scene(50).model_output()
  plan_raw = mo['plan'].copy()
  act = car.step(mo)
  assert math.isfinite(act.desiredCurvature)
  assert np.array_equal(mo['plan'], plan_raw)  # the published plan is the model's own
  assert not car.guard.ok and car.guard.c == 0.0  # the release could not shift the plan: stock at once
  monkeypatch.setattr(m, 'shift_plan', orig)
  assert len(out) == 50 and calls['n'] >= 1


def test_nonfinite_model_curvature_is_not_blamed_on_keep_right():
  car = Car()
  run(car, n=40)

  def nan_plan(i, mo):
    if i == 0:
      mo['plan'][0, :, :] = np.nan
  out = run(car, n=3, mutate=nan_plan)
  assert car.guard.ok and car.guard.guards.names == []
  assert len(out) == 3


def test_log_fields_fault_keeps_keep_right_on():
  g = KeepRightGuard()
  msg = messaging.new_message('blendfulInster')

  def bad(*_a):
    raise KeyError("injected fault in fill_log")
  g.fill_log(bad, msg.blendfulInster)
  assert g.ok and g.guards.names == [G_KEEP_RIGHT_LOG]
  called = []
  g.fill_log(lambda *a: called.append(a), msg.blendfulInster)
  assert called == []  # off for the drive


def test_log_fields_unchanged_when_healthy():
  ctl = BlendfulCorrection()
  ctl.update(Scene(v=V).model_output(), V, True, 0.0, LAT_T, MODE_RIGHT, RightInputs())
  a, b = messaging.new_message('blendfulInster'), messaging.new_message('blendfulInster')
  ms = ctl.update_ms
  fill_log(a.blendfulInster, ctl, MODE_RIGHT, V)
  ctl.update_ms = ms
  KeepRightGuard().fill_log(fill_log, b.blendfulInster, ctl, MODE_RIGHT, V)
  a.logMonoTime = b.logMonoTime = 0
  assert a.to_bytes() == b.to_bytes()


def test_car_message_round_trip_and_alert():
  """modelDataV2SP.insterAddOnsOff through bytes (the car's reader), and selfdrived's rule raises insterAddOnFault from it"""
  from openpilot.sunnypilot.selfdrive.selfdrived.events import lateral_addons_off
  car = Car(fault='raise', at=5)
  run(car, n=10)
  msg = messaging.new_message('modelDataV2SP')
  healthy = messaging.new_message('modelDataV2SP')
  if car.guard.guards.off:
    msg.modelDataV2SP.insterAddOnsOff = car.guard.guards.names
  back = messaging.log_from_bytes(msg.to_bytes())
  assert list(back.modelDataV2SP.insterAddOnsOff) == ['keepRight']
  assert list(messaging.log_from_bytes(healthy.to_bytes()).modelDataV2SP.insterAddOnsOff) == []
  cc = messaging.log_from_bytes(messaging.new_message('carControlSP').to_bytes())
  sm = {'modelDataV2SP': back.modelDataV2SP, 'carControlSP': cc.carControlSP}
  assert lateral_addons_off(sm) == ['modeld.keepRight']
  sm_ok = {'modelDataV2SP': messaging.log_from_bytes(healthy.to_bytes()).modelDataV2SP, 'carControlSP': cc.carControlSP}
  assert lateral_addons_off(sm_ok) == []
  from openpilot.sunnypilot.selfdrive.selfdrived.events import EVENTS_SP
  from openpilot.sunnypilot.selfdrive.selfdrived.events_base import ET
  alert = EVENTS_SP[custom.OnroadEventSP.EventName.insterAddOnFault][ET.PERMANENT]
  assert alert.audible_alert == 0  # AudibleAlert.none: visual only (owner 18 Dec 16:09)
