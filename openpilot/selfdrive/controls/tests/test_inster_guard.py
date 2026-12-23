"""Fault containment of the Inster add-ons and the long controller's finite guard (task -1295-, safety review L2 / L3; inster-dev
results/2026-12-23_plan_finite_guards). Solver-free: runs in the car-test environment. The planner-side tests that need the compiled
long MPC are in test_inster_plan_finite.py. Offline only; not validated on the car."""
import math

import numpy as np
import pytest

from opendbc.car.structs import car
from openpilot.common.pid import PIDController
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.inster_c2 import smin, K_SMIN
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState
from openpilot.sunnypilot.selfdrive.controls.lib.inster_guard import AddOnGuards, finite

NAN, INF = math.nan, math.inf


# ---- finite() and the guard ----

def test_finite():
  assert finite(None) and finite(True) and finite("x") and finite(0) and finite(-2.5) and finite(np.float32(1.0))
  assert not finite(NAN) and not finite(INF) and not finite(-INF) and not finite(np.float64("nan"))
  assert finite((1.0, None, [2.0, {"a": 3.0}])) and not finite((1.0, [2.0, {"a": NAN}]))
  assert finite(np.zeros(3)) and not finite(np.array([0.0, INF])) and finite(np.array([1, 2]))
  assert finite(object())   # other objects are not inspected


def test_guard_healthy_returns_the_same_object_and_stays_on():
  g = AddOnGuards("t")
  out = {"x": 1.0}
  for _ in range(3):
    assert g.call("a", "fallback", lambda: out) is out
  assert g.ok("a") and g.names == [] and not g.off


@pytest.mark.parametrize("fault", ["raise", "nan", "inf"])
def test_guard_fault_latches_off_with_the_stock_fallback(fault):
  g = AddOnGuards("t")
  calls = []

  def addon(x):
    calls.append(x)
    if len(calls) == 2:
      if fault == "raise":
        raise ZeroDivisionError("injected")
      return NAN if fault == "nan" else (1.0, INF)
    return x + 1.0

  assert g.call("a", -1.0, addon, 1.0) == 2.0
  assert g.call("a", -1.0, addon, 1.0) == -1.0      # the faulty cycle already gives the stock value
  assert g.call("a", lambda: 7.0, addon, 1.0) == 7.0  # callable fallback: computed
  assert len(calls) == 2                             # latched: never called again this drive
  assert not g.ok("a") and g.names == ["a"]
  assert ("non-finite" in g.off["a"]) == (fault != "raise")
  assert g.call("b", 0.0, lambda: 3.0) == 3.0 and g.ok("b")   # other add-ons unaffected


# ---- NaN-safe smooth minimum (C2 option C-A) ----

def test_smin_nan_safe():
  rng = np.random.default_rng(1295)
  for a, b in rng.uniform(-3, 2, (500, 2)):
    h = max(K_SMIN - abs(a - b), 0.0) / K_SMIN
    assert smin(a, b) == min(a, b) - h * h * h * K_SMIN / 6.0   # healthy: the formula, bit for bit
    for bad in (NAN, INF, -INF):
      assert smin(a, bad) == a and smin(bad, b) == b            # a non-finite term never wins
  for x, y in ((NAN, NAN), (INF, NAN), (-INF, INF)):
    assert smin(x, y) == 0.0 and smin(x, y, fallback=-0.4) == -0.4   # never NaN


# ---- the long controller's finite guard (L3) ----

def _cs(a_ego=0.0, v_ego=15.0):
  cs = car.CarState()
  cs.aEgo, cs.vEgo = a_ego, v_ego
  return cs


def _lc():
  CP = car.CarParams()
  CP.longitudinalTuning.kiBP = [0.0]
  CP.longitudinalTuning.kiV = [1.0]
  return LongControl(CP, type("CPSP", (), {"enableGasInterceptor": False})())


def test_pid_itself_latches_a_nan():
  # the mechanism the guard prevents (review L3): one NaN error is kept in the integrator, also with k_i = 0
  for ki in (1.0, 0.0):
    pid = PIDController(0.0, ki, rate=1 / DT_CTRL)
    pid.update(NAN)
    assert math.isnan(pid.i)
    assert math.isnan(pid.update(0.1, feedforward=0.1))


@pytest.mark.parametrize("bad", ["target_nan", "target_inf", "aego_nan", "vego_nan"])
def test_longcontrol_one_bad_cycle_does_not_latch(bad):
  lc, ref = _lc(), _lc()
  limits = (-3.5, 2.0)
  targets = [0.6 * math.sin(0.05 * k) for k in range(300)]
  out = []
  for k, at in enumerate(targets):
    a_ego, v_ego, a_t = 0.8 * at, 15.0, at
    if k == 150:
      a_t = {"target_nan": NAN, "target_inf": INF}.get(bad, a_t)
      a_ego = NAN if bad == "aego_nan" else a_ego
      v_ego = NAN if bad == "vego_nan" else v_ego
    y = lc.update(True, _cs(a_ego, v_ego), a_t, False, limits)
    out.append(y)
    assert math.isfinite(y) and math.isfinite(lc.pid.i), (k, y, lc.pid.i)
    assert lc.long_control_state == LongCtrlState.pid
    if k == 150:
      assert y == min(out[149], 0.0)          # this cycle: no more than the last output and no push
      ref.reset()                              # the reference restarts here, as the guard does
    elif k > 150:
      assert y == ref.update(True, _cs(0.8 * at, 15.0), at, False, limits)   # then the healthy controller, bit for bit
    else:
      assert y == ref.update(True, _cs(a_ego, v_ego), a_t, False, limits)


def test_scc12_carries_the_target_after_a_nan_cycle():
  # controlsd -> card -> the Hyundai car controller's SCC12 (the review's trace, step 4): with one NaN aTarget the frames keep
  # following the plan afterwards instead of holding 0 m/s^2 with cruise shown active until the driver disengages
  from opendbc.car import gen_empty_fingerprint, structs
  from opendbc.car.hyundai.interface import CarInterface
  from opendbc.car.hyundai.values import CAR
  fp = gen_empty_fingerprint()
  CP = CarInterface.get_params(CAR.HYUNDAI_INSTER, fp, [], True, False, False)
  CP_SP = CarInterface.get_params_sp(CP, CAR.HYUNDAI_INSTER, fp, [], True, False, False)
  CI = CarInterface(CP, CP_SP)
  lc = LongControl(CP, CP_SP)
  sent, now = [], 0
  for k in range(400):
    a_t = NAN if k == 100 else -1.0
    accel = float(lc.update(True, _cs(-1.0, 15.0), a_t, False, (-3.5, 2.0)))
    if not math.isfinite(accel):   # controlsd's last rule (controlsd.py: actuators not finite -> 0.0)
      accel = 0.0
    CI.update([])
    CC = structs.CarControl()
    CC.enabled = CC.longActive = True
    CC.actuators.accel = accel
    CC.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    _, can = CI.apply(CC.as_reader(), structs.CarControlSP(), now)
    now += int(DT_CTRL * 1e9)
    for addr, dat, _bus in can:
      if addr == 0x421:   # SCC12: aReqValue as the panda decodes it (0.01 m/s^2)
        d = bytes(dat)
        sent.append((k, (((d[5] << 3) | (d[4] >> 5)) - 1023) / 100.0))
  late = [v for k, v in sent if k > 200]
  assert late and all(abs(v + 1.0) < 0.02 for v in late), late[:5]
