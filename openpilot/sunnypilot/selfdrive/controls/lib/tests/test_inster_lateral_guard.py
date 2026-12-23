"""
Fault containment of the Inster steering controller in controlsd (inster_lateral_guard.py, inster-dev task controller-tuning 2026-12-23-04;
hazard LAT-6, scenario S-FAULT-4): healthy steps bit for bit the plain call, an injected exception / NaN at every call site (update,
reset) keeps controlsd's step alive, from that step the command is exactly that of a stock v0 controller (Inster switches off) started
at the fault; a fault of that fallback gives torque 0; a non-finite stock input is not blamed; the log field and the car message.
Offline only; not validated on the car.
"""
import math

import pytest

from opendbc.car.hyundai.values import CAR as HYUNDAI
from openpilot.cereal import custom, log, messaging
from openpilot.common.realtime import DT_CTRL
from openpilot.sunnypilot.selfdrive.controls.lib.inster_lateral_guard import G_CRAWL, G_LATERAL, InsterLateralGuard, inster_controller, \
  stock_inputs
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import LatControlTorque as LatControlTorqueV0
from openpilot.sunnypilot.selfdrive.controls.lib.tests.test_inster_lateral import _make_v0, INSTER_KEYS, MPC_KEY, MPC_RAMP_KEY
from opendbc.car.structs import car

N = 900
AT = 400


def car_config():
  return _make_v0(HYUNDAI.HYUNDAI_INSTER, on=INSTER_KEYS + (MPC_KEY,), ctrl=1, defaults=(MPC_RAMP_KEY,))


def inputs(k, VM, nan_curvature=False, nan_roll=False):
  t = k * DT_CTRL
  CS = car.CarState.new_message()
  CS.vEgo = 12.0 + 4.0 * math.sin(0.2 * t)
  dc = 0.01 * math.sin(0.7 * t)
  CS.steeringAngleDeg = math.degrees(VM.get_steer_from_curvature(-dc * 0.95, CS.vEgo, 0.0))
  CS.steeringRateDeg = 2.0
  CS.steeringTorque = 30.0 * math.sin(0.3 * t)
  CS.steeringPressed = False
  lp = log.VehicleParameters.new_message()
  if nan_roll:
    lp.roll = math.nan
  active = not (600 <= k < 650)
  if nan_curvature:
    dc = math.nan
  return (active, CS, VM, lp, False, dc, None, False, 0.2), None


def drive(lac, VM, guard=None, fault=None, at=AT, n=N, stock_fault=None, nan_input_at=None, nan_roll_at=None):
  """every step's (torque, angle) through the guard (or the plain call); fault: 'raise' / 'nan' in the Inster controller from step `at`,
  'reset' a raise in its reset; stock_fault: the same in the fallback"""
  if fault in ('raise', 'nan'):
    orig = lac.update

    def bad(*a, k=[0]):
      k[0] += 1
      if k[0] > at:
        if fault == 'raise':
          raise RuntimeError("injected fault in the Inster controller")
        out = orig(*a)
        return math.nan, out[1], out[2]
      return orig(*a)
    lac.update = bad
  if fault == 'reset':
    def bad_reset():
      raise RuntimeError("injected fault in reset")
    lac.reset = bad_reset
  if guard is not None and stock_fault == 'raise':
    def bad_stock(*a):
      raise RuntimeError("injected fault in the stock controller")
    guard.stock.update = bad_stock
  if guard is not None and stock_fault == 'nan':
    orig_stock = guard.stock.update

    def nan_stock(*a, k=[0]):
      k[0] += 1
      out = orig_stock(*a)
      return (math.nan, out[1], out[2]) if k[0] == 3 else out
    guard.stock.update = nan_stock
  out, cur = [], lac
  for k in range(n):
    args, _ = inputs(k, VM, nan_curvature=(k == nan_input_at), nan_roll=(k == nan_roll_at))
    if not args[0]:
      if guard is None:
        cur.reset()
      else:
        guard.reset(cur)
        if not guard.active and guard.stock is not None:
          cur = guard.stock
    if guard is None:
      o = cur.update(*args)
    else:
      cur, o = guard.update(cur, args, lambda a=args, c=cur: stock_inputs(a[1], a[3], a[2], a[5], a[8], c), lambda s: None)
    out.append((o[0], o[1]))
  return out, cur


def test_wraps_only_the_inster_controller():
  lac, _ = car_config()
  assert inster_controller(lac)
  plain, _ = _make_v0(HYUNDAI.HYUNDAI_INSTER)  # switches off: the stock v0 itself
  assert not inster_controller(plain)
  g = InsterLateralGuard(plain, lambda: pytest.fail("no fallback is built for the stock controller"))
  assert g.stock is None


def _guard(lac):
  CP, CP_SP, CI = lac._t_cp
  return InsterLateralGuard(lac, lambda: LatControlTorqueV0(CP, CP_SP, CI, DT_CTRL, inster=False))


@pytest.fixture(autouse=True)
def _keep_cp(monkeypatch):
  """_make_v0 builds the controller from CP / CP_SP / CI; keep them on the instance for the fallback (test only)"""
  orig_init = LatControlTorqueV0.__init__

  def init(self, CP, CP_SP, CI, dt, inster=True):
    orig_init(self, CP, CP_SP, CI, dt, inster=inster)
    self._t_cp = (CP, CP_SP, CI)
  monkeypatch.setattr(LatControlTorqueV0, '__init__', init)


def test_healthy_is_bit_identical():
  a, VM = car_config()
  b, VM2 = car_config()
  plain, _ = drive(a, VM)
  g = _guard(b)
  guarded, cur = drive(b, VM2, guard=g)
  assert plain == guarded  # every torque and angle, bit for bit
  assert g.active and g.guards.names == [] and cur is b
  assert any(abs(t) > 0.01 for t, _ in plain)


@pytest.mark.parametrize('fault', ['raise', 'nan'])
def test_fault_gives_the_stock_controller_from_that_step(fault):
  lac, VM = car_config()
  g = _guard(lac)
  out, cur = drive(lac, VM, guard=g, fault=fault)
  assert g.guards.names == [G_LATERAL] and cur is g.stock and not g.active
  assert all(math.isfinite(t) and math.isfinite(x) for t, x in out)
  # from the fault step on: exactly a stock v0 controller started at that step with the same inputs
  ref = LatControlTorqueV0(*lac._t_cp, DT_CTRL, inster=False)
  _, VMr = car_config()
  exp = []
  for k in range(AT, N):
    args, _ = inputs(k, VMr)
    if not args[0]:
      ref.reset()
    exp.append(tuple(ref.update(*args)[:2]))
  assert out[AT:] == exp
  # before the fault: the Inster controller's own commands
  b, VMb = car_config()
  plain, _ = drive(b, VMb, n=AT)
  assert out[:AT] == plain


def test_reset_fault_switches_to_stock():
  lac, VM = car_config()
  g = _guard(lac)
  out, cur = drive(lac, VM, guard=g, fault='reset')
  assert g.guards.names == [G_LATERAL] and cur is g.stock
  assert all(math.isfinite(t) for t, _ in out)


def test_fallback_is_handled_as_today():
  """the stock fallback is not wrapped (review R1 M1): its exception ends the step as today (controlsd ends: the stock loud disengage);
  a non-finite command of it is returned as is for that step (controlsd sets 0, as today) and nothing is latched"""
  lac, VM = car_config()
  g = _guard(lac)
  with pytest.raises(RuntimeError, match="stock controller"):
    drive(lac, VM, guard=g, fault='raise', stock_fault='raise')
  lac2, VM2 = car_config()
  g2 = _guard(lac2)
  out, cur = drive(lac2, VM2, guard=g2, fault='raise', stock_fault='nan')
  assert g2.guards.names == [G_LATERAL] and cur is g2.stock
  bad = [k for k, (t, _) in enumerate(out) if not math.isfinite(t)]
  assert bad == [AT + 2]  # the one non-finite step of the fallback; every later one finite (nothing latched)


def test_one_step_nan_roll_never_latches_zero_torque():
  """review R1 M1: one NaN in vehicleParameters.roll for one step: that step is not blamed (the stock input is not finite); if it left the
  controller's own history non-finite, it is switched to a fresh stock controller: every later command is finite"""
  lac, VM = car_config()
  g = _guard(lac)
  out, _ = drive(lac, VM, guard=g, nan_roll_at=300)
  assert all(math.isfinite(t) for k, (t, _) in enumerate(out) if k != 300)
  assert any(abs(t) > 0.01 for t, _ in out[310:])


def test_nonfinite_stock_input_is_not_blamed():
  """the step with a non-finite stock input is not blamed (controlsd's own zeroing handles it); if that input left the controller's own
  history non-finite and it then gives non-finite commands from finite inputs, it is switched to the stock controller (a fresh one):
  every later command is finite either way"""
  lac, VM = car_config()
  g = _guard(lac)
  out, cur = drive(lac, VM, guard=g, nan_input_at=300, n=301)
  assert g.active and g.guards.names == [] and cur is lac
  lac2, VM2 = car_config()
  g2 = _guard(lac2)
  out2, _ = drive(lac2, VM2, guard=g2, nan_input_at=300)
  assert all(math.isfinite(t) for k, (t, _) in enumerate(out2) if k != 300)
  assert g2.guards.names in ([], [G_LATERAL])


def test_second_fault_on_the_fallback_never_latches_zero_torque():
  """review R2-1: after the switch to the stock controller, one NaN roll poisons stock v0's own measurement filter (upstream; reset() does
  not clear it): the fallback is rebuilt fresh, steering goes on (only that step is non-finite, controlsd zeroes it)"""
  lac, VM = car_config()
  g = _guard(lac)
  out, cur = drive(lac, VM, guard=g, fault='raise', nan_roll_at=AT + 100)
  assert g.guards.names == [G_LATERAL] and cur is g.stock
  assert g.stock_rebuilt >= 1
  bad = [k for k, (t, _) in enumerate(out) if not math.isfinite(t)]
  assert all(k in (AT + 100, AT + 101) for k in bad), bad
  assert any(abs(t) > 0.01 for t, _ in out[AT + 110:])


def test_crawl_plan_guard_falls_back_to_the_model_curvature():
  lac, _ = car_config()
  g = _guard(lac)

  def bad(*_a):
    raise ZeroDivisionError("injected fault in crawl_plan_curvature")
  assert g.guards.call(G_CRAWL, 0.004, bad, 1.0, 0.0, 0.004, DT_CTRL, inputs=(1.0, 0.0, 0.004)) == 0.004
  assert g.guards.names == [G_CRAWL]


def test_car_message_round_trip_and_alert():
  """carControlSP.insterAddOnsOff as controlsd's extension fills it, through bytes, and selfdrived's rule"""
  from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt
  from openpilot.sunnypilot.selfdrive.selfdrived.events import lateral_addons_off
  lac, VM = car_config()
  g = _guard(lac)
  drive(lac, VM, guard=g, fault='raise', n=AT + 5)

  class Fake:
    get_lead_data = staticmethod(ControlsExt.get_lead_data)

  for guard, expect in ((g, ['controlsd.lateral']), (None, [])):
    fake = Fake()
    fake.lat_guard = guard
    sm = {'radarState': messaging.new_message('radarState').radarState,
          'selfdriveStateSP': messaging.new_message('selfdriveStateSP').selfdriveStateSP}
    cc_sp = ControlsExt.state_control_ext(fake, sm)
    msg = messaging.new_message('carControlSP')
    msg.carControlSP = cc_sp
    back = messaging.log_from_bytes(msg.to_bytes())
    md = messaging.log_from_bytes(messaging.new_message('modelDataV2SP').to_bytes())
    assert lateral_addons_off({'modelDataV2SP': md.modelDataV2SP, 'carControlSP': back.carControlSP}) == expect
  assert custom.OnroadEventSP.EventName.insterAddOnFault  # the event the rule raises (visual only, see test_keep_right_guard.py)
