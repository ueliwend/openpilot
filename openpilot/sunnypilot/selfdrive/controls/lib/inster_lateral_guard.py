"""
Fault containment for the Inster steering controller in controlsd (inster-dev task controller-tuning 2026-12-23-04, safety review L2,
hazard LAT-6; the rules of push 20's inster_guard.py). Offline only; not validated on the car.

The Inster controller (latcontrol_torque_v0 with the Inster switches: speed feed-forward table, stiction term, steering-angle PID, MPC,
cooperative steering; inster_lateral.py) runs in controlsd's 100 Hz loop, which also sends the speed commands. Today an exception there
ends controlsd (steering and speed control gone for the drive) and a non-finite torque is set to 0 by controlsd without an alert
(engaged, not steering). Now:
- healthy: exactly the call controlsd made before (nothing added to its arithmetic: bit for bit the same torque and log);
- an exception, or a non-finite torque / angle while the stock inputs are finite: the stock sunnypilot v0 torque controller with the
  Inster switches off (kept from the start of the drive, never updated while healthy) gives this cycle's command and every later one;
  the Inster controller is off for the rest of the drive (no retry while driving), the traceback goes to the log, "lateral" is
  published in carControlSP.insterAddOnsOff, selfdrived shows insterAddOnFault (visual only). Its learned-value holds (MPC_FIXED) and
  the crawl plan go with it: the stock controller uses the learners' values. The car side limits the change of the command as always
  (ramp 3 up / 6 down raw per 10 ms, cap 409, panda).
- if the stock controller faults as well: torque 0 from then on (what controlsd does today with a non-finite torque) and
  "lateralStock" is published: the same visual alert. Whether this case must sound / disengage is the owner's question (RESULT.md).
- a non-finite stock input (desired curvature, speed, wheel angle) is not blamed on the Inster controller: controlsd's own zeroing
  handles that cycle, the controller stays on (the same rule as push 20's `inputs`).
"""
from openpilot.cereal import log
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.controls.lib.inster_guard import AddOnGuards, finite

G_LATERAL = "lateral"             # the Inster steering controller (self.LaC with any Inster switch)
G_LATERAL_STOCK = "lateralStock"  # the stock v0 fallback faulted too: torque 0
G_CRAWL = "crawlPlan"             # crawl_plan_curvature (Inster "F" below 1.4 m/s)


def inster_controller(lac) -> bool:
  """True for the v0 torque controller with an Inster switch on (the only controller this guard wraps)"""
  return bool(getattr(lac, 'inster_angle_pi', False) or getattr(lac, 'inster_ff', False) or
              getattr(lac, 'inster_friction', False) or getattr(lac, 'inster_mpc', None) is not None)


def _outputs_finite(out) -> bool:
  return isinstance(out, tuple) and len(out) == 3 and finite(out[0]) and finite(out[1])


class InsterLateralGuard:
  """One per controlsd.  stock: the fallback controller (None: not the Inster controller, nothing is wrapped)."""

  def __init__(self, lac, make_stock):
    self.guards = AddOnGuards("controlsd")
    self.stock = make_stock() if inster_controller(lac) else None

  @property
  def active(self) -> bool:
    """the Inster controller is wrapped and still on"""
    return self.stock is not None and self.guards.ok(G_LATERAL)

  def update(self, lac, args: tuple, stock_inputs: tuple, prime_stock):
    """lac.update(*args) under containment.  Returns (controller in use from now on, (torque, angle, log)).  prime_stock(stock) gives the
    stock controller the current torque parameters, model and lag before its first update."""
    if self.stock is None:
      return lac, lac.update(*args)
    if self.guards.ok(G_LATERAL):
      try:
        out = lac.update(*args)
        if _outputs_finite(out) or not finite(stock_inputs):
          return lac, out
        reason = "non-finite output"
      except Exception as e:  # noqa: BLE001 -- a fault of the Inster controller must not end controlsd
        cloudlog.exception("inster add-on lateral (controlsd) raised")
        reason = f"{type(e).__name__}: {e}"[:200]
      self.guards.disable(G_LATERAL, reason)
      try:
        prime_stock(self.stock)
      except Exception:  # noqa: BLE001 -- the stock controller still runs with the car's parameters
        cloudlog.exception("inster lateral fallback: priming the stock controller failed")
    return self.stock, self.stock_update(args, stock_inputs)

  def stock_update(self, args: tuple, stock_inputs: tuple):
    if self.guards.ok(G_LATERAL_STOCK):
      try:
        out = self.stock.update(*args)
        if _outputs_finite(out) or not finite(stock_inputs):
          return out
        reason = "non-finite output"
      except Exception as e:  # noqa: BLE001
        cloudlog.exception("inster lateral fallback (stock v0) raised")
        reason = f"{type(e).__name__}: {e}"[:200]
      self.guards.disable(G_LATERAL_STOCK, reason)
    return 0.0, 0.0, log.ControlsState.LateralTorqueState.new_message()

  def reset(self, lac) -> None:
    """lac.reset() (lateral control inactive) under the same containment"""
    if self.stock is None or not self.guards.ok(G_LATERAL):
      try:
        lac.reset()
      except Exception as e:  # noqa: BLE001
        if self.stock is None:
          raise
        cloudlog.exception("inster lateral fallback (stock v0) reset raised")
        self.guards.disable(G_LATERAL_STOCK, f"{type(e).__name__}: {e}"[:200])
      return
    try:
      lac.reset()
    except Exception as e:  # noqa: BLE001
      cloudlog.exception("inster add-on lateral (controlsd) reset raised")
      self.guards.disable(G_LATERAL, f"{type(e).__name__}: {e}"[:200])
