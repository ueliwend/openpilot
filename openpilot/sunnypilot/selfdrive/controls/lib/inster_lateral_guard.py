"""
Fault containment for the Inster steering controller in controlsd (inster-dev task controller-tuning 2026-12-23-04, safety review L2,
hazard LAT-6; the rules of push 20's inster_guard.py). Offline only; not validated on the car.

The Inster controller (latcontrol_torque_v0 with the Inster switches: speed feed-forward table, stiction term, steering-angle PID, MPC,
cooperative steering; inster_lateral.py) runs in controlsd's 100 Hz loop, which also sends the speed commands. Today an exception there
ends controlsd (steering and speed control gone for the drive) and a non-finite torque is set to 0 by controlsd without an alert
(engaged, not steering). Now:
- healthy: exactly the call controlsd made before (nothing added to its arithmetic: bit for bit the same torque and log);
- an exception, or a non-finite torque / angle while every number the controller reads from the stock path is finite (stock_inputs):
  the stock sunnypilot v0 torque controller with the Inster switches off (built at the start of the drive, never updated while healthy)
  gives this cycle's command and every later one; the Inster controller is off for the rest of the drive (no retry while driving), the
  traceback goes to the log, "lateral" is published in carControlSP.insterAddOnsOff, selfdrived shows insterAddOnFault (visual only).
  controlsd keeps everything else as it was (the held learned values, the crawl plan). The car side limits the change of the command as
  always (ramp 3 up / 6 down raw per 10 ms, cap 409, panda).
- the stock fallback itself is handled as controlsd handles any controller today: a non-finite command is set to 0 by controlsd for that
  cycle (not latched: if its own state went non-finite it is rebuilt fresh), an exception ends controlsd (the stock loud disengage). Whether a non-finite steering command should sound is the
  owner's question (RESULT.md).
- a non-finite stock input is not blamed on the Inster controller: controlsd's own zeroing handles that cycle, the controller stays on
  (the same rule as push 20's `inputs`). If such an input left the controller's own history non-finite and it then gives non-finite
  commands from finite inputs, it is switched to the stock controller (a fresh one).
"""
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.controls.lib.inster_guard import AddOnGuards, finite

G_LATERAL = "lateral"             # the Inster steering controller (self.LaC with any Inster switch)
G_CRAWL = "crawlPlan"             # crawl_plan_curvature (Inster "F" below 1.4 m/s)


def inster_controller(lac) -> bool:
  """True for the v0 torque controller with an Inster switch on (the only controller this guard wraps)"""
  return bool(getattr(lac, 'inster_angle_pi', False) or getattr(lac, 'inster_ff', False) or
              getattr(lac, 'inster_friction', False) or getattr(lac, 'inster_mpc', None) is not None)


def stock_inputs(CS, lp, VM, desired_curvature: float, lat_delay: float, lac) -> tuple:
  """every number the Inster and the stock controller read from controlsd's stock path in one update (review R1 M1)"""
  tp = getattr(lac, 'torque_params', None)
  return (CS.vEgo, CS.steeringAngleDeg, CS.steeringRateDeg, CS.steeringTorque, lp.roll, lp.angleOffsetDeg, desired_curvature, lat_delay,
          VM.sR, VM.cF, VM.cR) + ((tp.latAccelFactor, tp.latAccelOffset, tp.friction) if tp is not None else ())


def _outputs_finite(out) -> bool:
  return isinstance(out, tuple) and len(out) == 3 and finite(out[0]) and finite(out[1])


class InsterLateralGuard:
  """One per controlsd.  stock: the fallback controller (None: not the Inster controller, nothing is wrapped)."""

  def __init__(self, lac, make_stock):
    self.guards = AddOnGuards("controlsd")
    self.make_stock = make_stock
    self.stock = make_stock() if inster_controller(lac) else None
    self.stock_rebuilt = 0  # times the fallback was rebuilt after its own state went non-finite (review R2-1)

  @property
  def active(self) -> bool:
    """the Inster controller is wrapped and still on"""
    return self.stock is not None and self.guards.ok(G_LATERAL)

  def update(self, lac, args: tuple, inputs, prime_stock):
    """lac.update(*args) under containment.  Returns (controller in use from now on, (torque, angle, log)).  inputs: a callable giving
    stock_inputs(...) (evaluated only after a non-finite command).  prime_stock(stock) gives the stock controller the current torque
    parameters, model and lag before its first update."""
    if self.stock is None:
      return lac, lac.update(*args)  # not the Inster controller: the plain call, as today
    if not self.guards.ok(G_LATERAL):
      # the stock fallback after a fault: the plain call (a non-finite command is zeroed by controlsd for that cycle, an exception ends
      # controlsd, as today); if its command is non-finite while every input is finite, its own state is (upstream v0 keeps a NaN in its
      # measurement filter, reset() does not clear it): a fresh one, primed, from the next cycle (review R2-1)
      out = lac.update(*args)
      if not _outputs_finite(out) and finite(inputs()):
        cloudlog.error("inster lateral fallback: stock controller state not finite, rebuilt")
        self.stock = self.make_stock()
        self.stock_rebuilt += 1
        prime_stock(self.stock)
        return self.stock, out
      return lac, out
    try:
      out = lac.update(*args)
      if _outputs_finite(out) or not finite(inputs()):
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
    return self.stock, self.stock.update(*args)

  def reset(self, lac) -> None:
    """lac.reset() (lateral control inactive); the Inster controller's under the same containment"""
    if not self.active:
      lac.reset()
      return
    try:
      lac.reset()
    except Exception as e:  # noqa: BLE001
      cloudlog.exception("inster add-on lateral (controlsd) reset raised")
      self.guards.disable(G_LATERAL, f"{type(e).__name__}: {e}"[:200])
