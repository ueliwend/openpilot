"""
Fault containment for the Inster add-ons (inster-dev task -1295-, safety review L2 / L3; results/2026-12-23_plan_finite_guards).
Offline only; not validated on the car.

An add-on call that raises, or returns a non-finite number, would end its process today (plannerd / radard: the car runs on the
last command for up to ~3.5 s, then drops out for the rest of the drive) or, for a NaN, poison the long controller. Each add-on
call site goes through AddOnGuards.call instead:
- healthy: the add-on's own result, unchanged (the guard adds no arithmetic: bit-identical);
- on an exception or a non-finite result: the stock value of that call site for this cycle (computed without the add-on, never
  the add-on's last output), the add-on is switched off for the rest of the drive (latched: no retry while driving), the
  traceback goes to the log, and the add-on's name is published (longitudinalPlanSP.addOnsOff, radarState.insterAddOnsOff), which
  plannerd turns into one visual alert (insterAddOnFault, no sound).
"""
import math

import numpy as np

from openpilot.common.swaglog import cloudlog


def finite(x) -> bool:
  """True if every number in x is finite: floats / ints / numpy scalars and arrays, and tuples / lists / dicts of them; None,
  bools and text count as finite; any other object (a message builder) is not inspected (its call site checks what it needs)"""
  if x is None or isinstance(x, (bool, str, np.bool_)):
    return True
  if isinstance(x, (int, float, np.integer, np.floating)):
    return math.isfinite(x)
  if isinstance(x, np.ndarray):
    return bool(np.all(np.isfinite(x))) if x.dtype.kind in "fc" else True
  if isinstance(x, (tuple, list)):
    return all(finite(v) for v in x)
  if isinstance(x, dict):
    return all(finite(v) for v in x.values())
  return True


class AddOnGuards:
  """the add-ons of one process; `off` maps the name of each add-on switched off for this drive to the reason"""
  def __init__(self, process: str):
    self.process = process
    self.off: dict[str, str] = {}

  def ok(self, name: str) -> bool:
    return name not in self.off

  @property
  def names(self) -> list[str]:
    return sorted(self.off)

  def disable(self, name: str, reason: str) -> None:
    if name not in self.off:
      self.off[name] = reason
      cloudlog.error(f"inster add-on {name} ({self.process}) off for this drive: {reason}")

  def call(self, name: str, fallback, fn, *args, check=finite, inputs=None, **kwargs):
    """fn(*args, **kwargs) if the add-on is on and that call neither raises nor fails `check`; otherwise the fallback (a value,
    or a callable without arguments that computes the stock value) and the add-on is off for the rest of the drive. `inputs`:
    the numbers the add-on gets from the stock path; if one of them is not finite the add-on is not called this cycle (the
    fallback, nothing switched off: the fault is upstream, not the add-on's; the planner's finite check deals with it)"""
    if name in self.off or (inputs is not None and not finite(inputs)):
      return fallback() if callable(fallback) else fallback
    try:
      out = fn(*args, **kwargs)
      if check(out):
        return out
      reason = "non-finite output"
    except Exception as e:  # noqa: BLE001 -- any fault of an add-on must not end the process
      cloudlog.exception(f"inster add-on {name} ({self.process}) raised")
      reason = f"{type(e).__name__}: {e}"[:200]
    self.disable(name, reason)
    return fallback() if callable(fallback) else fallback
