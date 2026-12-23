"""
Fault containment for Keep Right / Blendful's correction inside modeld (inster-dev task controller-tuning 2026-12-23-04, safety review L2,
hazard LAT-6; the same rules as the longitudinal add-ons of push 20, sunnypilot/selfdrive/controls/lib/inster_guard.py).
Offline only; not validated on the car.

Today an exception in BlendfulCorrection (Keep Right, Regular Blendful's correction, the driver's line, the road gate) or in the plan
shift ends modeld: no driving model for the rest of the drive. A non-finite correction would shift the published plan and the desired
curvature to NaN. Each model frame now goes through KeepRightGuard.action:
- healthy: exactly the call modeld made before (get_action_from_model with the correction), nothing added to its arithmetic, so the
  action and the published plan are bit for bit the same;
- an exception, a non-finite correction (k0, F), or a non-finite desired curvature while the stock path's own curvature is finite:
  Keep Right is off for the rest of the drive (no retry while driving), the traceback goes to the log, its name is published in
  modelDataV2SP.insterAddOnsOff (selfdrived shows the visual alert insterAddOnFault, no sound); nothing of the faulty frame reaches the
  published plan (it is the model's own plan shifted by the release glide's first step, below);
- the correction the car was steering with at that moment (c = F k0, curvature) is not dropped in one frame: it is released to 0 by a
  critically damped second-order glide started from its last value and rate (value and rate continuous: no step in the curvature or its
  rate; peak lateral jerk of the release about Keep Right's own release limit, 2 m/s^3 at the speed of the fault). The glide uses only the
  last healthy (c, rate, F) as plain floats and the plan shift; if even that raises, the frame falls back to the stock path at once
  (mode Off: today's car without Blendful).
- After the glide (|c| below 1e-6 1/m, about 0.1 mm at 10 m) every frame is the stock path, as with Blendful set to Off.
A non-finite stock input (the model's own curvature) is not blamed on Keep Right: Keep Right has its own release for that (S3,
blendful_right.py _release_invalid) and stays on.
"""
import math

from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.controls.lib.inster_guard import AddOnGuards

G_KEEP_RIGHT = "keepRight"      # BlendfulCorrection (Regular / Right line, driver's line, road gate) and the plan shift
G_KEEP_RIGHT_LOG = "keepRightLog"  # its log fields (blendfulInster): after a fault the message goes out without them

RELEASE_JERK = 2.0        # m/s^3: peak lateral jerk of the fault release (Keep Right's RELEASE, blendful_right.py)
RELEASE_OMEGA = (0.5, 4.0)  # rad/s: bounds of the glide's natural frequency (slowest about 8 s to settle, fastest about 1 s)
RELEASE_DONE = 1e-6       # 1/m: the glide ends below this curvature (and the stock path takes over)
DT_FRAME = 0.05           # s, model frame (DT_MDL)


def _finite(*xs) -> bool:
  try:
    return all(math.isfinite(float(x)) for x in xs)
  except (TypeError, ValueError):
    return False


class KeepRightGuard:
  """One per modeld process.  `guards` holds the names switched off for this drive (modelDataV2SP.insterAddOnsOff)."""

  def __init__(self):
    self.guards = AddOnGuards("modeld")
    # the last healthy frame's correction as plain floats (curvature c = F k0, 1/m; its rate, 1/(m s); F)
    self.c = 0.0
    self.c_rate = 0.0
    self.gain = 1.0
    self.k0 = 0.0
    self.omega = 0.0  # the glide's natural frequency once it runs, rad/s

  @property
  def ok(self) -> bool:
    return self.guards.ok(G_KEEP_RIGHT)

  @property
  def releasing(self) -> bool:
    """after a fault: the release glide still runs"""
    return not self.ok and self.c != 0.0

  def _record(self, k0: float, gain: float) -> None:
    c = gain * k0
    self.c_rate = (c - self.c) / DT_FRAME
    self.c, self.gain, self.k0 = c, gain, k0

  def action(self, model, model_output: dict, prev_action, lat_action_t: float, long_action_t: float, v_ego: float, correction, stock):
    """correction(kappa_m) -> (k0, F): Keep Right's call (BlendfulCorrection.update and its gain).  stock() -> the action of the stock
    path (mode Off: get_action_from_model with upstream Blendful disabled), only called after a fault."""
    plan0 = model_output['plan']
    got = []

    def checked(kappa_m):
      k0, gain = correction(kappa_m)
      if not _finite(k0, gain):  # before the plan is shifted: a NaN must never reach the published plan
        raise FloatingPointError(f"non-finite correction k0={k0} F={gain}")
      got.append((k0, gain))
      return k0, gain

    try:
      act = model.get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego, correction=checked)
      if _finite(act.desiredCurvature):
        if got:  # the release after a later fault starts from the last frame that was healthy as a whole
          self._record(float(got[-1][0]), float(got[-1][1]))
        return act
      model_output['plan'] = plan0
      act_stock = stock()
      if not _finite(act_stock.desiredCurvature):
        return act_stock  # the model's own output is not finite: not Keep Right's fault (it stays on)
      reason = "non-finite desired curvature"
    except Exception as e:  # noqa: BLE001 -- any fault of Keep Right must not end modeld
      cloudlog.exception("inster add-on keepRight (modeld) raised")
      reason = f"{type(e).__name__}: {e}"[:200]
    self.guards.disable(G_KEEP_RIGHT, reason)
    model_output['plan'] = plan0
    self._start_release(v_ego)
    return self.release_action(model, model_output, prev_action, lat_action_t, long_action_t, v_ego, stock)

  def _start_release(self, v_ego: float) -> None:
    if not _finite(self.c, self.c_rate, self.gain) or self.gain == 0.0:
      self.c = self.c_rate = 0.0
      return
    vv = max(float(v_ego), 1.0) if _finite(v_ego) else 1.0
    # x(t) = c (1 + w t) e^{-w t} from rest has its peak rate c w / e: w = e J / (|c| v^2) keeps the peak lateral jerk at J
    w = math.e * RELEASE_JERK / max(abs(self.c) * vv * vv, 1e-9)
    self.omega = min(max(w, RELEASE_OMEGA[0]), RELEASE_OMEGA[1])

  def release_action(self, model, model_output: dict, prev_action, lat_action_t: float, long_action_t: float, v_ego: float, stock):
    """a frame after a fault: the release glide while it runs, then the stock path"""
    if self.c == 0.0:
      return stock()
    plan0 = model_output['plan']
    try:
      w, dt = self.omega, DT_FRAME
      # critically damped: c'' = -2 w c' - w^2 c, semi-implicit step (stable for every w dt)
      acc = -2.0 * w * self.c_rate - w * w * self.c
      self.c_rate += acc * dt
      self.c += self.c_rate * dt
      if abs(self.c) < RELEASE_DONE or not _finite(self.c, self.c_rate):
        self.c = self.c_rate = 0.0
        return stock()
      k0 = self.c / self.gain
      act = model.get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego,
                                        correction=lambda _kappa_m: (k0, self.gain))
      if _finite(act.desiredCurvature):
        return act
      # the model's own output is not finite this frame (not the glide's doing): the stock path for this frame on the model's own plan,
      # the glide goes on next frame (review R1 S1)
      model_output['plan'] = plan0
      return stock()
    except Exception:  # noqa: BLE001
      cloudlog.exception("keepRight fault release failed: stock path at once")
    model_output['plan'] = plan0
    self.c = self.c_rate = 0.0
    return stock()

  def fill_log(self, fill, builder, *args) -> None:
    """Keep Right's log fields (blendful_right.fill_log): skipped for the drive after Keep Right's fault (its state is not trusted) or
    after a fault of the log itself (the message then goes out without them)"""
    if not (self.ok and self.guards.ok(G_KEEP_RIGHT_LOG)):
      return
    try:
      fill(builder, *args)
    except Exception as e:  # noqa: BLE001
      cloudlog.exception("blendfulInster: Keep Right's log fields failed; sent without them for this drive")
      self.guards.disable(G_KEEP_RIGHT_LOG, f"{type(e).__name__}: {e}"[:200])
