"""
Curve speed from the driving model's path (Inster option O5, inster-dev results/2026-12-20_curves).

Replaces SCC Vision's curve target for the Inster's planner (owner 18 Dec 2026: "too much slowdown in gentle curves, too late
slowdown for tighter curves at lower speed"). Two faults of SCC Vision are removed at the root:
  * its target: v = sqrt(2.0 / curvature) with the curvature taken as (97th percentile of the model's lateral acceleration) / v_ego^2,
    then lowered by a_target * 4 s (up to 14 km/h); one lateral acceleration 2.0 m/s^2 for every radius;
  * its braking: the target goes through the cruise term, which never knows the distance to the curve and brakes at most
    0.5 m/s^2 (A_CRUISE_MIN), so tight curves are reached too fast and the braking happens in the curve.
Here every point of the model's path gives a curve speed sqrt(a_lat(R) R) with a lateral acceleration per radius (lat_law: one C2
law, 2.0 m/s^2, more in tight bends where the owner drives more; results/2026-12-20_curves, results/2026-12-23_curve_law_c2), and the point that needs the most
braking becomes a target at a known distance for the known-distance braking rule (known_distance_brake.py: S-shaped onset and
finish, C2 follower, starts at 0.5 m/s^2 need, normal cap 1.2, late 1.5); each model frame's most binding point is the target.
An optional confirmation (CONFIRM_T > 0; off as shipped): a curve point counts only once every model frame of the last CONFIRM_T has
shown a curve point at about the same place (CONFIRM_SPREAD), the target being the highest of the frames of the last TARGET_T at the
newest frame's distance (fewer false slowdowns, tight curves later; the job's table, option O5c). In the curve the rule's speed law
holds the curve speed of the model's present curvature.
The rule can only add braking (one candidate of the planner's min()). Offline only; not validated on the car.
"""
import math
from collections import deque

from openpilot.sunnypilot.selfdrive.controls.lib.known_distance_brake import Target, KdSource

# lateral acceleration per curve radius (m -> m/s^2): one smooth law (owner 22 Dec 2026 19:02: one C2 curve, no plateau or bump;
# inster-dev results/2026-12-23_curve_law_c2, replacing the 9-point table of option O5 whose v^2 was linear between the points).
# The owner's own law: his upper quartile over radius, fitted on his own curves (his speed, no lead, no blinker, no junction turn:
# 457 curves on 62 drives) as LAW_A_LO + (LAW_A_HI - LAW_A_LO) / (1 + (R / LAW_R0)^LAW_P): falling with the radius, C-infinity, the
# tight end bounded by his 90th percentile ceiling 2.45 (both ends of the fit sit on their bounds). The car keeps 2.0 m/s^2 (SCC
# Vision's / mapd's number) as the floor, as O5 did (his own law alone slowed medium and gentle curves more: his town curves are held
# by limits and traffic), joined by a C2 smooth maximum of width LAW_W: exactly 2.0 where his law is more than LAW_W below it (R from
# 63.7 m), exactly his law where it is more than LAW_W above (R up to 39.8 m). Values: 2.42 at R 5 m, 2.26 at 22.6 m, 2.09 at 40.4 m,
# 2.0 from 63.7 m (today's table: 2.36, 2.36, 2.0, 2.0).
LAW_A_HI = 2.45          # m/s^2
LAW_A_LO = 0.3           # m/s^2 (below the floor: never used on its own)
LAW_R0 = 153.673         # m
LAW_P = 1.2125
LAW_FLOOR = 2.0          # m/s^2
LAW_W = 0.1              # m/s^2: half-width of the smooth maximum
A_LAT_MAX = 3.0          # m/s^2: never plan above this (steering request ceiling 3.3 m/s^2 without roll, inster_lateral.py)
R_STRAIGHT = 1e6         # m: a non-finite radius is taken as straight, a larger one as this (curve_speed passes R 5 m ... 1e5 m)
K_MIN = 1.0 / 1500.0     # 1/m: straighter than this is no curve
K_MAX = 1.0 / 5.0        # 1/m: tighter than R 5 m is taken as R 5 m (an implausible model value never asks for a stop)
X_MIN = 1.0              # m: points nearer than this are not targets
CONFIRM_T = 0.0          # s: every model frame of this window must show the curve point ... (0 = off: option O5, shipped; 0.6 = O5c:
                         # 3x fewer false slowdowns but tight curves reached too fast more often than today, results/2026-12-20_curves)
CONFIRM_SPREAD = 40.0    # m: ... within this spread of its road position
TARGET_T = 0.3           # s: the target is the highest of the frames of this last part of the window
FRAME_MAX_AGE = 0.5      # s: without confirmation, a model frame older than this gives no target (the model stopped; review R2-1)
HOLD_MARGIN = 1.0        # m/s: the hold in the curve starts this far below the curve speed (its speed law then allows +0.5 m/s^2,
                         # falling to 0 at the curve speed: the car is not pushed past the curve speed in the curve)
KEY_AHEAD = ("modelCurve",)
KEY_HERE = ("modelCurveHere",)


def lat_law_own(radius: float) -> float:
  """the owner's own law (m/s^2) for a curve of this radius (m): falling with the radius, C-infinity"""
  r = min(radius, R_STRAIGHT) if math.isfinite(radius) and radius > 0.0 else R_STRAIGHT   # (R <= 0 is never passed)
  return LAW_A_LO + (LAW_A_HI - LAW_A_LO) / (1.0 + (r / LAW_R0) ** LAW_P)


def smooth_max(f: float, x: float, w: float) -> float:
  """C2 (in fact C3) maximum of f and x: f where x <= f - w, x where x >= f + w, between f + w g(s) with s = (x - f) / w and
  g(s) = 2 F((s + 1) / 2), F(u) = u^6 - 3 u^5 + 2.5 u^4 (g' = smootherstep); never below max(f, x)"""
  s = (x - f) / w
  if s <= -1.0:
    return f
  if s >= 1.0:
    return x
  u = 0.5 * (s + 1.0)
  return f + w * 2.0 * u ** 4 * (u * u - 3.0 * u + 2.5)


def lat_law(radius: float) -> float:
  """lateral acceleration target (m/s^2) for a curve of this radius (m): the C2 smooth maximum of the floor and the owner's law.
  The curve speed sqrt(a R) rises with the radius (test_model_curve_speed.py)."""
  return min(smooth_max(LAW_FLOOR, lat_law_own(radius), LAW_W), A_LAT_MAX)


def curve_speed(kappa: float) -> float:
  """m/s for a curvature (1/m)"""
  r = 1.0 / min(max(kappa, 1e-5), K_MAX)
  return math.sqrt(lat_law(r) * r)


class ModelCurveSpeed:
  def __init__(self):
    self.hist = deque()   # (time s, frame id, v_t or None, road position of the point m)
    self.odo = 0.0        # m driven (road position of the car)
    self.t = 0.0
    self.v_target = 0.0   # logged: the confirmed target ahead (0 = none)
    self.distance = 0.0
    self.v_here = 0.0     # logged: curve speed of the present curvature (0 = straight)

  def reset(self):
    self.hist.clear()
    self.v_target = self.distance = self.v_here = 0.0

  def update(self, xs, rates, vels, v_ego: float, dt: float, frame_id, v_cruise: float) -> list[Target]:
    """one planner cycle: the model's path (position.x, orientationRate.z, velocity.x), the car's speed, the cycle time, an id of
    the model frame (a repeated id = the same frame again) and the set speed -> targets for the known-distance rule"""
    self.t += dt
    self.odo += max(0.0, v_ego) * dt
    self.v_target = self.distance = self.v_here = 0.0
    # Python lists: the planner passes capnp list readers, which pycapnp 2.1.0 cannot slice (TypeError, plannerd crash; 22 Dec 2026)
    xs, rates, vels = list(xs), list(rates), list(vels)
    n = min(len(xs), len(rates), len(vels))
    if n == 0:
      self.hist.clear()
      return []
    best = None                                  # (need, v_t, x)
    for x, r, v in zip(xs[:n], rates[:n], vels[:n], strict=True):
      if not (math.isfinite(x) and math.isfinite(r) and math.isfinite(v)) or x < X_MIN:
        continue
      k = abs(r) / max(v, 1.0)
      if k < K_MIN:
        continue
      vt = curve_speed(k)
      need = (v_ego * v_ego - vt * vt) / max(x, 1.0)
      if best is None or need > best[0]:
        best = (need, vt, x)
    if not self.hist or self.hist[-1][1] != frame_id:
      self.hist.append((self.t, frame_id, None if best is None else best[1], None if best is None else self.odo + best[2]))
    while len(self.hist) > 1 and self.t - self.hist[0][0] > CONFIRM_T:   # the newest frame always stays
      self.hist.popleft()
    out = []
    span_ok = len(self.hist) >= 2 and self.hist[-1][0] - self.hist[0][0] >= CONFIRM_T - 0.25
    if CONFIRM_T <= 0.0:                        # no confirmation: the newest frame's point, while that frame is fresh
      # only while it asks for braking (target below the car's speed): a target that stayed on between curves would keep the
      # rule switched on and brake below its 0.5 m/s^2 start (opus review)
      if self.hist[-1][2] is not None and self.t - self.hist[-1][0] <= FRAME_MAX_AGE and self.hist[-1][2] < v_ego:
        d = max(0.0, self.hist[-1][3] - self.odo)
        out.append(Target(self.hist[-1][2], d, KdSource.modelCurve, key=KEY_AHEAD))
        self.v_target, self.distance = self.hist[-1][2], d
    elif span_ok and all(h[2] is not None for h in self.hist):
      pos = [h[3] for h in self.hist]
      if max(pos) - min(pos) < CONFIRM_SPREAD:
        # the window confirms that a curve is there; the target is the highest of the frames of the last TARGET_T only (the model
        # sees a tight curve sharpen as it comes nearer: the whole window's highest target would lag that; the newest frame
        # alone lets single sharper frames brake, results/2026-12-20_curves §4), at the newest frame's distance
        recent = [h[2] for h in self.hist if self.t - h[0] <= TARGET_T] or [self.hist[-1][2]]   # no new frame lately: the newest
        vt = max(recent)
        d = max(0.0, self.hist[-1][3] - self.odo)
        if vt < v_ego:
          out.append(Target(vt, d, KdSource.modelCurve, key=KEY_AHEAD))
          self.v_target, self.distance = vt, d
    # in the curve: hold the curve speed of the model's present curvature (its nearest point ahead)
    k0 = next((abs(r) / max(v, 1.0) for x, r, v in zip(xs[:n], rates[:n], vels[:n], strict=True)
               if math.isfinite(x) and math.isfinite(r) and math.isfinite(v) and x >= X_MIN), 0.0)
    if k0 >= K_MIN:
      vh = curve_speed(k0)
      self.v_here = vh
      # only near or above the curve speed: well below it the hold's speed law would cap the car's acceleration (review R1-8)
      if vh < v_cruise and v_ego > vh - HOLD_MARGIN:
        out.append(Target(vh, 0.0, KdSource.modelCurve, key=KEY_HERE, hold=True))
    return out
