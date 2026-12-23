"""
C2 building blocks of the Inster longitudinal planner (owner 18 Dec 2026 00:32 / 00:36: every control change at least C2, no step in
acceleration and none in jerk; task -40-, inster-dev results/2026-12-23_c2_longitudinal). Offline only; not validated on the car.

c2_follow: moves a value toward a goal with its jerk inside [-j_down, j_up] and the jerk changing at most `snap` per second, so
  that a still goal is reached without passing it (the same law as the known-distance rule's output follower, _follow in
  sunnypilot/selfdrive/controls/lib/known_distance_brake.py). Used for the cruise term: its onset, the turn at its peak and its
  finish become S-shaped (a jerk bump instead of a jerk step).
smin: smooth minimum of two candidates (cubic polynomial, C2): exactly min(a, b) when they are K_SMIN or more apart; closer
  than that it hands over from one to the other with continuous jerk. Never above min(a, b) (never less braking), at most
  K_SMIN / 6 below it (both equal); nested over three terms at most ~0.053 m/s^2 below (all three equal).
"""
import math

K_SMIN = 0.2       # m/s^2: width of the hand-over between two candidates (at most 0.033 m/s^2 extra braking when equal)
SNAP_CRUISE = 2.0  # m/s^4: largest change of the cruise term's jerk toward release / acceleration (as the known-distance rule:
                   # jerk 0 -> 1 m/s^3 in 0.5 s): the turn at the peak and the finish are gentle
SNAP_CRUISE_BRAKE = 4.0  # m/s^4: the same toward braking / less acceleration (the jerk falling): the build-up of braking and the
                         # turn from accelerating to braking are quicker, so braking is not held back (jerk 0 -> -0.8 m/s^3 in 0.2 s)
SNAP_CRUISE_URGENT = 16.0  # m/s^4: ... rising to this as the term stands 1 -> 2 m/s^2 above its goal (a target that suddenly drops
                           # far below a term still accelerating: the turn takes ~0.2 s instead of ~0.7 s; like the known-distance
                           # rule's SNAP_LATE, braking is not held back by the smoothing; jerk still continuous); the same toward
                           # release while the term brakes (fading out over its last 0.1 m/s^2 of braking) and stands 1 -> 2 m/s^2
                           # below its goal (a target back after a brief dip,
                           # a set speed raised during braking: no braking held on after the goal has left; review round 2)


def j_stop(gap: float, snap: float, dt: float) -> float:
  """largest jerk from which this cycle's step plus a fade at `snap` (in steps of snap * dt) stops within `gap` (>= 0)"""
  return snap * (math.sqrt(dt * dt / 4.0 + 2.0 * gap / snap) - dt / 2.0)


def c2_follow(a: float, j: float, goal: float, j_down: float, j_up: float, snap: float, dt: float,
              snap_down: float | None = None, goal_rate: float = 0.0, a_lo: float = -math.inf,
              a_hi: float = math.inf, snap_up: float | None = None) -> tuple[float, float]:
  """-> (new value, its jerk): one step of a, with jerk j, toward goal (C2, see the module text). snap_down (default snap): the
  largest decrease of the jerk per second (toward braking or less acceleration: the build-up of braking and the turn from
  accelerating to braking); every increase of the jerk (release of braking, onset of acceleration) and the planned stop at the
  goal use snap (build-up quicker than the release, as the agreed curve shape). goal_rate: how fast the
  goal itself moves (m/s^3; feed-forward, so a moving goal is followed without lagging behind it and a goal that turns toward the
  value is met in time; 0 = a still goal). a_lo / a_hi: hard bounds of the value (a floor, a cap): approached like a still goal,
  so the value rounds into them instead of passing them (a goal moving onto a bound stops there, the value with it). snap_up
  (default snap): the largest increase of the jerk per second (the planned stop at the goal still uses snap)"""
  e = goal - a
  j_want = goal_rate + math.copysign(j_stop(abs(e), snap, dt), e)
  if a > a_lo:
    j_want = max(j_want, -j_stop(a - a_lo, snap, dt))
  if a < a_hi:
    j_want = min(j_want, j_stop(a_hi - a, snap, dt))
  j_want = min(max(j_want, -j_down), j_up)
  s_dn = snap if snap_down is None else snap_down
  s_up = snap if snap_up is None else snap_up
  j = min(max(j_want, j - s_dn * dt), j + s_up * dt)
  return a + j * dt, j


def smin(a: float, b: float, k: float = K_SMIN, fallback: float = 0.0) -> float:
  """smooth minimum (cubic polynomial; C2 in a and b): min(a, b) - k/6 * max(0, 1 - |a - b| / k)^3. NaN-safe (task -1295-, C2
  option C-A): a non-finite argument never wins, it is left out (the other one is returned as it is); with both non-finite the
  finite `fallback` (the caller's coasting / fault value) is returned, never NaN"""
  if not (math.isfinite(a) and math.isfinite(b)):
    return a if math.isfinite(a) else (b if math.isfinite(b) else fallback)
  h = max(k - abs(a - b), 0.0) / k
  return min(a, b) - h * h * h * k / 6.0
