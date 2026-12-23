"""
Braking rule for speed targets at a known distance (Inster option 2A).

A target asks: be at most v_t at the point d metres ahead. The rule predicts where the car will be once the commands
already sent have acted (the car's actuator delay), counts the remaining jerk-limited ramp-in as lost distance, and
starts braking once the deceleration needed reaches A_PLAN; then it follows that need, up to A_COMF, and up to A_LATE
when even A_COMF does not suffice (late). The need is that of an S-shaped speed curve (owner 17 Dec 20:56): deceleration
ramps in (J_IN), holds, and fades to zero at J_FIN exactly as v_t is reached at the point, so braking ends without a step;
it is capped at the normal cap, and "late" is judged on the constant-deceleration need as before, so where the point is too
near for the fade the finish is sharper instead of the braking stronger. In the last
metres and past the point (roundabout ring) one continuous speed law holds v_t (with the target's feed-forward where v_t
itself moves, roundabout ring). Each target has its own activation, cap, late latch and profile (start threshold, jerks); the
rule's candidate is the lowest of their commands, followed with limited jerk AND limited snap (C2: no step in acceleration and
none in jerk; owner 18 Dec 00:36). It is one candidate of the planner's min(): it can only ever add braking.
Design: inster-dev results/2026-12-16_long_pkg1_roundabout/DESIGN.md §3. Offline only; not validated on the car.
"""
import math
from collections import deque
from dataclasses import dataclass

# --- parameters (reasons: DESIGN.md §3.4) ---
A_PLAN = 0.5         # m/s^2: braking starts when this much is needed; typical deceleration of the rule
A_COMF = 1.2         # m/s^2: normal upper bound (owner 16 Dec 23:10)
A_LATE = 1.5         # m/s^2: upper bound when A_COMF does not suffice (owner 16 Dec 23:10)
LATE_HYST = 0.1      # m/s^2: late ends once the need is this far below A_COMF
J_IN = 0.8           # m/s^3: towards more braking
J_LATE = 1.5         # m/s^3: towards more braking when late
J_OUT = 1.0          # m/s^3: back towards release
J_FIN = 0.5          # m/s^3: planned fade of the deceleration to zero as v_t is reached (gentle finish, owner 17 Dec 20:56)
K_HOLD = 0.5         # 1/s: speed law at and past the point (both sides of v_t)
A_HOLD_MAX = 0.5     # m/s^2: the speed law never asks for more than this at the target speed ...
A_HOLD_LOW = 1.0     # m/s^2: ... and at most this from standstill (linear in between: a launch near the point, review S4)
D_NEAR = 5.0         # m: last metres: no late switch, at least the speed law; floor of the constant-deceleration need
D_FADE_MIN = 0.5     # m: floor of the distance in the fade need (the fade runs on in the last metres)
RELEASE_EPS = 0.002  # m/s^2: after the targets end the output glides to this far above the planner's other minimum ...
RELEASE_DONE = 0.001 # m/s^2: ... and is released once it is this far above it (C2 hand-over: no step in the min(); the glide
                     # meets the other minimum this close to its goal, so with a jerk of at most ~0.05 m/s^3 against it; task -40-)
SNAP = 2.0           # m/s^4: largest change of the output's jerk (C2; jerk 0 -> 1.0 m/s^3 in 0.5 s)
SNAP_LATE = 8.0      # m/s^4: the same while the ruling target is late (jerk 0 -> 1.5 m/s^3 in 0.19 s: late braking is not
                     # held back by the smoothing; review round 1, M1)


class KdSource:
  none = 0
  roundabout = 1
  mapCurve = 2
  modelCurve = 3   # curve speed from the driving model's path (model_curve_speed.py)


@dataclass
class Target:
  v: float             # m/s, speed to reach at the point
  d: float             # m, distance to the point along the road (<= 0: at or past it)
  source: int          # KdSource
  key: tuple = ()      # identity across cycles (activation / late latch)
  a_cap: float = A_COMF  # m/s^2, strongest normal braking for this target (map curve not confirmed by the model: 0.5)
  hold: bool = False   # past the point and still to be held (roundabout ring)
  a_plan: float = A_PLAN  # m/s^2, braking starts when this much is needed (roundabout: later and firmer, owner 18 Dec 16:09)
  j_in: float = J_IN      # m/s^3, towards more braking
  j_fin: float = J_FIN    # m/s^3, planned fade of the deceleration to zero at the point
  a_ff: float = 0.0       # m/s^2, feed-forward of the speed law where v itself rises (roundabout ring: 16 -> 20 km/h)
  d_hold: float = 0.0     # m: within this distance before the point the speed law holds the car at most at v even where no
                          # braking was needed (roundabout: a car already slower is not accelerated past v towards the line)


def predict(v: float, in_flight, dt: float) -> tuple[float, float]:
  """speed and distance travelled once the commands already sent (oldest first) have acted"""
  dd = 0.0
  for a in in_flight:
    v = max(0.0, v + a * dt)
    dd += v * dt
  return v, dd


def required_decel(v: float, v_t: float, d_eff: float) -> float:
  """constant deceleration that brings v to v_t over d_eff (positive = braking)"""
  return (v * v - v_t * v_t) / (2.0 * max(d_eff, D_NEAR))


def fade_distance(a: float, v: float, v_t: float, j: float = J_FIN) -> float:
  """distance of the profile 'hold deceleration a from v, then fade it to zero at jerk j, reaching v_t as it ends'
  (valid for a <= sqrt(2 j (v - v_t)), where the fade alone covers the whole speed drop)"""
  t_f = a / j
  v_1 = v_t + 0.5 * a * t_f                       # speed where the fade begins
  return (v * v - v_1 * v_1) / (2.0 * a) + v_t * t_f + a * t_f * t_f / 6.0


def required_decel_fade(v: float, v_t: float, d_eff: float, j_fin: float = J_FIN) -> float:
  """deceleration of the S-shaped profile (hold, then fade at J_FIN to zero at v_t) that ends exactly at d_eff; where even a
  fade alone from v is longer than d_eff: the larger of the fade-alone deceleration (continuous with the fade) and the
  constant-deceleration need. Never less than the constant need. The caller caps it (A_COMF, A_LATE only when late)."""
  if v <= v_t:
    return 0.0
  d = max(d_eff, D_FADE_MIN)
  a_hi = math.sqrt(2.0 * j_fin * (v - v_t))      # the fade alone takes all of the speed drop
  if fade_distance(a_hi, v, v_t, j_fin) > d:
    return max(a_hi, required_decel(v, v_t, d_eff))
  lo, hi = 1e-4, a_hi                             # fade_distance falls as a rises: bisection
  for _ in range(40):
    mid = 0.5 * (lo + hi)
    if fade_distance(mid, v, v_t, j_fin) > d:
      lo = mid
    else:
      hi = mid
  return hi


def speed_law(t: Target, v_pred: float) -> float:
  floor = A_LATE if t.a_cap >= A_COMF else t.a_cap
  upper = A_HOLD_MAX + (A_HOLD_LOW - A_HOLD_MAX) * max(0.0, 1.0 - v_pred / max(t.v, 0.1))
  return min(max(K_HOLD * (t.v - v_pred) + t.a_ff, -floor), upper)


class TargetState:
  __slots__ = ("active", "late", "a_req", "a_const")

  def __init__(self):
    self.active, self.late, self.a_req, self.a_const = False, False, 0.0, 0.0


def evaluate(t: Target, st: TargetState, v_pred: float, d_travel: float, a_now: float) -> tuple[float, float, float, str]:
  """-> (accel wanted (negative = braking), a_req, d_eff, branch) for one target; updates its latch"""
  d = t.d - d_travel
  goal = min(max(st.a_req, min(t.a_plan, t.a_cap)), t.a_cap)
  # a_now > 0 (accelerating) makes the ramp longer; the snap limit adds t.j_in / SNAP (S-shaped ramp, same mean)
  ramp_left = max(0.0, goal + a_now) / t.j_in + t.j_in / SNAP
  d_eff = d - v_pred * ramp_left / 2.0
  if t.hold or v_pred <= t.v:
    st.a_req = max(0.0, -speed_law(t, v_pred))
    return speed_law(t, v_pred), st.a_req, d_eff, "hold"
  a_req = required_decel_fade(v_pred, t.v, d_eff, t.j_fin)
  st.a_req = a_req
  if d_eff <= D_NEAR:
    # last metres: the planned fade goes on (no step at its end), at least the speed law; the late latch is not changed
    # here (no late switch at the line)
    cap = A_LATE if st.late else t.a_cap
    return min(speed_law(t, v_pred), -min(a_req, cap)), a_req, d_eff, "hold"
  if t.a_cap >= A_COMF:
    # late is judged on the constant-deceleration need, as before the S-curve: the softer finish alone never makes a target
    # late (review round 1, S1); when not late the S-curve need is capped at the normal cap (then the finish is sharper)
    goal_c = min(max(st.a_const, min(t.a_plan, t.a_cap)), t.a_cap)     # the old rule's own ramp-in and need
    a_const = required_decel(v_pred, t.v, d - v_pred * (max(0.0, goal_c + a_now) / t.j_in + t.j_in / SNAP) / 2.0)
    st.a_const = a_const
    if a_const > A_COMF:
      st.late = True
    elif a_const < A_COMF - LATE_HYST:
      st.late = False
  cap = A_LATE if st.late else t.a_cap
  return -min(a_req, cap), a_req, d_eff, "plan"


class KnownDistanceBrake:
  def __init__(self, t_delay: float, dt: float):
    self.t_delay = t_delay
    self.dt = dt
    self.n_delay = max(1, int(round(t_delay / dt)))
    self.in_flight = deque([0.0] * self.n_delay, maxlen=self.n_delay)
    self.states: dict[tuple, TargetState] = {}
    self.a_prev_last = None    # the planner's output of the cycle before (its jerk at switch-on)
    self.reset()

  def reset(self):
    self.active = False        # a target is being followed (braking or holding)
    self.releasing = False     # targets ended, output ramps back up
    self.a_out = 0.0
    self.j_out = 0.0           # jerk of the output (C2 follower state)
    self.states = {}
    self._log(None, None, "off")

  def _log(self, best, second, branch):
    self.branch = branch
    self.source = best[4].source if best else 0
    self.v_target = best[4].v if best else 0.0
    self.distance = best[4].d if best else 0.0
    self.distance_eff = best[2] if best else 0.0
    self.a_required = best[1] if best else 0.0
    self.a_want = best[0] if best else 0.0
    self.late = self.states[best[4].key].late if best and best[4].key in self.states else False
    self.a_cap = (A_LATE if self.late else best[4].a_cap) if best else 0.0
    self.runner_up_source = second[4].source if second else 0
    self.runner_up_a = second[0] if second else 0.0

  @property
  def has_candidate(self) -> bool:
    return self.active or self.releasing

  def update(self, targets: list[Target], v_ego: float, a_prev: float, others_min: float, engaged: bool) -> None:
    """targets: current targets (all sources); a_prev: the planner's output of the last cycle (sent to the car; start
    value of the ramp); others_min: the lowest of the planner's other candidates this cycle (jerk-limited hand-over)."""
    self.in_flight.append(a_prev if engaged else 0.0)
    j_prev = (a_prev - self.a_prev_last) / self.dt if self.a_prev_last is not None else 0.0
    self.a_prev_last = a_prev
    self.others_min = others_min
    if not engaged:
      self.reset()
      return

    v_pred, d_travel = predict(v_ego, self.in_flight, self.dt)
    a_now = self.a_out if self.has_candidate else a_prev
    seen = set()
    cands = []
    for t in targets:
      st = self.states.setdefault(t.key, TargetState())
      seen.add(t.key)
      a, a_req, d_eff, branch = evaluate(t, st, v_pred, d_travel, a_now)
      if not st.active:
        st.active = t.hold or t.d - d_travel <= 0.0 or (branch == "plan" and a_req >= min(t.a_plan, t.a_cap)) or \
          (branch == "hold" and t.d - d_travel <= t.d_hold)
      if st.active:
        cands.append((a, a_req, d_eff, branch, t))
    for k in [k for k in self.states if k not in seen]:
      del self.states[k]

    if cands:
      cands.sort(key=lambda c: c[0])
      best = cands[0]
      if not self.has_candidate:
        # start from the planner's last output (no step in the min()), but never from braking stronger than the rule wants
        # itself: a lead's hard braking at switch-on is not inherited and held after the lead is gone (review round 2, B1)
        self.a_out = max(a_prev, best[0])
        # C2: continue with the plan's own jerk where the output starts from it (no step in jerk either)
        self.j_out = min(max(j_prev, -J_LATE), J_OUT) if self.a_out == a_prev else 0.0
      self.active, self.releasing = True, False
      j_down = J_LATE if self.states[best[4].key].late else best[4].j_in
      # towards release at most the fade's jerk while the ruling target is still ahead: the car's own response is quicker than
      # the plan (the predicted speed reaches v_t before the planned fade ends), so the fade is held to its jerk (bench, 17 Dec)
      j_up = best[4].j_fin if (not best[4].hold and best[4].d > 0.0) else J_OUT
      st = self.states[best[4].key]
      # never more braking than the ruling target's fixed cap: the late cap, the speed law's floor in the hold branch, else its
      # own cap (a fixed value, not the want: review round 1, S1)
      t = best[4]
      cap = A_LATE if (st.late or (best[3] == "hold" and t.a_cap >= A_COMF)) else t.a_cap
      self._follow(best[0], j_down, j_up, -cap, SNAP_LATE if st.late else SNAP)
      self._log(best, cands[1] if len(cands) > 1 else None, best[3])
      return

    # no target: release with limited jerk, then hand over to the other candidates
    if self.has_candidate:
      self.active, self.releasing = False, True
      self._follow(max(others_min, self.a_out) + RELEASE_EPS, J_LATE, J_OUT)
      if self.a_out >= others_min + RELEASE_DONE:
        self.releasing = False
        self.a_out, self.j_out = 0.0, 0.0
        self._log(None, None, "off")
      else:
        self._log(None, None, "release")

  def _follow(self, a_goal: float, j_down: float, j_up: float, a_floor: float = -A_LATE, snap: float = SNAP) -> None:
    """move the output towards a_goal with its jerk within [-j_down, j_up] and the jerk changing at most SNAP per second
    (C2). The jerk wanted is the one from which this cycle's step plus a fade at SNAP (in steps of SNAP * dt) ends exactly at
    a_goal: j * dt / 2 + j^2 / (2 SNAP) = |a_goal - a|, so it does not pass a still goal. Where the goal moves back towards
    the output faster than the snap limit lets the jerk turn, the output passes it by at most j^2 / (2 SNAP) (0.25 m/s^2 at
    1 m/s^3) rather than stepping its jerk."""
    dt = self.dt

    def j_stop(gap: float) -> float:      # largest jerk from which a fade at SNAP stops within `gap` (>= 0)
      return snap * (math.sqrt(dt * dt / 4.0 + 2.0 * gap / snap) - dt / 2.0)

    e = a_goal - self.a_out
    j_want = math.copysign(j_stop(abs(e)), e)
    # the floor (cap) is approached the same way, so the output rounds into it instead of being stopped there; at or below
    # it (the late latch just ended) the output does not brake further and is never lifted by the floor
    j_want = max(j_want, -j_stop(self.a_out - a_floor) if self.a_out > a_floor else 0.0)
    j_want = min(max(j_want, -j_down), j_up)
    self.j_out = min(max(j_want, self.j_out - snap * dt), self.j_out + snap * dt)
    self.a_out = max(self.a_out + self.j_out * dt, min(a_floor, self.a_out))   # rounding only
