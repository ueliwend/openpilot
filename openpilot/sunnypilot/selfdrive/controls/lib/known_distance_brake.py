"""
Braking rule for speed targets at a known distance (Inster option 2A).

A target asks: be at most v_t at the point d metres ahead. The rule predicts where the car will be once the commands
already sent have acted (the car's actuator delay), counts the remaining jerk-limited ramp-in as lost distance, and
starts braking once the deceleration needed reaches A_PLAN; then it follows that need, up to A_COMF, and up to A_LATE
when even A_COMF does not suffice (late). The need is that of an S-shaped speed curve (owner 17 Dec 20:56): deceleration
ramps in (J_IN), holds, and fades to zero at J_FIN exactly as v_t is reached at the point, so braking ends without a step;
it is capped at the normal cap, and "late" is judged on the constant-deceleration need as before, so where the point is too
near for the fade the finish is sharper instead of the braking stronger. In the last
metres and past the point (roundabout ring) one continuous speed law holds v_t. Each target has its own activation, cap and late latch; the rule's candidate is the lowest of their commands,
rate-limited (jerk) once. It is one candidate of the planner's min(): it can only ever add braking.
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
A_HOLD_MAX = 0.5     # m/s^2: the speed law never asks for more than this
D_NEAR = 5.0         # m: last metres: no late switch, at least the speed law; floor of the constant-deceleration need
D_FADE_MIN = 0.5     # m: floor of the distance in the fade need (the fade runs on in the last metres)
RELEASE_EPS = 0.05   # m/s^2: released once the output is this far above the planner's other minimum


class KdSource:
  none = 0
  roundabout = 1
  mapCurve = 2


@dataclass
class Target:
  v: float             # m/s, speed to reach at the point
  d: float             # m, distance to the point along the road (<= 0: at or past it)
  source: int          # KdSource
  key: tuple = ()      # identity across cycles (activation / late latch)
  a_cap: float = A_COMF  # m/s^2, strongest normal braking for this target (map curve not confirmed by the model: 0.5)
  hold: bool = False   # past the point and still to be held (roundabout ring)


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


def required_decel_fade(v: float, v_t: float, d_eff: float) -> float:
  """deceleration of the S-shaped profile (hold, then fade at J_FIN to zero at v_t) that ends exactly at d_eff; where even a
  fade alone from v is longer than d_eff: the larger of the fade-alone deceleration (continuous with the fade) and the
  constant-deceleration need. Never less than the constant need. The caller caps it (A_COMF, A_LATE only when late)."""
  if v <= v_t:
    return 0.0
  d = max(d_eff, D_FADE_MIN)
  a_hi = math.sqrt(2.0 * J_FIN * (v - v_t))      # the fade alone takes all of the speed drop
  if fade_distance(a_hi, v, v_t) > d:
    return max(a_hi, required_decel(v, v_t, d_eff))
  lo, hi = 1e-4, a_hi                             # fade_distance falls as a rises: bisection
  for _ in range(40):
    mid = 0.5 * (lo + hi)
    if fade_distance(mid, v, v_t) > d:
      lo = mid
    else:
      hi = mid
  return hi


def speed_law(t: Target, v_pred: float) -> float:
  floor = A_LATE if t.a_cap >= A_COMF else t.a_cap
  return min(max(K_HOLD * (t.v - v_pred), -floor), A_HOLD_MAX)


class TargetState:
  __slots__ = ("active", "late", "a_req", "a_const")

  def __init__(self):
    self.active, self.late, self.a_req, self.a_const = False, False, 0.0, 0.0


def evaluate(t: Target, st: TargetState, v_pred: float, d_travel: float, a_now: float) -> tuple[float, float, float, str]:
  """-> (accel wanted (negative = braking), a_req, d_eff, branch) for one target; updates its latch"""
  d = t.d - d_travel
  goal = min(max(st.a_req, min(A_PLAN, t.a_cap)), t.a_cap)
  ramp_left = max(0.0, goal + a_now) / J_IN          # a_now > 0 (accelerating) makes the ramp longer
  d_eff = d - v_pred * ramp_left / 2.0
  if t.hold or v_pred <= t.v:
    st.a_req = max(0.0, -speed_law(t, v_pred))
    return speed_law(t, v_pred), st.a_req, d_eff, "hold"
  a_req = required_decel_fade(v_pred, t.v, d_eff)
  st.a_req = a_req
  if d_eff <= D_NEAR:
    # last metres: the planned fade goes on (no step at its end), at least the speed law; the late latch is not changed
    # here (no late switch at the line)
    cap = A_LATE if st.late else t.a_cap
    return min(speed_law(t, v_pred), -min(a_req, cap)), a_req, d_eff, "hold"
  if t.a_cap >= A_COMF:
    # late is judged on the constant-deceleration need, as before the S-curve: the softer finish alone never makes a target
    # late (review round 1, S1); when not late the S-curve need is capped at the normal cap (then the finish is sharper)
    goal_c = min(max(st.a_const, min(A_PLAN, t.a_cap)), t.a_cap)       # the old rule's own ramp-in and need
    a_const = required_decel(v_pred, t.v, d - v_pred * max(0.0, goal_c + a_now) / J_IN / 2.0)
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
    self.reset()

  def reset(self):
    self.active = False        # a target is being followed (braking or holding)
    self.releasing = False     # targets ended, output ramps back up
    self.a_out = 0.0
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
        st.active = t.hold or t.d - d_travel <= 0.0 or (branch == "plan" and a_req >= min(A_PLAN, t.a_cap))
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
      self.active, self.releasing = True, False
      j_down = J_LATE if self.states[best[4].key].late else J_IN
      # towards release at most J_FIN while the ruling target is still ahead: the car's own response is quicker than the plan
      # (the predicted speed reaches v_t before the planned fade ends), so the fade is held to its jerk here (bench, 17 Dec)
      j_up = J_FIN if (not best[4].hold and best[4].d > 0.0) else J_OUT
      self.a_out = min(max(best[0], self.a_out - j_down * self.dt), self.a_out + j_up * self.dt)
      self._log(best, cands[1] if len(cands) > 1 else None, best[3])
      return

    # no target: release with limited jerk, then hand over to the other candidates
    if self.has_candidate:
      self.active, self.releasing = False, True
      self.a_out = self.a_out + J_OUT * self.dt
      if self.a_out >= others_min + RELEASE_EPS:
        self.releasing = False
        self.a_out = 0.0
        self._log(None, None, "off")
      else:
        self._log(None, None, "release")
