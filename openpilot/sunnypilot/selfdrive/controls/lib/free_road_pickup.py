"""
Free-road pick-up (Inster option 4A-M, owner 21 Dec 2026 10:10; design and bench: inster-dev results/2026-12-18_free_road_accel and
results/2026-12-21_free_road_pickup_build). Offline build, not validated on the car.

When the road ahead is free, the driving model's term of the planner (its request + Acceleration Boost) is lifted smoothly toward a
pick-up profile toward the target speed:
  a_p   = softmin(a_max(v), K_FIN * (v_target - v))     exponential finish into the target speed, no overshoot
  a_max = A_ROLL at the slowest rolling speed V_ROLL, rising as a smootherstep in speed (C2) to A_MAX at V_FULL (35 km/h), then
          flat A_MAX (1.2 m/s^2) up to 160 km/h and beyond (openpilot's set speed ends at 145 km/h), capped smoothly by what the
          car can deliver (a_power: binds from about 100 km/h)
  extra = w * c * softplus(a_p - (request + boost))      added to the model term (one candidate of the planner's min(): a lead, the
                                                          cruise term, the known-distance rule still win when lower)
  w (0..1): smootherstep of a phase that rises at up to 1/T_ON per s while every gate holds and falls at up to 1/T_OFF while one
     fails; the phase velocity is itself rate-limited, so a gate that flips mid-ramp reverses it without a jerk step (speed C2).
  c (0..1): the model's consent, smootherstep of its (smoothed) request over [-0.5, -0.1] m/s^2; 0 when the model says stop.
  Removal limit (owner 22 Dec 2026 00:06, RESULT warning 5 of the build): when c falls (the model starts braking, or says stop) the
     lift is not dropped at once but removed at most R_DROP faster than the model's own term falls, and that removal rate builds up
     and fades at up to S_DROP (no jerk step; it lands on the unlimited lift with matching rate). The lift gives way freely when the
     model's own term rises, and it never exceeds the unlimited lift's earlier value: it only delays the removal, by about 0.25 s
     for a full 1.2 m/s^2 lift (removed in ~0.55 s instead of ~0.3 s; shouldStop: instead of one cycle).
Gates (all; binary, they only move w; together they must hold T_DWELL = 1 s before the ramp starts, any one closes it at once):
  setting on, openpilot longitudinal engaged, no gas; speed >= V_ROLL (stays open down to V_ROLL_OFF); target speed > speed + 1.0
  m/s (stays open down to + 0.3); no target of the known-distance rule (mapped roundabout / map curve) in the last cycle;
  no radar lead and the camera's lead probability < 0.5 for LEAD_CLEAR_S; the model's brake-press probability (4 s) < 0.1;
  the model's raw request >= -0.3 m/s^2 and no shouldStop; its planned speed at 6 s >= speed - 1 m/s; lateral acceleration ahead
  at the target speed < 1.0 m/s^2 (the model's path up to 8 s);
  map (MapAhead): a usable GPS position within the last ODO_MAX m, both lists loaded, and the car on no mapped roundabout approach
  line (up to 800 m before the ring, any direction match within the matcher's tolerances) and within no mapped motorway exit's
  600 m window. Without a position or a list the map gate is closed (no lift: today's behaviour). The lists cover Switzerland and
  Austria: elsewhere they find nothing and only the model-side gates act.
Traffic lights, stop / give-way junctions and pedestrian crossings are not in any list: below 35 km/h only the model-side gates and
the lead gate see them.
"""
import math

import numpy as np

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL

V_ROLL = 1.0                 # m/s (3.6 km/h): slowest rolling speed of the profile (Acceleration Boost's own start, above
                             # openpilot's starting / stopping speeds); below it the pick-up does not act
V_ROLL_OFF = 0.5             # m/s: once open, the speed band stays open down to here
V_FULL = 35.0 * CV.KPH_TO_MS # the profile reaches A_MAX here
A_ROLL = 0.4                 # m/s^2 at V_ROLL (owner 21 Dec 10:10: "0.4 at slowest rolling speed")
A_MAX = 1.2                  # m/s^2 from 35 km/h (owner: "keep the 1.2 up to the max speed? so up to 160")
K_FIN = 0.35                 # 1/s: finish toward the target speed (time constant ~2.9 s)
LEAD_CLEAR_S = 5.0
T_ON, T_OFF = 3.0, 1.5       # s: onset / release of w
T_DWELL = 1.0                # s: every gate must hold this long before the ramp starts (review round 1: on his logged windows the raw
                             # gate opened 6.4 times a minute in town, mostly single frames; with 1 s 0.5 a minute, LOG + CALC)
P_ACC_S = 0.5                # the phase velocity reaches -1/T_OFF from 0 within this share of T_OFF
LAT_MAX = 1.0                # m/s^2
BRAKE_PROB_MAX = 0.1
REQ_GATE = -0.3              # m/s^2
CONSENT = (-0.5, -0.1)       # m/s^2
LEAD_PROB = 0.5
T_PLAN = 6.0                 # s: the model's planned speed checked here
R_DROP = 2.5                 # m/s^3: the lift falls at most this much faster than the model's own term (jerk fix, owner 22 Dec)
S_DROP = 20.0                # m/s^4: how fast that removal rate builds up and fades (1 m/s^3 per 0.05 s cycle)
V_SET_ON, V_SET_OFF = 1.0, 0.3   # m/s: the target-speed gate opens with the target this far above the speed and closes this close to it
                                 # (review round 1: hysteresis, so a speed sagging just under the set speed does not flip the gate)
# What the car can deliver (twin's note 21 Dec 10:15; review round 1): the profile is capped smoothly by a conservative traction-power
# curve of the 71 kW Inster (the smaller motor; with 84.5 kW the cap is only more conservative): a = ETA * P / (M v) - (CDA v^2 + F_ROLL) / M.
# It binds from about 100 km/h (1.18 there, 0.86 at 120, 0.47 at 145 km/h), so the command never asks for more than the car can give
# (no wind-up of the plan ahead of the car at the end of a pick-up). CALC, not measured: his own accelerations above 100 km/h are not
# in the logs.
P_MOTOR = 71.1e3             # W
ETA = 0.9
M_CAR = 1450.0               # kg, with driver
CDA = 0.46                   # N / (m/s)^2 = 0.5 * rho * Cd * A (Cd ~0.31, A ~2.45 m^2)
F_ROLL = 0.011 * M_CAR * 9.81

T_IDXS = [10.0 * (i / 32) ** 2 for i in range(33)]

# gate bits (logged as longitudinalPlanSP.freeRoadPickup.closedGates: set = closed)
G_OFF, G_ENGAGED, G_GAS, G_SPEED, G_TARGET, G_LEAD, G_BRAKE, G_REQUEST, G_PLAN, G_CURVE, G_MAP, G_STOP, G_KNOWN = \
  (1 << i for i in range(13))


def smootherstep(x: float) -> float:
  x = min(max(x, 0.0), 1.0)
  return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def softplus(x: float, k: float = 10.0) -> float:
  return float(np.logaddexp(0.0, k * x) / k)


def softmin(a: float, b: float, k: float = 8.0) -> float:
  return float(-np.logaddexp(-k * a, -k * b) / k)


def a_max_profile(v: float) -> float:
  """the owner's profile: A_ROLL at V_ROLL (and below), smootherstep in speed to A_MAX at V_FULL, flat beyond"""
  return A_ROLL + (A_MAX - A_ROLL) * smootherstep((v - V_ROLL) / (V_FULL - V_ROLL))


def a_power(v: float) -> float:
  """what the car can deliver at speed v (conservative traction-power curve, CALC)"""
  v = max(v, 1.0)
  return ETA * P_MOTOR / (M_CAR * v) - (CDA * v * v + F_ROLL) / M_CAR


def a_ceiling(v: float) -> float:
  """the profile capped smoothly by what the car can deliver (softmin: C-infinity; equals the profile within 0.01 below ~90 km/h)"""
  return softmin(a_max_profile(v), a_power(v), k=20.0)


class MapAhead:
  """roundabout approach lines and motorway exits ahead, from the lists on the device, at each usable GPS fix; carried by wheel
  speed up to ODO_MAX m. clear = known and nothing mapped ahead."""
  ODO_MAX = 200.0            # m without a usable fix: the map is no longer known
  LAT_TOL = 8.0              # m, as the roundabout matcher (roundabout.LAT_TOL)
  HEAD_TOL = 30.0            # deg, as the roundabout matcher (roundabout.HEAD_TOL)
  V_MIN_HEADING = 3.0        # m/s: below this the GPS bearing is not used (any direction matches a roundabout line)

  def __init__(self):
    self.odo = math.inf
    self.roundabout = False
    self.exit = False
    self.lists = False

  @property
  def known(self) -> bool:
    return self.lists and self.odo <= self.ODO_MAX

  @property
  def clear(self) -> bool:
    return self.known and not (self.roundabout or self.exit)

  def update(self, rb_list, exits, gps, usable_new_fix: bool, v_ego: float, dt: float = DT_MDL) -> bool:
    self.odo += max(0.0, v_ego) * dt
    self.lists = bool(rb_list is not None and rb_list.loaded and exits is not None and exits.ok)
    if usable_new_fix and self.lists:
      lat, lon = float(gps.latitude), float(gps.longitude)
      brg = float(gps.bearingDeg) if v_ego >= self.V_MIN_HEADING else None
      self.roundabout = len(rb_list.candidates(lat, lon, brg, self.LAT_TOL, self.HEAD_TOL)) > 0
      if brg is None:
        self.exit = False          # a motorway exit is not approached below 11 km/h
      else:
        left, right = exits.ahead(lat, lon, brg)
        self.exit = left >= 0.0 or right >= 0.0
      self.odo = 0.0
    return self.clear


class FreeRoadPickup:
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.map = MapAhead()
    self.reset()

  def reset(self):
    self.phase = self.pdot = self.w = self.extra = 0.0
    self.clear_t = 0.0
    self.held_t = 0.0
    self.open = False
    self.band = False
    self.target_ok = False
    self.closed = G_OFF
    self.a_max = self.a_p = self.consent = 0.0
    self.raw = self.lift_v = 0.0
    self.a_e2e_prev = None

  def limit_removal(self, raw: float, a_e2e: float) -> float:
    """-> the lift to add: raw (the unlimited lift) while it does not fall faster than the removal limit allows, else a lift that
    falls from its last value at up to R_DROP beyond the model term's own rise, with that rate changing at up to S_DROP and easing
    onto raw (time-optimal approach) so it lands with raw's rate: no jerk step, never above the last value while limiting."""
    rise = 0.0 if self.a_e2e_prev is None else max(a_e2e - self.a_e2e_prev, 0.0)   # the model's own rise: the lift gives way freely
    self.a_e2e_prev = a_e2e
    base = self.extra - rise
    v_raw = min((raw - self.raw + rise) / self.dt, 0.0)
    self.raw = raw
    if raw < base:
      target = max(v_raw - math.sqrt(2.0 * S_DROP * (base - raw)), -R_DROP)
      dv = S_DROP * self.dt
      self.lift_v = max(self.lift_v + min(max(target - self.lift_v, -dv), dv), -R_DROP)
      lift = base + self.lift_v * self.dt
      if lift > raw:
        return lift
    self.lift_v = max(v_raw, -R_DROP)
    return raw

  def update(self, sm, enabled: bool, engaged: bool, a_model: float, a_e2e: float, v_target: float, map_clear: bool,
             known_target: bool = False) -> float:
    """-> the model term with the pick-up's lift (a_e2e unchanged while w == 0 and a limited removal has run out).
    a_model: the model's request as the planner received it; a_e2e: the model term after Acceleration Boost; known_target: the
    known-distance rule had a target last cycle (mapped roundabout or map curve ahead: no lift toward it)."""
    if not engaged:
      self.reset()
      self.closed = G_ENGAGED
      return a_e2e
    md = sm['modelV2']
    cs = sm['carState']
    v = float(cs.vEgo)
    rs = sm['radarState']
    lead = bool(rs.leadOne.present) or (len(md.leadsV3) > 0 and md.leadsV3[0].prob > LEAD_PROB)
    self.clear_t = 0.0 if lead else min(self.clear_t + self.dt, LEAD_CLEAR_S)

    probs = md.meta.disengagePredictions.brakePressProbs
    bp = float(probs[1]) if len(probs) >= 2 else 1.0
    vx = md.velocity.x
    plan_ok, lat = False, math.inf
    if len(vx) == len(T_IDXS):
      vx = list(vx)
      plan_ok = float(np.interp(T_PLAN, T_IDXS, vx)) >= v - 1.0
      wz = md.orientationRate.z
      if len(wz) == len(T_IDXS):
        vt2 = max(v_target, v) ** 2
        lat = max(abs(wz[i]) / max(vx[i], 1.0) * vt2 for i in range(len(T_IDXS)) if T_IDXS[i] <= 8.0)
    self.band = v >= (V_ROLL_OFF if self.band else V_ROLL)

    closed = 0
    closed |= 0 if enabled else G_OFF
    closed |= G_GAS if (cs.gasPressed or sm['carControl'].cruiseControl.override) else 0
    closed |= 0 if self.band else G_SPEED
    closed |= 0 if v_target > v + (V_SET_OFF if self.target_ok else V_SET_ON) else G_TARGET
    self.target_ok = not closed & G_TARGET
    closed |= 0 if self.clear_t >= LEAD_CLEAR_S else G_LEAD
    closed |= 0 if bp < BRAKE_PROB_MAX else G_BRAKE
    closed |= 0 if a_model >= REQ_GATE else G_REQUEST
    closed |= G_STOP if md.action.shouldStop else 0
    closed |= 0 if plan_ok else G_PLAN
    closed |= 0 if lat < LAT_MAX else G_CURVE
    closed |= 0 if map_clear else G_MAP
    closed |= G_KNOWN if known_target else 0
    self.closed = closed
    self.held_t = min(self.held_t + self.dt, T_DWELL) if closed == 0 else 0.0
    self.open = closed == 0 and self.held_t >= T_DWELL

    target = 1.0 / T_ON if self.open else -1.0 / T_OFF
    dp = self.dt / (T_OFF * P_ACC_S)
    self.pdot += float(np.clip(target - self.pdot, -dp, dp))
    self.phase += self.pdot * self.dt
    if self.phase <= 0.0 or self.phase >= 1.0:
      self.phase = min(max(self.phase, 0.0), 1.0)
      self.pdot = 0.0
    self.w = smootherstep(self.phase)
    raw = 0.0
    if self.w > 0.0:
      self.a_max = a_ceiling(v)
      self.a_p = softmin(self.a_max, K_FIN * (v_target - v))
      self.consent = 0.0 if md.action.shouldStop else smootherstep((a_model - CONSENT[0]) / (CONSENT[1] - CONSENT[0]))
      raw = self.w * self.consent * softplus(self.a_p - a_e2e)
    self.extra = self.limit_removal(raw, a_e2e)
    return a_e2e + self.extra if self.extra > 0.0 else a_e2e
