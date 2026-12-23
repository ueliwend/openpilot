"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import math

from openpilot.cereal import messaging, custom
from opendbc.car import structs
from openpilot.common.constants import CV
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.sunnypilot.selfdrive.controls.lib.accel_boost import AccelBoostSP
from openpilot.sunnypilot.selfdrive.controls.lib.e2e_alerts_helper import E2EAlertsHelper
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.smart_cruise_control import SmartCruiseControl
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_assist import SpeedLimitAssist
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_resolver import SpeedLimitResolver
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP
from openpilot.sunnypilot.models.helpers import get_active_bundle
from openpilot.sunnypilot.selfdrive.controls.lib.known_distance_brake import KnownDistanceBrake, Target, KdSource, A_COMF
from openpilot.sunnypilot.selfdrive.controls.lib.roundabout import RoundaboutSlowdown, R_EARTH, fix_usable, position_age, \
  D_STEP as RB_D_STEP, K_CORR as RB_K_CORR, ODO_MAX as RB_ODO_MAX, LOAD_BUDGET as RB_LOAD_BUDGET
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V as SCC_MIN_V
from openpilot.sunnypilot.selfdrive.controls.lib.free_road_pickup import FreeRoadPickup
from openpilot.sunnypilot.mapd.motorway_exits import MotorwayExits
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.map_controller import distance_to_point, TO_RADIANS, \
  TARGET_OFFSET
from openpilot.sunnypilot.selfdrive.controls.lib.model_curve_speed import ModelCurveSpeed
from openpilot.sunnypilot.selfdrive.controls.lib.inster_guard import AddOnGuards
from openpilot.common.swaglog import cloudlog

# Curves from the driving model's path (Inster O5, results/2026-12-20_curves): a curve speed per radius (model_curve_speed.py) and
# the known-distance braking rule replace SCC Vision's curve target (which went through the cruise term at most 0.5 m/s^2)
MODEL_CURVE_SPEED = True

EventNameSP = custom.OnroadEventSP.EventName

# add-ons of this class under fault containment (task -1295-; inster_guard.py): name published in longitudinalPlanSP.addOnsOff
G_SCC = "smartCruiseControl"
G_SLA = "speedLimitAssist"   # the speed-limit resolver and Speed Limit Assist (also its buttons, plannerd.py)
G_E2E_ALERTS = "e2eAlerts"

# Map curves (DESIGN.md §3.3): today's gentle strength unless the driving model's own path shows the same curve
A_MAP_UNCONFIRMED = 0.5   # m/s^2, = A_CRUISE_MIN: what a map curve got before this change
TARGET_LAT_ACCEL_MAPD = 2.0  # m/s^2: mapd's v = sqrt(2.0 / curvature) (mapd v1.12.0 math.go:17), so kappa_map = 2.0 / v^2
CONFIRM_RATIO = 0.5       # the model's curvature near the point must reach this share of mapd's
CONFIRM_WINDOW = 20.0     # m: around the point's distance, along the model's path
MAP_NEAREST_MAX = 50.0    # m: mapd's path (polyline) must be this close, else its list is not for this road

LongitudinalPlanSource = custom.LongitudinalPlanSP.LongitudinalPlanSource
VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.VisionState


class LongitudinalPlannerSP:
  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP, mpc):
    if not hasattr(self, "guards"):   # LongitudinalPlanner sets it first (shared with its own add-ons and the MPC's)
      self.guards = AddOnGuards("plannerd")
    if not hasattr(self, "plan_faults"):
      self.plan_faults = 0
    self.events_sp = EventsSP()
    self.resolver = SpeedLimitResolver()
    self.scc = SmartCruiseControl()
    self.resolver = SpeedLimitResolver()
    self.sla = SpeedLimitAssist(CP, CP_SP)
    self.generation = int(model_bundle.generation) if (model_bundle := get_active_bundle()) else None
    self.source = LongitudinalPlanSource.cruise
    self.e2e_alerts_helper = E2EAlertsHelper()
    self.accel_boost_sp = AccelBoostSP()
    self.openpilot_longitudinal = CP.openpilotLongitudinalControl

    self.output_v_target = 0.
    self.output_a_target = 0.

    # Known-distance braking (2A) and roundabout slowdown (1A)
    self.params_sp = Params()
    self.kd = KnownDistanceBrake(CP.longitudinalActuatorDelay, DT_MDL)
    self.roundabout = RoundaboutSlowdown(DT_MDL)
    self.roundabout_enabled = self.params_sp.get_bool("RoundaboutSlowdown")
    self.gps_service = get_gps_location_service(self.params_sp)
    self.kd_frame = 0
    self.kd_output = None
    self.gps_new_fix = False
    self.map_points = {}      # key -> [v_target, distance to the point along mapd's path, confirmed]
    self.map_passed = set()   # keys of points the car has passed
    self.map_odo_no_fix = 0.0  # m driven since the last usable fix (review round 3, R3-S2)
    self.map_curve_v = 0.
    self.map_curve_d = 0.
    self.map_curve_kmodel = 0.
    self.map_curve_confirmed = False
    self.model_curve = ModelCurveSpeed()

    # Free-road pick-up (Inster 4A-M): its map gate reads the roundabout list (loaded as for the slowdown) and the exit list
    self.frp = FreeRoadPickup(DT_MDL)
    self.frp_enabled = self.params_sp.get_bool("FreeRoadPickup")
    self.frp_frame = 0
    self.motorway_exits = MotorwayExits()

  def model_curve_replaces_vision(self) -> bool:
    return MODEL_CURVE_SPEED and self.openpilot_longitudinal

  def model_curve_acting(self) -> bool:
    """the known-distance rule follows a model-curve target this cycle (braking or holding the curve speed)"""
    # (off after a fault of the rule: its state is frozen at the fault, so the screen mark must not keep showing it; task -1295-)
    return bool(self.guards.ok("knownDistance") and self.kd.active and self.kd.source == KdSource.modelCurve)

  def update_targets(self, sm: messaging.SubMaster, v_ego: float, a_ego: float, v_cruise: float) -> tuple[float, float]:
    CS = sm['carState']
    v_cruise_cluster_kph = min(CS.vCruiseCluster, V_CRUISE_MAX)
    v_cruise_cluster = v_cruise_cluster_kph * CV.KPH_TO_MS

    long_enabled = sm['carControl'].enabled
    long_override = sm['carControl'].cruiseControl.override

    # Smart Cruise Control (under fault containment, task -1295-: on a fault its targets drop out for the drive)
    def scc_update():
      self.scc.update(sm, long_enabled, long_override, v_ego, a_ego, v_cruise)
      return (self.scc.vision.output_v_target, self.scc.vision.output_a_target, self.scc.map.output_v_target,
              self.scc.map.output_a_target)
    # +inf is a legitimate speed target there ("no limit": the vision controller's sqrt(A / 0)); for the speeds only NaN / -inf
    # count as faults, the accelerations must be finite (review R2, finding 3)
    scc_out = self.guards.call(G_SCC, None, scc_update, inputs=(v_ego, a_ego, v_cruise),
                               check=lambda out: all(not math.isnan(out[i]) and out[i] != -math.inf for i in (0, 2)) and
                               math.isfinite(out[1]) and math.isfinite(out[3]))

    # Speed Limit Resolver + Speed Limit Assist (one add-on for the guard: the assist reads the resolver)
    def sla_update():
      self.resolver.update(v_ego, sm)
      has_speed_limit = self.resolver.speed_limit_valid or self.resolver.speed_limit_last_valid
      self.sla.update(long_enabled, long_override, v_ego, a_ego, v_cruise_cluster, self.resolver.speed_limit,
                      self.resolver.speed_limit_final_last, has_speed_limit, self.resolver.distance, self.events_sp)
      return self.sla.output_v_target, self.sla.output_a_target
    sla_out = self.guards.call(G_SLA, None, sla_update, inputs=(v_ego, a_ego, v_cruise_cluster))

    targets = {LongitudinalPlanSource.cruise: (v_cruise, a_ego)}
    if scc_out is not None:
      targets[LongitudinalPlanSource.sccVision] = scc_out[0], scc_out[1]
      targets[LongitudinalPlanSource.sccMap] = scc_out[2], scc_out[3]
    if sla_out is not None:
      targets[LongitudinalPlanSource.speedLimitAssist] = sla_out
    if self.model_curve_replaces_vision() and LongitudinalPlanSource.sccVision in targets:
      del targets[LongitudinalPlanSource.sccVision]   # curves: model_curve_speed.py through the known-distance rule

    self.source = min(targets, key=lambda k: targets[k][0])
    self.output_v_target, self.output_a_target = targets[self.source]
    return self.output_v_target, self.output_a_target

  def _gps(self, sm: messaging.SubMaster):
    """-> (message, new fix this cycle, age in s from the message's log time)"""
    gps = sm[self.gps_service]
    # comma's longitudinal maneuver harness (selfdrive/test/longitudinal_maneuvers/plant.py) passes a plain dict of messages, without
    # SubMaster's receive bookkeeping: read that as "no fix received yet", as a SubMaster before its first GPS message
    recv_frame = getattr(sm, 'recv_frame', None)
    if recv_frame is None or recv_frame[self.gps_service] == 0:
      return gps, False, math.inf
    return gps, bool(sm.updated[self.gps_service]), max(0.0, (sm.logMonoTime['carState'] - sm.logMonoTime[self.gps_service]) * 1e-9)

  def _model_curvature_near(self, sm: messaging.SubMaster, d: float) -> float | None:
    """largest |curvature| of the driving model's own path within CONFIRM_WINDOW of distance d, or None beyond its horizon"""
    md = sm['modelV2']
    xs, rates, vels = md.position.x, md.orientationRate.z, md.velocity.x
    if len(xs) == 0 or len(rates) != len(xs) or len(vels) != len(xs) or d > xs[-1]:
      return None
    k = [abs(r) / max(v, 1.0) for x, r, v in zip(xs, rates, vels, strict=True) if abs(x - d) <= CONFIRM_WINDOW]
    return max(k) if k else 0.0

  def _map_fix(self, gps, v_ego: float, gps_age: float) -> None:
    """at a new usable fix: the car's position along mapd's path (projection on its polyline) and the points ahead of it"""
    pts = self.scc.map.target_velocities
    lat0, lon0 = gps.latitude, gps.longitude
    k = math.cos(math.radians(lat0))
    xy = [(math.radians(p["longitude"] - lon0) * k * R_EARTH, math.radians(p["latitude"] - lat0) * R_EARTH) for p in pts]
    cum = [0.0]
    for (ax, ay), (bx, by) in zip(xy, xy[1:]):
      cum.append(cum[-1] + math.hypot(bx - ax, by - ay))
    best = None                                       # (distance to the polyline, along-path position of the car)
    for i, ((ax, ay), (bx, by)) in enumerate(zip(xy, xy[1:])):
      sx, sy = bx - ax, by - ay
      seg2 = sx * sx + sy * sy
      t = 0.0 if seg2 < 1e-6 else max(0.0, min(1.0, -(ax * sx + ay * sy) / seg2))
      dist = math.hypot(ax + t * sx, ay + t * sy)
      if best is None or dist < best[0]:
        best = (dist, cum[i] + t * math.sqrt(seg2))
    if best is None or best[0] > MAP_NEAREST_MAX:
      self.map_points = {}                            # mapd's path is not this road
      return
    s_car = best[1] + max(0.0, v_ego) * position_age(gps_age)   # the car has moved on since the fix was taken
    keys = set()
    fresh = {}
    for p, sj in zip(pts, cum, strict=True):
      key = ("map", round(p["latitude"], 6), round(p["longitude"], 6))
      keys.add(key)
      ahead = sj - s_car
      if key in self.map_passed or ahead <= 0.0:
        if key in self.map_points or ahead <= 0.0:
          self.map_passed.add(key)                    # passed: never a target again while mapd lists it
        continue
      tv = max(float(p["velocity"]), SCC_MIN_V)       # today's floor of the Map target (20 km/h)
      old = self.map_points.get(key)
      if old is None:
        fresh[key] = [tv, ahead, False]
      else:                                           # soft correction, as for roundabouts (no steps)
        err = ahead - old[1]
        fresh[key] = [tv, old[1] + max(-RB_D_STEP, min(RB_D_STEP, RB_K_CORR * err)), old[2]]
    self.map_points = fresh
    self.map_passed &= keys

  def _map_curve_targets(self, sm: messaging.SubMaster, v_ego: float, gps, new_fix: bool, gps_age: float) -> list[Target]:
    """SCC Map's mapd points ahead of the car as targets at a known distance (only with the SCC Map setting on;
    DESIGN.md §3.3)"""
    m = self.scc.map
    usable = fix_usable(gps, gps_age)
    if not m.enabled or not m.target_velocities:
      self.map_points, self.map_passed = {}, set()
    elif new_fix and usable:
      self.map_odo_no_fix = 0.0
      self._map_fix(gps, v_ego, gps_age)
    else:
      step = max(0.0, v_ego) * DT_MDL
      self.map_odo_no_fix += step
      for key in list(self.map_points):
        v = self.map_points[key]
        v[1] -= step
        if v[1] <= 0.0:                               # passed (map points are not held past the point)
          del self.map_points[key]
          self.map_passed.add(key)
      if self.map_odo_no_fix > RB_ODO_MAX:            # carried by wheel speed like a roundabout target, at most this far
        self.map_points = {}

    out = []
    self.map_curve_v, self.map_curve_d, self.map_curve_kmodel, self.map_curve_confirmed = 0., 0., 0., False
    best = None
    for key, v in self.map_points.items():
      tv, ahead, confirmed = v
      if tv >= v_ego and not confirmed:
        continue
      if not confirmed:
        km = self._model_curvature_near(sm, ahead)
        if km is not None and km >= CONFIRM_RATIO * TARGET_LAT_ACCEL_MAPD / (tv * tv):
          v[2] = confirmed = True                     # latched until the point is passed (or leaves mapd's list)
      t = Target(tv, ahead - tv * TARGET_OFFSET, KdSource.mapCurve, key=key, a_cap=A_COMF if confirmed else A_MAP_UNCONFIRMED)
      out.append(t)
      need = (v_ego * v_ego - tv * tv) / max(t.d, 1.0)
      if best is None or need > best[0]:
        best = (need, t, ahead)
    if best is not None:
      t = best[1]
      self.map_curve_v, self.map_curve_d, self.map_curve_confirmed = t.v, t.d, t.a_cap >= A_COMF
      km = self._model_curvature_near(sm, best[2])
      self.map_curve_kmodel = km if km is not None else -1.0
    return out

  def update_free_road_pickup(self, sm: messaging.SubMaster, a_model: float, a_e2e: float, v_target: float) -> float:
    """-> the model term with the free-road pick-up's lift (a_e2e itself while the lift is 0; setting off = today)"""
    if self.frp_frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.frp_enabled = self.params_sp.get_bool("FreeRoadPickup")
    self.frp_frame += 1
    gps, new_fix, gps_age = self._gps(sm)
    v_ego = float(sm['carState'].vEgo)
    map_clear = self.frp.map.update(self.roundabout.list, self.motorway_exits, gps, new_fix and fix_usable(gps, gps_age), v_ego)
    engaged = bool(sm['selfdriveState'].enabled) and self.openpilot_longitudinal
    known_target = self.kd_output is not None   # the known-distance rule's candidate of the last cycle (it runs after this)
    return self.frp.update(sm, self.frp_enabled, engaged, a_model, a_e2e, v_target, map_clear, known_target)

  def update_known_distance(self, sm: messaging.SubMaster, v_ego: float, a_prev: float, others_min: float) -> float | None:
    """-> this cycle's candidate of the known-distance braking rule, or None (DESIGN.md §3-4)"""
    if self.kd_frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.roundabout_enabled = self.params_sp.get_bool("RoundaboutSlowdown")
    self.kd_frame += 1
    # the list is loaded only where it can be used, in slices of about LOAD_BUDGET per cycle (no thread: plannerd runs
    # SCHED_FIFO on one core, a thread it starts inherits that and held this loop for the whole ~6 s load on the car); until it
    # is loaded the roundabout rule is off (state unavailable), as before
    if (self.roundabout_enabled or self.frp_enabled) and self.openpilot_longitudinal:
      self.roundabout.list.load_step(RB_LOAD_BUDGET)

    cc = sm['carControl']
    gas_override = bool(cc.cruiseControl.override or sm['carState'].gasPressed)
    engaged = bool(cc.enabled) and self.openpilot_longitudinal
    gps, new_fix, gps_age = self._gps(sm)
    self.gps_new_fix = new_fix

    targets = []
    rb = self.roundabout.update(self.roundabout_enabled, engaged, gps, new_fix, gps_age, v_ego, gas_override,
                                float(sm['carState'].aEgo))
    if rb is not None:
      targets.append(rb)
    map_targets = self._map_curve_targets(sm, v_ego, gps, new_fix, gps_age)
    model_targets = []
    if MODEL_CURVE_SPEED and self.scc.vision.enabled:   # the setting "Smart Cruise Control - Vision" switches it
      md = sm['modelV2']
      # a new model frame is told by its log time (a harness without it never confirms a curve: no target)
      lmt = getattr(sm, 'logMonoTime', None)
      frame_id = lmt.get('modelV2') if isinstance(lmt, dict) else None
      v_cruise = min(sm['carState'].vCruise, V_CRUISE_MAX) * CV.KPH_TO_MS if hasattr(sm['carState'], 'vCruise') else math.inf
      model_targets = self.model_curve.update(md.position.x, md.orientationRate.z, md.velocity.x, v_ego, DT_MDL, frame_id, v_cruise)
    else:
      self.model_curve.reset()
    if engaged and not gas_override:
      targets += map_targets
      targets += model_targets

    self.kd.update(targets, v_ego, a_prev, others_min, engaged and not gas_override)
    self.roundabout.notify_braking(self.kd.has_candidate and self.kd.source == KdSource.roundabout and self.kd.a_out < 0.0, v_ego)
    if self.roundabout.event:
      self.events_sp.add(EventNameSP.roundaboutGiveWay)
    if self.roundabout.event_ended:
      self.events_sp.add(EventNameSP.roundaboutSlowdownEnded)
    self.kd_output = self.kd.a_out if self.kd.has_candidate else None
    return self.kd_output

  def update(self, sm: messaging.SubMaster) -> None:
    if self.accel_boost_sp.update_params():
      self.accel_boost = self.accel_boost_sp if self.accel_boost_sp.enabled and self.openpilot_longitudinal else AccelBoost()

    self.events_sp.clear()
    self.guards.call(G_E2E_ALERTS, None, self.e2e_alerts_helper.update, sm, self.events_sp)

  @staticmethod
  def radar_addons_off(sm: messaging.SubMaster) -> list[str]:
    """names of the add-ons radard switched off for this drive (radarState.insterAddOnsOff; task -1295-)"""
    try:
      radar = sm['radarState']
    except KeyError:   # a caller without radarState (tests of this class alone)
      return []
    return [f"radard.{n}" for n in getattr(radar, 'insterAddOnsOff', [])]

  def publish_longitudinal_plan_sp(self, sm: messaging.SubMaster, pm: messaging.PubMaster) -> None:
    plan_sp_send = None
    if self.guards.ok("planSPFields"):   # after one fault: the plain message for the rest of the drive (no log spam)
      try:
        plan_sp_send = self._longitudinal_plan_sp_msg(sm)
      except Exception:  # noqa: BLE001 -- a fault in an add-on's log fields must not end plannerd (task -1295-)
        cloudlog.exception("longitudinalPlanSP: add-on fields failed; sent without them for this drive")
        self.guards.disable("planSPFields", "exception while filling longitudinalPlanSP")
    if plan_sp_send is None:
      plan_sp_send = messaging.new_message('longitudinalPlanSP')
      plan_sp_send.valid = sm.all_checks(service_list=['carState', 'controlsState'])
      plan_sp_send.longitudinalPlanSP.events = self.events_sp.to_msg()
    # set only after a fault: a healthy drive's message stays byte for byte as before
    off = self.guards.names + self.radar_addons_off(sm)
    if off:
      plan_sp_send.longitudinalPlanSP.addOnsOff = off
    if self.plan_faults:
      plan_sp_send.longitudinalPlanSP.planFaults = int(self.plan_faults)
    pm.send('longitudinalPlanSP', plan_sp_send)

  def _longitudinal_plan_sp_msg(self, sm: messaging.SubMaster):
    plan_sp_send = messaging.new_message('longitudinalPlanSP')

    plan_sp_send.valid = sm.all_checks(service_list=['carState', 'controlsState'])

    longitudinalPlanSP = plan_sp_send.longitudinalPlanSP
    longitudinalPlanSP.longitudinalPlanSource = self.source
    longitudinalPlanSP.vTarget = float(self.output_v_target)
    longitudinalPlanSP.aTarget = float(self.output_a_target)
    longitudinalPlanSP.events = self.events_sp.to_msg()

    # Smart Cruise Control
    smartCruiseControl = longitudinalPlanSP.smartCruiseControl
    # Vision Control
    sccVision = smartCruiseControl.vision
    sccVision.state = self.scc.vision.state
    sccVision.vTarget = float(self.scc.vision.output_v_target)
    sccVision.aTarget = float(self.scc.vision.output_a_target)
    sccVision.currentLateralAccel = float(self.scc.vision.current_lat_acc)
    sccVision.maxPredictedLateralAccel = float(self.scc.vision.max_pred_lat_acc)
    sccVision.enabled = self.scc.vision.is_enabled
    sccVision.active = self.scc.vision.is_active
    if self.model_curve_replaces_vision():
      # the "SCC-V" mark on the car screen shows the rule that now acts for curves: the model-curve rule braking or holding
      active = self.model_curve_acting()
      sccVision.active = active
      sccVision.state = VisionState.turning if active else (VisionState.enabled if self.scc.vision.is_enabled else VisionState.disabled)
      sccVision.vTarget = float(self.kd.v_target) if active else 0.0
      sccVision.aTarget = float(self.kd.a_out) if active else 0.0
    # Map Control
    sccMap = smartCruiseControl.map
    sccMap.state = self.scc.map.state
    sccMap.vTarget = float(self.scc.map.output_v_target)
    sccMap.aTarget = float(self.scc.map.output_a_target)
    sccMap.enabled = self.scc.map.is_enabled
    sccMap.active = self.scc.map.is_active

    # Speed Limit
    speedLimit = longitudinalPlanSP.speedLimit
    resolver = speedLimit.resolver
    resolver.speedLimit = float(self.resolver.speed_limit)
    resolver.speedLimitLast = float(self.resolver.speed_limit_last)
    resolver.speedLimitFinal = float(self.resolver.speed_limit_final)
    resolver.speedLimitFinalLast = float(self.resolver.speed_limit_final_last)
    resolver.speedLimitValid = self.resolver.speed_limit_valid
    resolver.speedLimitLastValid = self.resolver.speed_limit_last_valid
    resolver.speedLimitOffset = float(self.resolver.speed_limit_offset)
    resolver.distToSpeedLimit = float(self.resolver.distance)
    resolver.source = self.resolver.source
    assist = speedLimit.assist
    assist.state = self.sla.state
    assist.enabled = self.sla.is_enabled
    assist.active = self.sla.is_active
    assist.vTarget = float(self.sla.output_v_target)
    assist.aTarget = float(self.sla.output_a_target)

    # Known-distance braking and roundabout slowdown
    kd = longitudinalPlanSP.knownDistance
    k = self.kd
    kd.active = k.active
    kd.releasing = k.releasing
    kd.candidate = self.kd_output is not None
    kd.source = k.source
    kd.branch = k.branch
    kd.vTarget = float(k.v_target)
    kd.distance = float(k.distance)
    kd.distanceEff = float(k.distance_eff)
    kd.aRequired = float(k.a_required)
    kd.aCap = float(k.a_cap)
    kd.aWant = float(k.a_want)
    kd.aOut = float(k.a_out)
    kd.othersMin = float(getattr(k, "others_min", 0.0))
    kd.late = k.late
    kd.runnerUpSource = k.runner_up_source
    kd.runnerUpA = float(k.runner_up_a)
    kd.targets = len(k.states)
    rb = kd.roundabout
    r = self.roundabout
    rb.state = r.state_out
    rb.enabled = r.enabled
    rb.listLoaded = r.list.loaded
    rb.listVersion = r.list.version
    rb.ringId = r.ring
    rb.entryIdx = r.entry
    rb.lineClass = r.line_class
    rb.ringRadius = float(r.ring_radius)
    rb.distance = float(r.distance)
    rb.distanceFix = float(r.d_fix)
    rb.lateralError = float(r.lateral)
    rb.headingError = float(r.heading_err)
    rb.lineFlag = r.flag
    rb.gpsAccuracy = float(r.gps_accuracy)
    rb.gpsAge = float(min(r.gps_age, 1e3))
    rb.newFix = self.gps_new_fix
    rb.jump = r.jump
    rb.ambiguous = r.ambiguous
    rb.confirmFixes = r.confirm_n
    rb.lostFixes = r.lost_n
    rb.odoNoFix = float(r.odo_no_fix)
    rb.ringDistance = float(r.ring_odo)
    rb.announced = r.announced
    rb.messageGiveWay = r.event
    rb.messageEnded = r.event_ended
    rb.endReason = r.end_reason
    rb.pauses = r.pauses
    rb.releaseNeed = float(r.release_need)
    mc = kd.mapCurve
    mc.vTarget = float(self.map_curve_v)
    mc.distance = float(self.map_curve_d)
    mc.confirmed = self.map_curve_confirmed
    mc.modelCurvature = float(self.map_curve_kmodel)
    mc.points = len(self.map_points)
    mdc = kd.modelCurve
    mdc.vTarget = float(self.model_curve.v_target)
    mdc.distance = float(self.model_curve.distance)
    mdc.vHere = float(self.model_curve.v_here)

    # Free-road pick-up
    fp = longitudinalPlanSP.freeRoadPickup
    f = self.frp
    fp.enabled = self.frp_enabled
    fp.open = f.open
    fp.closedGates = f.closed
    fp.w = float(f.w)
    fp.extra = float(f.extra)
    fp.aMax = float(f.a_max)
    fp.aProfile = float(f.a_p)
    fp.consent = float(f.consent)
    fp.mapKnown = f.map.known
    fp.roundaboutAhead = f.map.roundabout
    fp.exitAhead = f.map.exit

    # E2E Alerts
    e2eAlerts = longitudinalPlanSP.e2eAlerts
    e2eAlerts.greenLightAlert = self.e2e_alerts_helper.green_light_alert
    e2eAlerts.leadDepartAlert = self.e2e_alerts_helper.lead_depart_alert

    return plan_sp_send
