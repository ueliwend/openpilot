#!/usr/bin/env python3
import math

import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.inster_follow_band import FollowBand
from openpilot.selfdrive.controls.lib.inster_c2 import c2_follow, smin, SNAP_CRUISE, SNAP_CRUISE_BRAKE, SNAP_CRUISE_URGENT
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import get_T_FOLLOW, STOP_DISTANCE
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog

from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP, EventNameSP, G_SLA
from openpilot.sunnypilot.selfdrive.controls.lib.inster_guard import AddOnGuards

# Inster add-ons of plannerd, by the name published in longitudinalPlanSP.addOnsOff (task -1295-, inster_guard.py)
G_FOLLOW_BAND = "followBand"
G_ACCEL_BOOST = "accelBoost"
G_FREE_ROAD = "freeRoadPickup"
G_KNOWN_DISTANCE = "knownDistance"
G_STOP_GAP = "stopGap"
PLAN_FAULT_SHOW = 3.0  # s: the alert stays this long after the plan's finite check last had to act
KD_FAULT_RELEASE_J = 1.0  # m/s^3: a known-distance candidate the rule held when it faulted is released at this jerk, not as a step;
                          # the same for the cap of a fault cycle once the fault has cleared

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
A_CRUISE_MIN = -0.5
# Inster (owner 17 Dec 2026 20:42 / 20:56): the cruise term may brake up to 1.0 m/s^2 as far as the set speed or a limit taken
# by Speed Limit Assist asks for it; the part beyond A_CRUISE_MIN builds up at most J_CRUISE_EXT (the onset of the
# known-distance rule, J_IN) and follows the speed error with half the gain (K_CRUISE_EXT), so the deceleration fades to zero
# as the target speed is reached at no more than 0.5 m/s^3, as today's finish from 0.5 m/s^2 (S-shaped speed curve,
# exponential end). Up to A_CRUISE_MIN nothing changes.
A_CRUISE_MIN_SET = -1.0
J_CRUISE_EXT = 0.8
K_CRUISE_EXT = 0.5
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]


def cruise_accel_min(v_set_or_limit, v_ego, force_decel):
  """floor of the cruise term: as far beyond A_CRUISE_MIN as the error to the set speed / Speed Limit Assist's target asks
  (the same law as the term, at most A_CRUISE_MIN_SET), whatever target is the lowest (an SCC Vision / Map target that comes
  and goes does not switch the floor); a forced deceleration keeps A_CRUISE_MIN (Inster)"""
  if force_decel:
    return A_CRUISE_MIN
  e = v_set_or_limit - v_ego
  return float(np.clip(A_CRUISE_MIN + K_CRUISE_EXT * (e - A_CRUISE_MIN), A_CRUISE_MIN_SET, A_CRUISE_MIN))


def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, dt, a_min=A_CRUISE_MIN):
  target_accel = v_cruise - v_ego
  if target_accel < A_CRUISE_MIN:   # beyond today's floor: half the gain (gentle finish)
    target_accel = A_CRUISE_MIN + K_CRUISE_EXT * (target_accel - A_CRUISE_MIN)
  target_accel = np.clip(target_accel, a_min, ACCEL_MAX)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  a_low = a_cruise_prev - j_cruise * dt
  if a_low < A_CRUISE_MIN:   # beyond today's floor: gentle onset
    a_low = max(a_low, min(a_cruise_prev, A_CRUISE_MIN) - J_CRUISE_EXT * dt)
  target_accel = float(np.clip(target_accel, a_low, a_cruise_prev + j_cruise * dt))

  return target_accel


def get_cruise_accel_c2(v_cruise, v_ego, a_prev, j_prev, dt, a_min=A_CRUISE_MIN, goal_prev=None):
  """C2 form of get_cruise_accel (task -40-, owner 18 Dec 2026: at least C2): the same goal (speed error, half the gain beyond
  A_CRUISE_MIN, floor a_min) and the same jerk bounds (J_CRUISE_VALS; beyond A_CRUISE_MIN at most J_CRUISE_EXT toward more
  braking), but followed with limited snap (the jerk falls at up to SNAP_CRUISE_BRAKE and rises at up to SNAP_CRUISE, either rising
  to SNAP_CRUISE_URGENT while the term stands 1 -> 2 m/s^2 above its goal / below it while still braking): the onset, the turn at
  the peak and the finish are jerk bumps, not jerk steps. The goal's own rate (from goal_prev, the goal of the last cycle; within
  the jerk bounds) is fed forward while the goal is free, so the term follows a moving goal (the speed error shrinking as the car
  speeds up or slows) without lagging behind it; it rounds into a_min and ACCEL_MAX. -> (acceleration, its jerk, goal)"""
  goal = v_cruise - v_ego
  if goal < A_CRUISE_MIN:   # beyond today's floor: half the gain (gentle finish)
    goal = A_CRUISE_MIN + K_CRUISE_EXT * (goal - A_CRUISE_MIN)
  clipped = not (a_min < goal < ACCEL_MAX)
  goal = float(np.clip(goal, a_min, ACCEL_MAX))
  j_cruise = float(np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS))
  j_down = j_cruise if a_prev > A_CRUISE_MIN else min(j_cruise, J_CRUISE_EXT)
  # the goal's rate is fed forward only while the goal itself is free (on the floor or the cap it stands still: the term rounds
  # into the bound instead of being carried past it; review round 1, B1)
  rate = 0.0 if (goal_prev is None or clipped) else float(np.clip((goal - goal_prev) / dt, -j_down, j_cruise))
  snap_down = SNAP_CRUISE_BRAKE + (SNAP_CRUISE_URGENT - SNAP_CRUISE_BRAKE) * float(np.clip(a_prev - goal - 1.0, 0.0, 1.0))
  # toward release only while the term still brakes (fading out over its last 0.1 m/s^2): the rise of an acceleration stays gentle
  snap_up = SNAP_CRUISE + (SNAP_CRUISE_URGENT - SNAP_CRUISE) * float(np.clip(goal - a_prev - 1.0, 0.0, 1.0)) * \
    float(np.clip(-a_prev / 0.1, 0.0, 1.0))
  a, j = c2_follow(a_prev, j_prev, goal, j_down, j_cruise, SNAP_CRUISE, dt, snap_down, rate, a_min, ACCEL_MAX, snap_up)
  return a, j, goal


class LongitudinalPlanner(LongitudinalPlannerSP):
  def __init__(self, CP, CP_SP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self.guards = AddOnGuards("plannerd")   # Inster add-ons: fault containment (task -1295-)
    self.plan_faults = 0       # cycles in which a non-finite term or output was left out / replaced (longitudinalPlanSP.planFaults)
    self.plan_fault_t = math.inf  # s since the finite check last replaced the output (alert)
    self.fault_ceiling = None     # m/s^2: the cap of a fault cycle, lifted as a ramp afterwards (None = none)
    self.kd_fault_release = None  # m/s^2: release ramp of the known-distance candidate after a fault of the rule (None = none)
    self.mpc = LongitudinalMpc(dt=dt)
    self.mpc.guards = self.guards
    LongitudinalPlannerSP.__init__(self, self.CP, CP_SP, self.mpc)
    self.fcw = False
    self.dt = dt
    self.accel_boost = AccelBoost()
    self.follow_band = FollowBand(self.dt)   # Inster following band B5 (inster_follow_band.FOLLOW_BAND = False: off)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.j_cruise = 0.0    # jerk of the cruise term (C2 follower state)
    self.cruise_goal = None  # the cruise term's goal of the last cycle (its rate is fed forward)
    self.output_a_target = init_a
    self.a_sent = init_a   # the published aTarget of the last cycle (start value of the known-distance rule)
    self.output_should_stop = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  def update(self, sm):
    LongitudinalPlannerSP.update(self, sm)

    v_ego = sm['carState'].vEgo
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET
    reset_state = reset_state or not v_cruise_initialized

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = np.clip(sm['carState'].aEgo, ACCEL_MIN, ACCEL_MAX)
      self.a_cruise = self.output_a_target
      self.j_cruise = 0.0
      self.cruise_goal = None

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    # Get new v_cruise and a_target from Smart Cruise Control and Speed Limit Assist
    v_set = v_cruise
    v_cruise, self.output_a_target = LongitudinalPlannerSP.update_targets(self, sm, self.v_desired_filter.x, self.output_a_target, v_cruise)
    # set speed or Speed Limit Assist's target (Inster 1b floor); the set speed alone once Speed Limit Assist is off after a fault
    v_set_or_limit = min(v_set, self.sla.output_v_target) if self.guards.ok(G_SLA) else v_set

    self.mpc.set_weights(prev_accel_constraint, personality=sm['selfdriveState'].personality)
    if self.CP.openpilotLongitudinalControl:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
    else:
      self.mpc.set_cur_state(v_ego, sm['carState'].aEgo)
    band_on = self.follow_band.on and self.guards.ok(G_FOLLOW_BAND)
    if band_on:
      def band_mpc_lead():
        self.follow_band.weight(sm['radarState'].leadOne, v_ego, get_T_FOLLOW(sm['selfdriveState'].personality), STOP_DISTANCE,
                                reset_state)
        return self.follow_band.mpc_lead()
      self.mpc.band_lead = self.guards.call(G_FOLLOW_BAND, None, band_mpc_lead)
      band_on = self.guards.ok(G_FOLLOW_BAND)
    elif self.follow_band.on:
      self.mpc.band_lead = None   # the band is off after a fault: the MPC follows the real lead (stock)
    self.mpc.update(sm['radarState'], personality=sm['selfdriveState'].personality, v_ego_meas=v_ego,
                    standstill=sm['carState'].standstill)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    action_t =  self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration
    output_should_stop_e2e = sm['modelV2'].action.shouldStop

    # value used where a term or the output is not finite (task -1295-): never more push than the last output, never a sudden
    # brake (both non-finite in a smooth minimum, no finite candidate at all)
    a_fault = min(self.a_sent, 0.0)
    fault = False
    # a lead or the driving model the plan cannot use this cycle (review R1, findings 1, 4, 9): the plan is blind to it, so the
    # output is held at a_fault at most and the audible alert insterPlanBlind is raised
    blind = not (math.isfinite(output_a_target_mpc) and math.isfinite(output_a_target_e2e))
    for ld in (sm['radarState'].leadOne, sm['radarState'].leadTwo):
      if ld.present and not all(math.isfinite(x) for x in (ld.dRel, ld.vLead, ld.aLeadK, ld.aLeadTau)):
        blind = True   # the MPC's solver fails on it and resets (finite output, but the lead's braking is lost)

    a_cruise_min = cruise_accel_min(v_set_or_limit, v_ego, sm['controlsState'].forceDecel)
    if sm['controlsState'].forceDecel:
      # forced deceleration (selfdrived): today's rate-limited term, unchanged (not delayed by an S-shaped onset; review r1, S2)
      # afterwards the C2 term starts from this value with jerk 0 (a jerk step at the exit, exempt like the forced deceleration
      # itself): handing the old term's rate over would carry it past its floor, cap or goal (review round 3, B-1)
      self.a_cruise = get_cruise_accel(v_cruise, v_ego, self.a_cruise, self.dt, a_cruise_min)
      self.j_cruise, self.cruise_goal = 0.0, None
    else:
      self.a_cruise, self.j_cruise, self.cruise_goal = get_cruise_accel_c2(v_cruise, v_ego, self.a_cruise, self.j_cruise, self.dt,
                                                                           a_cruise_min, self.cruise_goal)
    # a non-finite goal or term (e.g. a NaN set speed: comma's "NaN recovery" maneuver) would latch: the term is clipped around its
    # own last value. Restart it as at engagement (from aEgo, jerk 0, no goal history) and leave it out this cycle; it follows its
    # goal again from the next finite one (task -1295-, C2 option C-B; also clears the old term's latch, a pre-existing bug)
    cruise_ok = math.isfinite(self.a_cruise) and math.isfinite(self.j_cruise) and \
      (self.cruise_goal is None or math.isfinite(self.cruise_goal))
    a_cruise_term = self.a_cruise   # the cruise term as a candidate (math.inf: left out this cycle)
    if not cruise_ok:
      a_ego = sm['carState'].aEgo
      self.a_cruise = float(np.clip(a_ego, ACCEL_MIN, ACCEL_MAX)) if math.isfinite(a_ego) else a_fault
      self.j_cruise, self.cruise_goal = 0.0, None
      a_cruise_term = math.inf
      fault = True
    cruise_should_stop = cruise_ok and should_stop(v_ego, self.a_cruise)

    a_model = output_a_target_e2e
    # add-ons on the model term; not called in a cycle in which their stock inputs are not finite (the fault is upstream)
    output_a_target_e2e = self.guards.call(G_ACCEL_BOOST, output_a_target_e2e, self.accel_boost.update, sm, output_a_target_e2e,
                                           output_a_target_mpc, self.a_cruise,
                                           inputs=(output_a_target_e2e, output_a_target_mpc, a_cruise_term, v_ego))
    output_a_target_e2e = self.guards.call(G_FREE_ROAD, output_a_target_e2e, LongitudinalPlannerSP.update_free_road_pickup, self, sm,
                                           a_model, output_a_target_e2e, v_cruise,
                                           inputs=(a_model, output_a_target_e2e, v_cruise, v_ego))
    if blind or not (math.isfinite(output_a_target_mpc) and math.isfinite(output_a_target_e2e)):
      fault = blind = True   # a stock term is not finite (lead / MPC, driving model): left out below

    a_lead_model = smin(output_a_target_mpc, output_a_target_e2e, fallback=math.inf)
    if band_on:
      a_mpc_in, a_e2e_in = output_a_target_mpc, output_a_target_e2e
      def band_blend():
        a_terms = self.follow_band.blend(a_mpc_in, a_e2e_in)
        # the band's term replaces the lead / model terms (source: the one of the two that was lower)
        if a_mpc_in <= a_e2e_in:
          return a_terms, a_terms, max(a_e2e_in, a_terms)
        return a_terms, max(a_mpc_in, a_terms), a_terms
      a_lead_model, output_a_target_mpc, output_a_target_e2e = self.guards.call(
        G_FOLLOW_BAND, (a_lead_model, a_mpc_in, a_e2e_in), band_blend, inputs=(a_mpc_in, a_e2e_in))
    candidates = [(output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
                  (a_cruise_term, LongitudinalPlanSource.cruise, cruise_should_stop),
                  (output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e)]

    # the others' output as it is sent (smooth minimum after the following band, incl. the free-road pick-up's lift): the
    # known-distance rule starts from the last output and glides back onto this level (review round 1, S3). A non-finite term is
    # left out (NaN-safe smooth minimum); with no finite term at all the fault value (shown by the alert)
    a_others = smin(a_lead_model, a_cruise_term, fallback=a_fault)
    if not (math.isfinite(a_lead_model) or math.isfinite(a_cruise_term)):
      self.plan_fault_t = 0.0

    # Known-distance braking (roundabouts, map curves): its own candidate (Inster 2A / 1A)
    kd_was_on, kd_prev = self.guards.ok(G_KNOWN_DISTANCE), self.kd_output
    a_known = self.guards.call(G_KNOWN_DISTANCE, None, LongitudinalPlannerSP.update_known_distance, self, sm, v_ego, self.a_sent,
                               a_others, inputs=(v_ego,))
    if not self.guards.ok(G_KNOWN_DISTANCE):
      if kd_was_on and kd_prev is not None:
        self.kd_fault_release = self.a_sent   # it faulted while it had a candidate: release it as a ramp, not a step (R1, 3)
      self.kd_output = None   # its last candidate would stay frozen (the free-road pick-up's gate and the log read it)
    if self.kd_fault_release is not None:
      self.kd_fault_release += KD_FAULT_RELEASE_J * self.dt
      if self.kd_fault_release >= a_others:
        self.kd_fault_release = None
      else:
        a_known = self.kd_fault_release
        blind = True   # the car stops slowing for a roundabout / curve it was braking for: the driver may have to brake
    if a_known is not None:
      candidates.append((a_known, LongitudinalPlanSource.knownDistance, False))

    # C2 hand-over between the lead / model terms and the cruise term (smooth minimum: never above the exact minimum, exactly it
    # when the terms are K_SMIN apart). The known-distance rule joins with the exact minimum: it starts from the last output with
    # the output's own jerk and glides back onto a_others before it ends, so neither adds a step, whereas a smooth minimum would
    # drop the output by up to K_SMIN / 6 the moment it appears (an acceleration step). Where a lead / model term crosses it
    # mid-braking the minimum switches as before (those terms are not C2 themselves). The source shown is the lowest candidate.
    output_a_target = a_others
    if a_known is not None:
      output_a_target = min(output_a_target, a_known)
    if fault:
      # a term was left out this cycle (non-finite lead / MPC, model or cruise term): never more push than the last output and no
      # push at all, so a dropped braking term cannot turn into acceleration toward a lead (review R1, finding 1)
      output_a_target = min(output_a_target, a_fault)
      self.plan_fault_t = 0.0
      self.fault_ceiling = output_a_target
    elif self.fault_ceiling is not None:
      # after the last fault cycle the cap is lifted as a ramp at KD_FAULT_RELEASE_J, not in one step (review R2, finding 1)
      self.fault_ceiling += KD_FAULT_RELEASE_J * self.dt
      if output_a_target <= self.fault_ceiling:
        self.fault_ceiling = None
      else:
        output_a_target = self.fault_ceiling
    finite_candidates = [c for c in candidates if math.isfinite(c[0])]
    if finite_candidates:
      _, self.mpc.source, _ = min(finite_candidates, key=lambda c: c[0])
    self.output_should_stop = any(should_stop for _, _, should_stop in candidates)
    # finite check on the plan (task -1295-, safety review L3): a non-finite value never reaches controlsd. Healthy: nothing here
    # acts. Otherwise the lowest finite candidate, no more than 0 (or the fault value if none is finite), and the planner's state
    # restarts as at engagement; counted in longitudinalPlanSP.planFaults, shown by the visual alert insterAddOnFault
    if not math.isfinite(output_a_target):
      output_a_target = min(min(c[0] for c in finite_candidates), 0.0) if finite_candidates else a_fault
      self.v_desired_filter.x = v_ego if math.isfinite(v_ego) else 0.0
      self.a_cruise, self.j_cruise, self.cruise_goal = float(np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX)), 0.0, None
      a_prev = output_a_target
      self.plan_fault_t = 0.0
      self.fault_ceiling = output_a_target
      fault = True
      cloudlog.error("longitudinal plan not finite: replaced by %.3f", output_a_target)
    else:
      self.plan_fault_t += self.dt   # (set to 0 above when no term was finite: the alert shows from this cycle on)
    self.plan_faults += fault
    self.output_a_target = np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX)
    self.a_sent = float(self.output_a_target)
    if self.guards.off or self.radar_addons_off(sm) or self.plan_fault_t < PLAN_FAULT_SHOW:
      self.events_sp.add(EventNameSP.insterAddOnFault)
    if blind:
      self.events_sp.add(EventNameSP.insterPlanBlind)

    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime / 1e9) - sm.logMonoTime['modelV2']
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.accelBoost = float(self.accel_boost.total_boost)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True

    pm.send('longitudinalPlan', plan_send)

    self.publish_longitudinal_plan_sp(sm, pm)
