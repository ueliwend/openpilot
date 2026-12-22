#!/usr/bin/env python3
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
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import get_T_FOLLOW, STOP_DISTANCE
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog

from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP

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


class LongitudinalPlanner(LongitudinalPlannerSP):
  def __init__(self, CP, CP_SP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    LongitudinalPlannerSP.__init__(self, self.CP, CP_SP, self.mpc)
    self.fcw = False
    self.dt = dt
    self.accel_boost = AccelBoost()
    self.follow_band = FollowBand(self.dt)   # Inster following band B5 (inster_follow_band.FOLLOW_BAND = False: off)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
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

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    # Get new v_cruise and a_target from Smart Cruise Control and Speed Limit Assist
    v_set = v_cruise
    v_cruise, self.output_a_target = LongitudinalPlannerSP.update_targets(self, sm, self.v_desired_filter.x, self.output_a_target, v_cruise)
    v_set_or_limit = min(v_set, self.sla.output_v_target)   # set speed or Speed Limit Assist's target (Inster 1b floor)

    self.mpc.set_weights(prev_accel_constraint, personality=sm['selfdriveState'].personality)
    if self.CP.openpilotLongitudinalControl:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
    else:
      self.mpc.set_cur_state(v_ego, sm['carState'].aEgo)
    if self.follow_band.on:
      self.follow_band.weight(sm['radarState'].leadOne, v_ego, get_T_FOLLOW(sm['selfdriveState'].personality), STOP_DISTANCE,
                              reset_state)
      self.mpc.band_lead = self.follow_band.mpc_lead()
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

    a_cruise_min = cruise_accel_min(v_set_or_limit, v_ego, sm['controlsState'].forceDecel)
    self.a_cruise = get_cruise_accel(v_cruise, v_ego, self.a_cruise, self.dt, a_cruise_min)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    a_model = output_a_target_e2e
    output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, output_a_target_mpc, self.a_cruise)
    output_a_target_e2e = LongitudinalPlannerSP.update_free_road_pickup(self, sm, a_model, output_a_target_e2e, v_cruise)

    a_min_today = min(output_a_target_mpc, self.a_cruise, output_a_target_e2e)  # the known-distance rule sees the others' min
                                                                                 # (incl. the free-road pick-up's lift: its hand-over)
    if self.follow_band.on:
      a_terms = self.follow_band.blend(output_a_target_mpc, output_a_target_e2e)
      # the band's term replaces the lead / model terms (source: the one of the two that was lower)
      if output_a_target_mpc <= output_a_target_e2e:
        output_a_target_mpc, output_a_target_e2e = a_terms, max(output_a_target_e2e, a_terms)
      else:
        output_a_target_mpc, output_a_target_e2e = max(output_a_target_mpc, a_terms), a_terms
    candidates = [(output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
                  (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop),
                  (output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e)]

    # Known-distance braking (roundabouts, map curves): its own candidate (Inster 2A / 1A)
    a_known = LongitudinalPlannerSP.update_known_distance(self, sm, v_ego, self.a_sent, a_min_today)
    if a_known is not None:
      candidates.append((a_known, LongitudinalPlanSource.knownDistance, False))

    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    self.output_should_stop = any(should_stop for _, _, should_stop in candidates)
    self.output_a_target = np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX)
    self.a_sent = float(self.output_a_target)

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
