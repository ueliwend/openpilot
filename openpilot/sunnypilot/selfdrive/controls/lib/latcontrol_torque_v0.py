import math
import time
import numpy as np
from collections import deque

from openpilot.cereal import log
from opendbc.car.lateral import get_friction
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.common.pid import PIDController

from openpilot.sunnypilot.selfdrive.controls.lib.inster_lateral import ANGLE_PI_PI_KI, ANGLE_PI_PI_KP, ANGLE_PI_PI_BASE_VERSION, \
                                                                       ANGLE_PI_PID_KD, ANGLE_PI_PID_KI, ANGLE_PI_PID_KP, LATERAL_PID, \
                                                                       INSTER_FIXED_FACTOR, SOFT_P_PARAM, InsterAnglePI, InsterSteerLimitObserver, \
                                                                       MPC_FIXED, MPC_PARAM, MPC_RAMP_PARAM, MPC_RAMP_PARAMS, CarControllerParams, \
                                                                       InsterMPC, ff_table_slope_raw, ANGLE_PI_MPC_D_TAU, \
                                                                       ANGLE_PI_MPC_KD, ANGLE_PI_MPC_KI, ANGLE_PI_MPC_KP, \
                                                                       InsterStictionFriction, InsterWheelRateFilter, STEER_MAX_RAW, \
                                                                       angle_error, angle_lateral_controller, angle_pi_gain, angle_pi_log_version, \
                                                                       freeze_angle_integrator, InsterDriverCooperation, COOP_PARAM, \
                                                                       ff_lat_accel_equivalent, is_inster, soft_p_sigma
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_ext import LatControlTorqueExt

# At higher speeds (25+mph) we can assume:
# Lateral acceleration achieved by a specific car correlates to
# torque applied to the steering rack. It does not correlate to
# wheel slip, or to speed.

# This controller applies torque to achieve desired lateral
# accelerations. To compensate for the low speed effects the
# proportional gain is increased at low speeds by the PID controller.
# Additionally, there is friction in the steering wheel that needs
# to be overcome to move it at all, this is compensated for too.

KP = 1.0
KI = 0.3
KD = 0.0
INTERP_SPEEDS = [1, 1.5, 2.0, 3.0, 5, 7.5, 10, 15, 30]
KP_INTERP = [250, 120, 65, 30, 11.5, 5.5, 3.5, 2.0, KP]

LP_FILTER_CUTOFF_HZ = 1.2
LAT_ACCEL_REQUEST_BUFFER_SECONDS = 1.0
FRICTION_THRESHOLD = 0.3
VERSION = 0


class LatControlTorque(LatControl):
  def __init__(self, CP, CP_SP, CI, dt, inster: bool = True):
    """inster False: the stock v0 controller even on the Inster (all Inster switches off; controlsd keeps one as the fallback after a
    fault of the Inster controller, inster-dev task controller-tuning 2026-12-23-04)"""
    super().__init__(CP, CP_SP, CI, dt)
    self.torque_params = CP.lateralTuning.torque.as_builder()
    self.torque_from_lateral_accel = CI.torque_from_lateral_accel()
    self.lateral_accel_from_torque = CI.lateral_accel_from_torque()
    self.pid = PIDController([INTERP_SPEEDS, KP_INTERP], KI, KD, rate=1/self.dt)
    self.update_limits()
    self.steering_angle_deadzone_deg = self.torque_params.steeringAngleDeadzoneDeg
    self.lat_accel_request_buffer_len = int(LAT_ACCEL_REQUEST_BUFFER_SECONDS / self.dt)
    self.lat_accel_request_buffer = deque([0.] * self.lat_accel_request_buffer_len , maxlen=self.lat_accel_request_buffer_len)
    self.previous_measurement = 0.0
    self.measurement_rate_filter = FirstOrderFilter(0.0, 1 / (2 * np.pi * LP_FILTER_CUTOFF_HZ), self.dt)

    self.extension = LatControlTorqueExt(self, CP, CP_SP, CI)

    # Hyundai Inster steering candidates (experimental; on by default since 10 Nov 2026, unset = off; see inster_lateral.py). The
    # switches are read once and only
    # for the Inster: every other car, and the Inster with all switches off, runs the unchanged code below.
    self.inster_friction = False
    self.inster_ff = False
    self.inster_angle_pi = False
    self.inster_angle_pi_d = False
    self.inster_soft_p = False
    self.inster_plan_history = False
    self.inster_fixed_factor = False
    self.inster_angle_pi_version = ANGLE_PI_PI_BASE_VERSION
    self.inster_mpc = None
    self.inster_mpc_delta = 0.0
    self.inster_mpc_overrun = False
    self.inster_mpc_overrun_log_t = -1e9
    self.inster_fixed = None   # MPC_FIXED while InsterMPC is selected (learned delay / steer ratio / stiffness / offset held), else None
    if inster and is_inster(CP):
      self._init_inster(Params(), CP)

  def _init_inster(self, params, CP):
    friction = params.get_bool("InsterStictionFriction")
    feedforward = params.get_bool("InsterSpeedFeedforward")
    angle_pi = params.get_bool("InsterAngleErrorPI")
    if not (friction or feedforward or angle_pi):
      return
    if params.get_bool("NeuralNetworkLateralControl"):
      cloudlog.warning("Inster steering switches are ignored: they apply to the v0 torque controller without NNLC")
      return
    self.inster_friction = friction
    self.inster_ff = feedforward
    self.inster_angle_pi = angle_pi
    # fixed lateral-acceleration factor F0 for the whole Inster path (P / I / D conversion, limits, feed-forward, stiction): the learned
    # and the override factor are ignored; the learned offset and friction stay (inster_lateral.py, INSTER_FIXED_FACTOR)
    self.inster_fixed_factor = True
    self.torque_params.latAccelFactor = INSTER_FIXED_FACTOR
    self.update_limits()
    # option 5 (soft small-error P): only with F
    soft_p = params.get_bool(SOFT_P_PARAM)
    if soft_p and not angle_pi:
      cloudlog.warning("InsterSoftSmallErrorP is ignored: it needs InsterAngleErrorPI")
    self.inster_soft_p = soft_p and angle_pi
    # the curvature requested lat_delay ago is an input of the stiction term and of option 5
    self.inster_plan_history = friction or self.inster_soft_p
    # v0 keeps its own output: the Lateral Jerk Torque Controller extension must not replace it (its torque-params override stays)
    if self.extension._jerk_aware_enabled:
      cloudlog.warning("Inster steering switch enabled: the Lateral Jerk Torque Controller is not used")
      self.extension._jerk_aware_enabled = False
    if friction:
      self.inster_stiction = InsterStictionFriction(self.dt)
    if self.inster_plan_history:
      # desired curvature of the last second, every step (the request made lat_delay ago is the plan for now)
      self.inster_curvature_buffer = deque([0.] * self.lat_accel_request_buffer_len, maxlen=self.lat_accel_request_buffer_len)
      self.inster_past_curvature = 0.0
    if friction:
      self.inster_last_output_torque = 0.0
    if angle_pi:
      # P and I of "F" on the steering-wheel angle error replace v0's PID (same limits, feed-forward and output conversion)
      if not (friction and feedforward):
        cloudlog.warning("InsterAngleErrorPI was tuned with InsterStictionFriction and InsterSpeedFeedforward both on")
      # controller type (selector InsterLateralController): PI = gains PI-30Oct (version 320105) or PID = gains PID-30Oct (336106); + 8000
      # with option 5 (bit 64 = the integrator-freeze rule, bit 256 = fixed factor; G6 / P6 on 29 Oct 2026: 64103 / 80104; before the
      # freeze rule: 103 / 16104)
      controller = angle_lateral_controller(params)
      # model predictive control (InsterMPC): on top of the PID only, with the speed feed-forward table (its slope converts the shift's
      # ramp); gain rows computed here, at start-up. Any set-up failure: plain PID (PID-30Oct, version without the MPC bit)
      mpc = params.get_bool(MPC_PARAM)
      if mpc and controller != LATERAL_PID:
        cloudlog.warning("InsterMPC is ignored: it runs on top of the PID (controller type PID)")
      elif mpc and not feedforward:
        cloudlog.warning("InsterMPC is ignored: it needs InsterSpeedFeedforward")
      mpc = mpc and controller == LATERAL_PID and feedforward
      if mpc:
        # owner 9 Nov 2026: while the MPC runs, the learned values are held at those of its parameter set (inster_lateral.MPC_FIXED; the
        # same selection as mpc_fixed_values, which controlsd and modeld read): the offset here, the delay and the vehicle model in
        # controlsd, the plan's action time in modeld. Kept if the set-up below fails, so controlsd and modeld stay on the same delay.
        self.inster_fixed = MPC_FIXED
        self.torque_params.latAccelOffset = MPC_FIXED['lat_accel_offset']
        cloudlog.info("InsterMPC: learned values held at " + ", ".join(f"{k} {v}" for k, v in MPC_FIXED.items()))
        try:
          from openpilot.selfdrive.modeld.constants import ModelConstants
          # ramp-aware sub-option (InsterMPCRampAware): the MPC plans around the car-side ramp, which it reads from the car's own
          # CarControllerParams (the numbers the car-side limiter and the panda use)
          ramp_aware = params.get_bool(MPC_RAMP_PARAM)
          ccp = CarControllerParams(CP)
          self.inster_mpc = InsterMPC(self.dt, model_t_idxs=ModelConstants.T_IDXS, ramp_aware=MPC_RAMP_PARAMS if ramp_aware else None,
                                      ramp=(ccp.STEER_DELTA_UP, ccp.STEER_DELTA_DOWN))
        except Exception:
          cloudlog.exception("InsterMPC set-up failed: running the plain PID")
          self.inster_mpc = None
          mpc = False
      if mpc and self.inster_soft_p:
        # owner 1 Nov 2026: Soft Small-Error P is off while the MPC runs (the MPC and its PID gains were fitted without it; the combination
        # is not simulated). If the MPC set-up failed above, the plain PID keeps Soft-P as selected.
        cloudlog.warning("InsterSoftSmallErrorP is off while InsterMPC runs (the MPC was fitted without it)")
        self.inster_soft_p = False
      self.inster_angle_pi_version = angle_pi_log_version(controller, self.inster_soft_p, mpc,
                                                          mpc and self.inster_mpc is not None and self.inster_mpc.ra is not None,
                                                          self.inster_fixed is not None)
      if self.inster_soft_p and controller != LATERAL_PID:
        cloudlog.info("InsterSoftSmallErrorP: its parameters were fitted with the PID, not the PI selected")
      if controller == LATERAL_PID and mpc:
        # the MPC variant's own gain set and D filter (fitted jointly with the MPC)
        self.inster_angle_pi_d = True
        self.pid = InsterAnglePI(rate=1 / self.dt, kp=ANGLE_PI_MPC_KP, ki=ANGLE_PI_MPC_KI, kd=ANGLE_PI_MPC_KD)
        self.inster_wheel_rate = InsterWheelRateFilter(self.dt, tau=ANGLE_PI_MPC_D_TAU)
      elif controller == LATERAL_PID:
        self.inster_angle_pi_d = True
        self.pid = InsterAnglePI(rate=1 / self.dt, kp=ANGLE_PI_PID_KP, ki=ANGLE_PI_PID_KI, kd=ANGLE_PI_PID_KD)
        self.inster_wheel_rate = InsterWheelRateFilter(self.dt)
      else:
        self.pid = InsterAnglePI(rate=1 / self.dt, kp=ANGLE_PI_PI_KP, ki=ANGLE_PI_PI_KI)
      self.update_limits()
      self.extension._pid = self.pid
      # integrator freeze from the car-side limiter re-run on this controller's own requests (same frame, by direction)
      self.inster_limit_observer = InsterSteerLimitObserver.for_car(CP)
      # cooperative steering with the driver's torque (inster_lateral.py, since 22 Dec 2026): the integrator's updates against him, D at
      # steeringPressed and, at a full override, the whole request give way continuously to the driver's torque against them (V2: P is
      # not faded, COOP_TORQUE)
      self.inster_coop = InsterDriverCooperation(self.dt, enabled=bool(params.get(COOP_PARAM, return_default=True)))
      self.inster_coop_last_control = 0.0

  def update_torque_parameters(self, latAccelFactor, latAccelOffset, friction):
    self.torque_params.latAccelFactor = INSTER_FIXED_FACTOR if self.inster_fixed_factor else latAccelFactor
    # while the Inster MPC runs the learned offset is held at the parameter set's value (MPC_FIXED); torqued keeps learning it
    self.torque_params.latAccelOffset = latAccelOffset if self.inster_fixed is None else self.inster_fixed['lat_accel_offset']
    self.torque_params.friction = friction
    self.update_limits()

  def update_limits(self):
    self.pid.set_limits(self.lateral_accel_from_torque(self.steer_max, self.torque_params),
                        self.lateral_accel_from_torque(-self.steer_max, self.torque_params))

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, calibrated_pose, curvature_limited, lat_delay):
    # Override torque params from extension
    if self.extension.update_override_torque_params(self.torque_params):
      if self.inster_fixed_factor:
        self.torque_params.latAccelFactor = INSTER_FIXED_FACTOR
      self.update_limits()

    if self.inster_plan_history:
      # the curvature requested lat_delay ago (the plan for now); the history is kept every step, active or not
      inster_delay_frames = int(np.clip(lat_delay / self.dt, 1, self.lat_accel_request_buffer_len))
      self.inster_past_curvature = self.inster_curvature_buffer[-inster_delay_frames]
      self.inster_curvature_buffer.append(desired_curvature)

    if self.inster_mpc is not None:
      # the model frame's age counts every step, active or not (controlsd passes modelV2 to the extension each step)
      self.inster_mpc.observe_model(getattr(self.extension, 'model_v2', None))

    pid_log = log.ControlsState.LateralTorqueState.new_message()
    pid_log.version = self.inster_angle_pi_version if self.inster_angle_pi else VERSION
    if not active:
      output_torque = 0.0
      pid_log.active = False
      if self.inster_friction:
        # inactive: v0 outputs 0; the term restarts settled on the next active step
        self.inster_stiction.reset()
        self.inster_last_output_torque = 0.0
      if self.inster_angle_pi:
        # inactive: F's integrator restarts from 0 (it may have been wound at low speed); v0 keeps its own
        self.pid.reset()
        self.inster_limit_observer.reset()   # the car applies 0 while lateral control is inactive
        self.inster_coop.reset()             # cooperative steering: the factors start at the first active step's own values
        self.inster_coop_last_control = 0.0
        self.pid.coop = self.pid.coop_i = self.pid.coop_d = 1.0
        if self.inster_angle_pi_d:
          self.inster_wheel_rate.reset()   # PID: the D filter restarts settled on the next active step
        if self.inster_mpc is not None:
          self.inster_mpc.reset()          # MPC: restarts from the measured wheel and the plan on the next active step
    else:
      measured_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
      roll_compensation = params.roll * ACCELERATION_DUE_TO_GRAVITY
      curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg), CS.vEgo, 0.0))
      lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2

      delay_frames = int(np.clip(lat_delay / self.dt, 1, self.lat_accel_request_buffer_len))
      expected_lateral_accel = self.lat_accel_request_buffer[-delay_frames]
      # TODO factor out lateral jerk from error to later replace it with delay independent alternative
      future_desired_lateral_accel = desired_curvature * CS.vEgo ** 2
      self.lat_accel_request_buffer.append(future_desired_lateral_accel)
      gravity_adjusted_future_lateral_accel = future_desired_lateral_accel - roll_compensation
      desired_lateral_jerk = (future_desired_lateral_accel - expected_lateral_accel) / max(lat_delay, self.dt)

      measurement = measured_curvature * CS.vEgo ** 2
      measurement_rate = self.measurement_rate_filter.update((measurement - self.previous_measurement) / self.dt)
      self.previous_measurement = measurement

      setpoint = lat_delay * desired_lateral_jerk + expected_lateral_accel
      error = setpoint - measurement

      # do error correction in lateral acceleration space, convert at end to handle non-linear torque responses correctly
      pid_log.error = float(error)
      ff = gravity_adjusted_future_lateral_accel
      # latAccelOffset corrects roll compensation bias from device roll misalignment relative to car roll
      ff -= self.torque_params.latAccelOffset
      inster_kappa_ref = desired_curvature
      if self.inster_mpc is not None:
        # MPC (on top of the PID): reference curvature for P / I and a rate-limited shift of the feed-forward lateral acceleration
        inster_kappa_ref, mpc_delta = self.inster_mpc.update(
          CS.vEgo, desired_curvature, measured_curvature, lat_delay, CS.steeringPressed, ff,
          ff_table_slope_raw(ff, CS.vEgo), clock=time.monotonic,
          steer_deg_per_curvature=math.degrees(VM.get_steer_from_curvature(1.0, CS.vEgo, 0.0)))
        ff += mpc_delta
        self.inster_mpc_delta = mpc_delta
        self._inster_mpc_log_overrun()
      if self.inster_ff:
        # Inster: feed-forward from the measured speed x lateral-acceleration table, in linear-equivalent lateral acceleration
        ff = ff_lat_accel_equivalent(ff, CS.vEgo, self.torque_params.latAccelFactor)
      if self.inster_friction:
        # Inster: stiction friction term (raw command units) instead of get_friction
        ff += self._inster_friction_raw(CS, VM, desired_curvature, self.inster_past_curvature, measured_curvature,
                                        lat_delay) / STEER_MAX_RAW * self.torque_params.latAccelFactor
      else:
        # TODO jerk is weighted by lat_delay for legacy reasons, but should be made independent of it
        ff += get_friction(error, lateral_accel_deadzone, FRICTION_THRESHOLD, self.torque_params)

      if self.inster_angle_pi:
        # Inster "F": P and I on the steering-wheel angle error (rad); integrator from standstill, frozen while pressed or when the
        # car-side limiter held the last request back in the direction of this step's integrator update (inster_lateral.py,
        # freeze_angle_integrator). pid_log.error stays v0's lateral-acceleration error; p and i stay in lateral-acceleration units.
        angle_pi_rate = -measurement_rate   # unused (kd 0) with the PI
        if self.inster_angle_pi_d:
          # PID: D on the measured wheel angle (rad, + right, the quantity e is built from): -d/dt LP2(theta_meas), every active step;
          # faded out while the driver steers (cooperative steering's g_prs below, the continuous form of the earlier "0 while
          # steeringPressed"; the filter keeps running)
          wheel_rate = self.inster_wheel_rate.update(VM.get_steer_from_curvature(1.0, CS.vEgo, 0.0) * measured_curvature)
          angle_pi_rate = -wheel_rate
        angle_e = angle_error(VM, CS.vEgo, inster_kappa_ref, measured_curvature)   # = desired curvature unless the MPC is on
        # cooperative steering: P x p_scale (driver's torque against P; 1.0 in V2, COOP_TORQUE), the integrator's updates against him
        # x i_scale, D x g_prs (steeringPressed)
        self.inster_coop.update(CS.steeringTorque, CS.steeringPressed, angle_pi_gain(self.pid.kp_coeffs, CS.vEgo) * angle_e, angle_e,
                                self.inster_coop_last_control)
        self.pid.coop = self.inster_coop.p_scale
        self.pid.coop_i = self.inster_coop.i_scale
        self.pid.coop_d = self.inster_coop.g_prs
        if self.inster_soft_p:
          # option 5: P x sigma(raw e, plan curvature now / lat_delay ago); I and D unchanged
          self.pid.p_sigma = soft_p_sigma(angle_e, CS.vEgo, VM.get_steer_from_curvature(1.0, CS.vEgo, 0.0), desired_curvature,
                                          self.inster_past_curvature)
        output_lataccel = self.pid.update(angle_e,
                                          angle_pi_rate,
                                          feedforward=ff,
                                          speed=CS.vEgo,
                                          freeze_integrator=freeze_angle_integrator(CS.steeringPressed,
                                                                                    self.inster_limit_observer.direction, angle_e))
        # full override (driver's torque against the request): the whole request x g_out; the PID's own output stays unfaded for the
        # override measure
        self.inster_coop_last_control = float(self.pid.control)
        output_lataccel = output_lataccel * self.inster_coop.g_out
      else:
        freeze_integrator = steer_limited_by_safety or CS.steeringPressed or CS.vEgo < 5
        output_lataccel = self.pid.update(pid_log.error,
                                         -measurement_rate,
                                          feedforward=ff,
                                          speed=CS.vEgo,
                                          freeze_integrator=freeze_integrator)
      output_torque = self.torque_from_lateral_accel(output_lataccel, self.torque_params)

      # Lateral acceleration torque controller extension updates
      # Overrides pid_log.error and output_torque
      pid_log, output_torque = self.extension.update(CS, VM, self.pid, params, ff, pid_log, setpoint, measurement, calibrated_pose, roll_compensation,
                                                     future_desired_lateral_accel, measurement, lateral_accel_deadzone, gravity_adjusted_future_lateral_accel,
                                                     desired_curvature, measured_curvature, steer_limited_by_safety, output_torque)
      if self.inster_friction:
        self.inster_last_output_torque = output_torque
      if self.inster_angle_pi:
        # the request this step sends (actuators.torque = -output_torque) through the car-side limiter: freeze direction of the next step
        self.inster_limit_observer.update(-output_torque, CS.steeringTorque)

      pid_log.active = True
      pid_log.p = float(self.pid.p)
      pid_log.i = float(self.pid.i)
      pid_log.d = float(self.pid.d)
      pid_log.f = float(self.pid.f)
      pid_log.output = float(-output_torque) # TODO: log lat accel?
      pid_log.actualLateralAccel = float(measurement)
      pid_log.desiredLateralAccel = float(setpoint)
      pid_log.desiredLateralJerk = float(desired_lateral_jerk)
      pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited_by_safety, curvature_limited))
      if self.inster_mpc is not None:
        # MPC: the feed-forward shift (m/s^2) in the otherwise unused errorRate field (version bit 128 marks it)
        pid_log.errorRate = float(self.inster_mpc_delta)

    # TODO left is positive in this convention
    return -output_torque, 0.0, pid_log

  def _inster_mpc_log_overrun(self):
    # MPC solve-budget fallback (three solves in a row over budget) entered / left: one cloudlog line each, at most one per 10 s
    overrun = self.inster_mpc.overruns >= 3
    if overrun != self.inster_mpc_overrun:
      self.inster_mpc_overrun = overrun
      now = time.monotonic()
      if now - self.inster_mpc_overrun_log_t >= 10.0:
        self.inster_mpc_overrun_log_t = now
        if overrun:
          cloudlog.warning("InsterMPC: solve over budget three times in a row, fallen back to the PID")
        else:
          cloudlog.warning("InsterMPC: solve back within budget")

  def _inster_friction_raw(self, CS, VM, desired_curvature, past_curvature, measured_curvature, lat_delay):
    # steering-wheel degrees per unit curvature at this speed (vehicle model without the roll term; the measured curvature keeps its
    # roll compensation, as v0's measurement does). Curvatures and the term are + right, like v0's internal convention.
    steer_deg_per_curvature = math.degrees(VM.get_steer_from_curvature(1.0, CS.vEgo, 0.0))
    return self.inster_stiction.update(CS.vEgo,
                                       steer_deg_per_curvature * desired_curvature,
                                       steer_deg_per_curvature * past_curvature,
                                       steer_deg_per_curvature * measured_curvature,
                                       lat_delay, abs(CS.steeringRateDeg), self.inster_last_output_torque * STEER_MAX_RAW)
