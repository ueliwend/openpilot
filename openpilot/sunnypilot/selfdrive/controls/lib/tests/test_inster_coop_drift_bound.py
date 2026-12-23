"""
Resting-hand drift of cooperative steering (push 14, V2) bounded by a test, and its setting InsterCooperativeSteering
(inster-dev task controller-tuning 2026-12-23-04; hazard log LAT-1, scenario S-LAT-1).

Closed loop: the car's own Inster controller (latcontrol_torque_v0 with the device's default switches: stiction, speed feed-forward,
steering-angle PID, MPC), the car side (opendbc apply_driver_steer_torque_limits: 409 cap, 3 / 6 raw ramp, driver rule; 2 steps transport
delay) and the plant of results/2026-12-22_cooperative_steering/scripts/sim_coop.py: the applied command plus the driver's torque
(K_DR = 1 raw per raw, an assumption) gives the steady lateral acceleration through the car's feed-forward table, reached through a 0.2 s
lag; wheel angle from the vehicle model. The driver rests a constant torque on the wheel (ramped in over 0.5 s) on a straight road; the
plan does not react (fixed straight plan), so the drift is measured against the plan. SIM, not the car: the plant and K_DR are estimates.

The bounds below are today's values (V2, this tree) with a 10 % + 5 cm margin: a change that lets the car follow a resting hand further
fails here. Whether today's drift is acceptable is the owner's question (results/2026-12-23_lateral_fault_guards/RESULT.md).
Offline only; not validated on the car.
"""
import math
from collections import deque

import pytest

from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR as HYUNDAI, CarControllerParams
from opendbc.car.lateral import apply_driver_steer_torque_limits
from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_CTRL
LAT_SMOOTH_SECONDS = 0.0  # selfdrive/modeld/modeld.py (importing it needs tinygrad)
from openpilot.sunnypilot.selfdrive.controls.lib import inster_lateral as il
from openpilot.sunnypilot.selfdrive.controls.lib.inster_lateral import COOP_PARAM, ff_table_inverse
from openpilot.sunnypilot.selfdrive.controls.lib.tests.test_inster_lateral import _make_v0, INSTER_KEYS, MPC_KEY, MPC_RAMP_KEY

K_DR, TAU_A, DELAY, RAMP = 1.0, 0.2, 2, 0.5
T4, T10 = 4.0, 10.0  # s after the hand starts

# today's drift toward the hand (m) at (km/h, raw) after 4 s / 10 s, cooperative steering on (V2) and off; filled from this tree's run
# (results/2026-12-23_lateral_fault_guards/tests/drift_table.txt); the bound is 1.1 x value + 0.05 m
TODAY_ON = {(50, 40): (0.207, 0.600), (50, 60): (0.875, 5.886), (50, 100): (1.712, 11.536), (50, 120): (2.083, 14.047),
            (100, 40): (0.497, 1.648), (100, 60): (1.434, 9.780), (100, 100): (2.594, 17.777), (100, 120): (3.140, 21.439)}
TODAY_OFF = {(50, 40): (0.144, 0.394), (50, 60): (0.216, 0.591), (50, 100): (0.360, 0.987), (50, 120): (0.432, 1.185),
             (100, 40): (0.346, 1.006), (100, 60): (0.519, 1.511), (100, 100): (0.864, 2.522), (100, 120): (1.035, 3.025)}
# Read with care: the plan here is fixed (it never steers back to the lane), so after a few seconds the numbers grow without bound; on
# the car the model's path is re-planned from where the car is and pulls back toward the lane. The 4 s values are the comparable ones.


def _car_config():
  """the car's configuration: Inster switches and MPC on, controller type PID, ramp-aware MPC at its default (as the device)"""
  return _make_v0(HYUNDAI.HYUNDAI_INSTER, on=INSTER_KEYS + (MPC_KEY,), ctrl=1, defaults=(MPC_RAMP_KEY,))


def make(coop: bool):
  lac, VM = _car_config()
  assert lac.inster_angle_pi and lac.inster_mpc is not None
  if not coop:
    lac.inster_coop.enabled = False
  return lac, VM


def drift(v_kmh: float, torque: float, coop: bool = True, t_end: float = T10) -> tuple[float, float]:
  """y toward the driver's side (m) after T4 and t_end seconds of a constant resting torque on a straight road"""
  lac, VM = make(coop)
  CP = interfaces[HYUNDAI.HYUNDAI_INSTER].get_non_essential_params(HYUNDAI.HYUNDAI_INSTER)
  CCP = CarControllerParams(CP)
  VM.update_params(1.0, 15.55)
  lat_delay = 0.2 + LAT_SMOOTH_SECONDS
  lac.extension.update_lateral_lag(lat_delay - LAT_SMOOTH_SECONDS)
  VP = log.VehicleParameters.new_message()
  v = v_kmh / 3.6
  a = 0.0
  pipe = deque([0] * DELAY, maxlen=DELAY)
  psi = y = 0.0
  cnt = 0
  angle_prev = None
  y4 = None
  k_on = int(1.0 / DT_CTRL)
  for k in range(k_on + int(t_end / DT_CTRL)):
    t = (k - k_on) * DT_CTRL
    tq = 0.0 if t < 0 else torque * min(t / RAMP, 1.0)  # + left
    cnt = min(max(cnt + (1 if abs(tq) > CCP.STEER_THRESHOLD else -1), 0), 11)
    kappa = a / v ** 2
    angle = math.degrees(VM.get_steer_from_curvature(-kappa, v, 0.0))
    rate = 0.0 if angle_prev is None else (angle - angle_prev) / DT_CTRL
    angle_prev = angle
    CS = car.CarState.new_message()
    CS.vEgo = v
    CS.steeringAngleDeg = angle
    CS.steeringRateDeg = rate
    CS.steeringPressed = cnt > 5
    CS.steeringTorque = float(tq)
    req, _, _ = lac.update(True, CS, VM, VP, False, 0.0, None, False, lat_delay)
    new = int(round(req * CCP.STEER_MAX))
    applied_now = apply_driver_steer_torque_limits(new, pipe[-1], tq, CCP)
    cmd_eps = pipe[0]
    pipe.append(applied_now)
    a_ss = ff_table_inverse(-(cmd_eps + K_DR * tq), v)
    a += (a_ss - a) * DT_CTRL / TAU_A
    psi += v * (a / v ** 2) * DT_CTRL
    y += v * psi * DT_CTRL
    if y4 is None and t >= T4 - 1e-9:
      y4 = -y  # + left torque moves y (+ right) negative: toward the hand = -y
  return y4, -y


CASES = [(v, tq) for v in (50, 100) for tq in (40, 60, 100, 120)]


def test_setting_default_on_and_read():
  params = Params()
  params.remove(COOP_PARAM)
  assert params.get(COOP_PARAM, return_default=True) is True
  assert il.InsterDriverCooperation(DT_CTRL).enabled is True
  lac, _ = make(True)
  assert lac.inster_coop.enabled is True
  params.put_bool(COOP_PARAM, False, block=True)
  lac_off, _ = _car_config()
  assert lac_off.inster_coop.enabled is False
  params.remove(COOP_PARAM)


def test_setting_off_factors_exactly_one():
  co = il.InsterDriverCooperation(DT_CTRL, enabled=False)
  for k in range(500):
    tq = 200.0 * math.sin(k * 0.05)
    co.update(tq, abs(tq) > 150, 0.3 * math.cos(k * 0.03), 0.01 * math.sin(k * 0.07), 0.4)
    assert co.p_scale == 1.0 and co.i_scale == 1.0 and co.g_out == 1.0 and co.g == 1.0 and co.g_i == 1.0


@pytest.mark.parametrize('v_kmh,torque', CASES)
def test_resting_hand_drift_bounded(v_kmh, torque):
  y4, y10 = drift(v_kmh, torque, True)
  key = (v_kmh, torque)
  print(f"drift on  {v_kmh:3d} km/h {torque:5.0f} raw: 4 s {y4:6.3f} m, 10 s {y10:6.3f} m")
  if key in TODAY_ON:
    b4, b10 = TODAY_ON[key]
    assert y4 <= 1.1 * b4 + 0.05 and y10 <= 1.1 * b10 + 0.05
  assert y4 >= -0.05  # toward the hand, not away from it


@pytest.mark.parametrize('v_kmh,torque', CASES)
def test_setting_off_drifts_no_more_than_on(v_kmh, torque):
  y4_on, y10_on = drift(v_kmh, torque, True)
  y4, y10 = drift(v_kmh, torque, False)
  print(f"drift off {v_kmh:3d} km/h {torque:5.0f} raw: 4 s {y4:6.3f} m, 10 s {y10:6.3f} m")
  key = (v_kmh, torque)
  if key in TODAY_OFF:
    b4, b10 = TODAY_OFF[key]
    assert y4 <= 1.1 * b4 + 0.05 and y10 <= 1.1 * b10 + 0.05
  assert y4 <= y4_on + 1e-6 and y10 <= y10_on + 1e-6
