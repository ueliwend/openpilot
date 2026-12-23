"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Hyundai Inster steering candidates for sunnypilot's torque controller v0 (latcontrol_torque_v0.py). Experimental, Inster only,
each behind its own switch (on by default since 10 Nov 2026: params_keys.h, filled at manager start; unset = off). The switches
are read by v0, never here: this module only holds pure functions
and a small stateful filter class.

  * Speed feed-forward table (switch InsterSpeedFeedforward): ff_torque() gives the steering command the Inster needs to hold a
    lateral acceleration at a given speed, from a measured table, instead of v0's single linear factor. v0 uses it only for its
    feed-forward, expressed back in lateral-acceleration units (ff_lat_accel_equivalent), so P, I, the limits and the output
    conversion stay linear. With any Inster switch on, v0's lateral-acceleration factor is fixed at F0 (learner ignored for the
    factor, see INSTER_FIXED_FACTOR below); the table is read without any factor scaling.
  * Stiction friction term (switch InsterStictionFriction): InsterStictionFriction replaces v0's get_friction(). It pushes the wheel
    in the direction the plan wants it to move, smoothly (no dead zone, no hysteresis), with an amplitude matched to the Inster's
    measured steering friction, and lets go of the held torque early when the plan starts to unwind.
  * Steering-angle PI "F" (switch InsterAngleErrorPI): InsterAnglePI replaces only v0's P and I. They act on the steering-wheel
    angle error (rad) with gains that are quadratic in speed, and the integrator runs from standstill. Feed-forward, limits and output
    conversion stay v0's. Tuned and checked in the closed-loop simulator only with both switches above on.
    Controller type (param InsterLateralController, effective only with InsterAngleErrorPI on): PI (gains PI-30Oct) or PID
    (gains PID-30Oct = PI + D on the measured wheel-angle rate; G6 / P6 until 30 Oct 2026); PID by default since 10 Nov 2026
    (params_keys.h), unset = PI. Option 5 (InsterSoftSmallErrorP, with
    InsterAngleErrorPI on, either type; fitted for the PID): P scaled by sigma, softer for small errors on straights, stronger in curves (soft_p_sigma).

  * Torque cap (no switch): the Inster's steering command is capped at 409 raw (opendbc values.INSTER_STEER_MAX, the highest the
    owner's steering unit took without a fault, 23 Oct 2026), which is also its full scale: actuators.torque 1.0 = 409 raw since A7
    (12 Nov 2026; before: 1.0 = 384 raw with the controllers' output limit at 409 / 384). Every lateral controller keeps openpilot's
    output limit 1.0 (LatControl.steer_max), the car side caps at 409.
  * Request ceiling (no switch): max_lateral_accel_no_roll, 3.3 m/s^2 for the Inster instead of openpilot's 3.0.

Units and signs: commands in raw LKAS11 units (full scale STEER_MAX_RAW = 409 = actuators.torque 1.0) or as a fraction of full torque;
v0's internal sign convention (+ = right turn), the convention of v0's setpoint, measurement and output before its final negation.
Derived offline from the owner's logs (step 1, 21 Oct 2026; open-loop replays and the closed-loop steering simulator).
Nothing here is validated on the car.
"""
import math
from types import MappingProxyType

from opendbc.car.hyundai.values import CAR, INSTER_STEER_DELTA_DOWN, INSTER_STEER_DELTA_UP, INSTER_STEER_MAX, CarControllerParams
from opendbc.car.lateral import apply_driver_steer_torque_limits
from openpilot.common.pid import PIDController

# Full-scale command (raw per actuators.torque 1.0): the car's own conversion, opendbc's STEER_MAX for the Inster (= its cap 409 since
# A7, 12 Nov 2026; 384 before). The table and the friction amplitudes are raw values and do not depend on it; F0 does (per full scale).
# test_inster_lateral.py measures the car's raw per 1.0 through CarInterface.apply and checks that it equals this.
STEER_MAX_RAW = float(INSTER_STEER_MAX)

# The Inster's switches (params; on by default since 10 Nov 2026 (params_keys.h, filled at manager start), unset = off; changeable
# only offroad, ignored while NNLC is enabled). With any of them on, the Lateral Jerk Torque Controller is switched off.
INSTER_SWITCHES = ("InsterStictionFriction", "InsterSpeedFeedforward", "InsterAngleErrorPI")
# Controller-type selector of InsterAngleErrorPI (same rules; alone it changes nothing, so it is not one of INSTER_SWITCHES):
# 0 = PI (gains G6), 1 = PID (gains P6); PID by default since 10 Nov 2026 (params_keys.h, filled at manager start), unset = PI.
# One option per controller type (owner, 29 Oct 2026); gain set G2 is no longer
# selectable. It replaces the gain-set selector InsterAngleErrorPIGains (28 Oct 2026: 0 = G2, 1 = G6, 2 = P6), which in turn replaced
# the bool InsterAngleErrorPIG6 (27 Oct 2026, G6 only). params_migration turns both into this one (G2 / G6 -> PI, P6 -> PID) and
# removes them; until then angle_lateral_controller() reads the gain-set selector as a fallback (the G6 bool means PI either way).
LATERAL_CONTROLLER_PARAM = "InsterLateralController"
LATERAL_PI, LATERAL_PID = 0, 1
ANGLE_PI_GAINS_PARAM = "InsterAngleErrorPIGains"   # legacy selector, read only by the migration and the fallback
ANGLE_PI_GAINS_LEGACY_P6 = 2                       # its value for P6 (0 = G2 and 1 = G6 both mean PI now)
ANGLE_PI_G6_SWITCH = "InsterAngleErrorPIG6"        # legacy bool, read only by the migration
# Option 5 of InsterAngleErrorPI (same rules; alone it changes nothing, so it is not one of INSTER_SWITCHES): soft small-error P
SOFT_P_PARAM = "InsterSoftSmallErrorP"

# Highest planned lateral acceleration without roll (m/s^2) for the Inster, instead of openpilot's 3.0 (drive_helpers
# MAX_LATERAL_ACCEL_NO_ROLL); used by controlsd's clip_curvature. Owner's choice for the higher torque; route 0000007f at 409: held
# 3.1-3.45 at 40-60 km/h without the command limiting (LOG), estimated 3.13-3.26 above 60 km/h (EST, unverified).
INSTER_MAX_LATERAL_ACCEL_NO_ROLL = 3.3


def is_inster(CP) -> bool:
  """True for the Hyundai Inster (Casper Electric) fingerprint."""
  return CP is not None and CP.carFingerprint == CAR.HYUNDAI_INSTER


def any_inster_switch(params) -> bool:
  return any(params.get_bool(k) for k in INSTER_SWITCHES)


def max_lateral_accel_no_roll(CP, default: float) -> float:
  """Highest planned lateral acceleration without roll (m/s^2): INSTER_MAX_LATERAL_ACCEL_NO_ROLL for the Inster, else the default."""
  return INSTER_MAX_LATERAL_ACCEL_NO_ROLL if is_inster(CP) else default


# ---------------------------------------------------------------------------------------------------------------------------------
# Speed feed-forward table (step 1 curve study, candidate "b-ff"; LOG: ten drives 14-21 Oct 2026).
# Steering command (raw) needed for a gravity-adjusted lateral acceleration |a| (m/s^2) at speed v. Odd in a, bilinear (linear between
# the nodes in v, then in a), clamped at the outer speed rows (22 km/h below, 111 km/h above) and at 3.5 m/s^2.
A_NODES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5)       # m/s^2
V_NODES = tuple(x / 3.6 for x in (22.0, 32.0, 48.0, 76.0, 111.0))          # m/s
CMD_RAW = (                                                                # rows: V_NODES, columns: A_NODES
  (0.0, 22.100, 47.300, 96.300, 174.100, 270.900, 313.500, 366.400, 409.000, 409.000, 409.000),   # 22 km/h
  (0.0, 22.100, 47.300, 94.900, 141.200, 169.700, 203.400, 303.800, 362.600, 407.400, 409.000),   # 32 km/h
  (0.0, 19.600, 47.300, 94.900, 130.000, 164.200, 194.100, 254.900, 315.100, 360.100, 388.100),   # 48 km/h
  (0.0, 19.600, 40.000, 62.400, 99.400, 126.700, 155.700, 239.800, 298.900, 336.200, 365.900),    # 76 km/h
  (0.0, 19.600, 39.200, 59.600, 86.400, 112.400, 143.800, 237.000, 296.100, 331.000, 358.000),    # 111 km/h
)
# 20 Nov 2026 (owner's go for the feed-forward table only): the table of the joint summer + winter refit over 112 drives (19 Nov 2026,
# fit d32: the method of fit d31 with the drives up to 17 Nov 2026 added, among them the first long winter drives at 60-125 km/h,
# 14 Nov 2026; winter factor k_w = 0.911; the table is the fit's shared shape, the summer reference k = 1) times the factor s = 1.00:
# every cell is the joint-fit cell as fitted (0.1 raw; inster-dev tools/fit/ff_joint/d32/table_joint.json, sha256 8d4313cb3a76...).
# Raw units (LKAS11), so the cells do not depend on the full scale (1.0 = 409 raw); as a fraction of full scale a cell is cell / 409.
# The feed-forward still tops out at 409 raw, the steering limit (INSTER_STEER_MAX), unchanged: in the 22 km/h row from 2.5 m/s^2 as
# before, in the 32 km/h row now only at 3.5 m/s^2 (407.4 at 3.0 m/s^2, 409 before); 388.1 / 365.9 / 358.0 at 48 / 76 / 111 km/h.
# Against the table before (below): 45 of the 50 non-zero cells change (34 lower, 11 higher), by -2.9 ... +4.6 %, -9.3 ... +10.4 raw
# (most at 2.0 m/s^2: 22 km/h -9.3, 76 km/h -7.1, 111 km/h +10.4); mostly lower up to 76 km/h, higher at 111 km/h up to 2.5 m/s^2.
# The refit is driven by the winter drives (it fits winter better and summer slightly worse). Only the table changed with that commit
# (and the version bit that marks it, 16384, ANGLE_PI_VERSION_FF_TABLE_D32_BIT below): the MPC parameter set (MPC 16 Nov, MPC_PARAMS
# below) and every other value stayed as they were. That set was fitted on the table before (d31 x 1.00); it is not refitted on this one.
# SIM / offline only, not validated on the car.
# 16 Nov 2026 - 20 Nov 2026 (joint summer + winter refit over 34 drives of 10 Nov 2026, fit d31, k_w = 0.899, times s = 1.00; inster-dev
# tools/fit/ff_joint/d31/table_joint.json, sha256 4c1ed393bd98...; top 409 raw in the 22 and 32 km/h rows; the table the MPC parameter
# set MPC 16 Nov below was fitted and scored on in the simulator; no version bit of its own, told by the build):
#   (0.0, 22.600, 47.900, 98.600, 174.800, 270.900, 316.000, 375.700, 409.000, 409.000, 409.000),   # 22 km/h
#   (0.0, 22.600, 47.900, 97.500, 142.800, 172.700, 208.300, 306.700, 366.400, 409.000, 409.000),   # 32 km/h
#   (0.0, 19.200, 47.900, 97.500, 133.900, 166.500, 196.400, 258.500, 316.200, 362.000, 389.600),   # 48 km/h
#   (0.0, 19.200, 40.100, 64.100, 97.900, 126.500, 157.200, 246.900, 302.000, 338.200, 368.100),    # 76 km/h
#   (0.0, 19.200, 38.000, 57.600, 85.000, 112.700, 143.300, 226.600, 293.500, 331.300, 360.300),    # 111 km/h
# 11 Nov 2026 - 16 Nov 2026 (the shape of the joint refit over 29 drives of 9 Nov 2026, fit d30, k_w = 0.897, times s = 0.95, the
# compromise between summer (k = 1) and winter (k ~ 0.9); every cell the exact product (0.001 raw) of the joint-fit cell and 0.95; top
# 409 x 0.95 = 388.55 raw; the table the parameter set MPC 11 Nov was fitted and scored on in the simulator):
#   (0.0, 21.470, 45.315, 92.340, 165.680, 257.450, 299.915, 356.820, 388.550, 388.550, 388.550),   # 22 km/h
#   (0.0, 21.470, 45.315, 92.340, 135.660, 164.065, 198.075, 291.270, 348.650, 388.550, 388.550),   # 32 km/h
#   (0.0, 18.335, 45.315, 92.340, 127.300, 158.080, 186.485, 245.670, 300.200, 344.375, 370.405),   # 48 km/h
#   (0.0, 18.335, 37.810, 60.990, 93.385, 120.460, 149.340, 235.220, 287.280, 322.050, 351.215),    # 76 km/h
#   (0.0, 18.335, 36.100, 54.815, 81.035, 107.635, 137.085, 217.550, 279.775, 315.590, 343.520),    # 111 km/h
# 11 Nov 2026: ONE table for summer and winter (owner). The table of 7 Nov 2026 (26-drive refit, below) was replaced by it.
# 7 Nov 2026 - 11 Nov 2026 (fb352a1):
#   (0.0, 22.6, 48.9, 102.1, 183.3, 275.8, 321.2, 387.9, 409.0, 409.0, 409.0),   # 22 km/h  (data-driven to 1.5 m/s^2)
#   (0.0, 22.6, 48.9, 96.9, 139.9, 167.6, 201.0, 303.3, 370.6, 409.0, 409.0),    # 32 km/h  (data-driven to 2.5)
#   (0.0, 19.1, 48.9, 96.9, 130.6, 166.0, 201.0, 253.9, 315.0, 360.4, 389.7),    # 48 km/h  (data-driven to 3.0)
#   (0.0, 19.1, 39.8, 63.8, 96.0, 123.1, 155.9, 239.7, 299.1, 337.2, 367.7),     # 76 km/h  (data-driven to 1.5)
#   (0.0, 19.1, 38.3, 56.3, 80.6, 110.2, 145.5, 228.6, 291.7, 328.3, 357.9),     # 111 km/h (data-driven to 1.0)
# 7 Nov 2026: the whole table is replaced by the joint refit over 26 drives (6 Nov 2026; the 25 drives of the earlier refits plus route
# 000000e5), the owner's rule applied to the whole table (half a sigma): 30 cells moved by more than 0.5 sigma (torque space; 32 by the
# raw-unit sigma), at most 2.2 sigma (22 km/h @ 1.25 m/s^2), so every cell follows the refit. Joint fit over all cells: a physical prior
# surface T = a (c1 + c2 / v^2)(1 - c3 a), a smoothness penalty and a robust (Student-t) fit of the logged torque-map points; cells beyond
# the data (right of the annotations above) equal the prior surface, every cell <= 409. Values as fitted (0.1 raw), the same table the
# MPC parameter set below was fitted on. Largest changes against the table before: 22 km/h @ 0.75-1.5 m/s^2 lower by 13-31 raw
# (115.0 / 210.6 / 303.8 / 352.2 -> 102.1 / 183.3 / 275.8 / 321.2), 32 km/h @ 1.5 233.4 -> 201.0, 48 km/h @ 1.0-1.5 higher by 9-18 raw,
# the high-acceleration cells at 48-111 km/h lower by up to 62 raw (prior-driven). The lowest row stays at 22 km/h (lower speeds are
# clamped to it); a row below it is not decided. F0 and the fixed factor unchanged.
# Before 7 Nov 2026 (table b7704b3, c19a1b0):
#   (0.0, 23.0, 51.0, 115.0, 210.6, 303.8, 352.2, 409.0, 409.0, 409.0, 409.0),   # 22 km/h
#   (0.0, 23.0, 48.0, 97.8, 136.8, 175.2, 233.4, 314.7, 387.2, 409.0, 409.0),    # 32 km/h
#   (0.0, 21.1, 48.0, 95.4, 121.8, 150.6, 183.0, 267.9, 328.0, 396.8, 409.0),    # 48 km/h
#   (0.0, 19.8, 39.0, 67.9, 97.9, 130.3, 168.6, 267.9, 328.0, 396.8, 409.0),     # 76 km/h
#   (0.0, 19.8, 38.8, 57.7, 85.2, 115.8, 154.0, 251.0, 318.6, 389.9, 409.0),     # 111 km/h
# Its history:
# 30 Oct 2026, owner's rule: a cell follows the refit over all drives whenever the refit moves it by more than its uncertainty (1 sigma
# of the node bootstrap; no per-drive support, no holds). 22-drive refit after route 000000af (t2_table409), all six cells lower:
#   22 km/h @ 0.5 / 0.75 / 1.0 m/s^2: 57.1 / 142.4 / 250.6 -> 51.0 / 115.0 / 210.6  (sigma_BS 4.0 / 24.0 / 21.9, sigma_JK 2.1 / 11.5 / 22.4)
#   32 km/h @ 0.75 / 1.25 / 1.5 m/s^2: 108.6 / 190.6 / 242.5 -> 97.8 / 175.2 / 233.4 (sigma_BS 6.6 / 7.2 / 7.2, sigma_JK 4.3 / 11.8 / 13.6)
# 32@0.75 mixes crossfall points (near-straight, roll-driven, about 60 raw) and cornering points (about 110 raw). The 22 km/h row's
# slope ratio 0.5->0.75 over 0.25->0.5 is now 2.29 (test_smooth_in_lateral_accel limit 2.5).
# 26 Oct 2026, twenty-drive refit after route 000000a1: 32 km/h @ 1.0 m/s^2 146.2 -> 136.8; 48 km/h @ 1.0 / 1.25 / 1.5 m/s^2
# 116.1 / 141.7 / 168.6 -> 121.8 / 150.6 / 183.0. Change 1.3-1.8 sigma by the refit's block bootstrap, about 1 sigma by leave-one-drive-out;
# the 48 km/h move comes from that route alone (the refit without it equals the table). F0 and the clip unchanged: the filtered learned
# factor that controlsd passes ranged 2.68-3.06 since 22 Oct (scale F0 / factor 0.914-1.045), inside the clip.
# 23 Oct 2026: the 13 cells that were pinned at the old cap of 384 now run up to the new cap of 409 (torque-map extension of the owner's
# route 0000007f at the 409 cap; agents/r7f_tmap/ff_table_409.json); every cell <= INSTER_STEER_MAX (tested). Raw units (LKAS11), so
# the cells do not depend on the full scale (1.0 = 384 raw until A7, 1.0 = 409 since).
# 30 Oct 2026 (owner's go for the over-turn fix, step 2): the table is no longer scaled by the learned factor. It was read at |a| x F0 /
# factor (clipped +-15 %), but the table is fitted on a physical axis (EPS torque against v x yaw minus the gravity term; no factor), the
# hands-off torque of the drives does not fall with a higher learned factor (LOG: correlation +0.22 / +0.66 at 32 km/h @ 0.5 / 48 km/h
# @ 0.75 m/s^2 over 10-14 drives, factor 2.60-3.70), and the factor is learned from the car's own commands with this table in the loop.
# At the factor 2.60 the learner gave after its reset with the 29 Oct update, the table was read 7.7 % high (over-turning at 15-30
# km/h, drive 000000af), and P / I / D torque was 7.7 % above the simulator's (the factor swing seen, 2.60-3.70, spans +8 % to -24 %).
# F0 is now the single conversion constant of the whole Inster path (INSTER_FIXED_FACTOR).
# 12 Nov 2026 (A7, full scale 1.0 = 409 raw): F0 = 2.8 per 384 raw re-expressed per 409 raw (2.8 x 409 / 384 = 2.98229), the same
# m/s^2 per raw command unit (2.8 / 384) as the simulator's value.
F0 = 2.8 * STEER_MAX_RAW / 384.0  # m/s^2 per unit torque (1.0 = STEER_MAX_RAW raw): the Inster path's fixed lateral-acceleration factor


def _table_speed_cell(v_ego: float) -> tuple[int, float]:
  """the table's speed row j and weight w at v_ego (m/s): linear between V_NODES[j] and V_NODES[j + 1], clamped at the outer rows"""
  vn = V_NODES
  if v_ego <= vn[0]:
    return 0, 0.0
  if v_ego >= vn[-1]:
    return len(vn) - 2, 1.0
  j = 0
  while v_ego >= vn[j + 1]:
    j += 1
  return j, (v_ego - vn[j]) / (vn[j + 1] - vn[j])


def _row_blend(x0: float, x1: float, w: float) -> float:
  """one table cell blended between two speed rows (weight w on x1): (1 - w) x0 + w x1, kept inside [min(x0, x1), max(x0, x1)] and
  exactly the cell where the two rows hold the same value. The plain expression can round to 1 ulp above the larger cell (409.0 and
  409.0 at w = 0.5 give 409.00000000000006 at some speeds), and a table value above its largest cell is above the steering cap."""
  if x0 == x1:
    return x0
  y = (1.0 - w) * x0 + w * x1
  lo, hi = (x0, x1) if x0 < x1 else (x1, x0)
  return lo if y < lo else (hi if y > hi else y)


def _table_top_raw(j: int, w: float) -> float:
  """the table's top (raw) at the speed cell (j, w): its value on the plateau. ff_table_top, ff_table_inverse and table_raw use this
  one expression, so a command read off the plateau is recognised as the plateau exactly (12 Nov 2026, A7: the table is read in raw
  units; before, it was read as a fraction of 384 and multiplied back, and the plateau test missed 15 % of plateau commands at 32-111
  km/h). The blend never exceeds the table's largest cell, so a top of 409 stays 409.0 and the clip to the cap (MPC_RAMP_CAP) leaves
  a plateau command unchanged: the test cannot miss it (A7 plateau fix, 12 Nov 2026; before: 409.00000000000006 > the clipped 409.0)."""
  return _row_blend(CMD_RAW[j][-1], CMD_RAW[j + 1][-1], w)


def table_raw(a_abs: float, v_ego: float) -> float:
  """|a| (m/s^2, >= 0) and speed (m/s) -> steering command (raw, >= 0). Bilinear: linear in v between the rows, then linear in a."""
  j, w = _table_speed_cell(v_ego)
  t0, t1 = CMD_RAW[j], CMD_RAW[j + 1]
  an = A_NODES
  if a_abs >= an[-1]:
    return _table_top_raw(j, w)
  if a_abs <= 0.0:
    return 0.0
  i = 0
  while a_abs >= an[i + 1]:
    i += 1
  c0 = _row_blend(t0[i], t1[i], w)
  c1 = _row_blend(t0[i + 1], t1[i + 1], w)
  return c0 + (c1 - c0) * (a_abs - an[i]) / (an[i + 1] - an[i])


def table_torque(a_abs: float, v_ego: float) -> float:
  """|a| (m/s^2, >= 0) and speed (m/s) -> torque fraction of full scale (table_raw / STEER_MAX_RAW)."""
  return table_raw(a_abs, v_ego) / STEER_MAX_RAW


def ff_raw(lateral_accel: float, v_ego: float) -> float:
  """Feed-forward command (raw, signed like lateral_accel) for a gravity-adjusted lateral acceleration (m/s^2): the table, odd in the
  acceleration, no factor scaling."""
  if lateral_accel > 0.0:
    return table_raw(lateral_accel, v_ego)
  if lateral_accel < 0.0:
    return -table_raw(-lateral_accel, v_ego)
  return 0.0


def ff_torque(lateral_accel: float, v_ego: float) -> float:
  """Feed-forward torque (fraction of full torque, signed like lateral_accel): ff_raw / STEER_MAX_RAW."""
  return ff_raw(lateral_accel, v_ego) / STEER_MAX_RAW


def ff_lat_accel_equivalent(lateral_accel: float, v_ego: float, lat_accel_factor: float) -> float:
  """The table's feed-forward in v0's lateral-acceleration units (factor x torque) for v0's factor in use (INSTER_FIXED_FACTOR on the
  Inster path, as stored in v0's torque parameters): v0's linear torque_from_lateral_accel (/ factor) then returns exactly the table
  torque for the feed-forward part. The factor only converts units; it does not scale the table query."""
  return lat_accel_factor * ff_torque(lateral_accel, v_ego)


# v0's lateral-acceleration factor while any Inster switch is in force (learned latAccelFactor ignored for the factor; latAccelOffset and
# friction from the learner are kept): P / I / D -> torque, the output limits, the feed-forward and the stiction term all use it, as the
# closed-loop simulator always did. Other cars and the Inster with every switch off keep the learner.
INSTER_FIXED_FACTOR = F0


# ---------------------------------------------------------------------------------------------------------------------------------
# Stiction friction term (step 1 closed-loop set F_a15_b65_w4p5_lo9, "lo9"; amplitudes from 1,124 logged stand-then-move events).
FRICTION_A = 15.0                  # raw: amplitude at zero held torque
FRICTION_B_IN = 0.1                # raw per raw of held torque, when pushing further in the direction already held
FRICTION_B_OUT = 0.65              # raw per raw of held torque, when releasing or unwinding (plan-led exits need ~8 + 0.67 x held, LOG)
FRICTION_MAX = 200.0               # raw: amplitude cap
HELD_H0 = 10.0                     # raw: smooth |held torque|: hs = sqrt(h^2 + h0^2) - h0
HELD_TAU = 0.3                     # s: low-pass of the controller's own output torque (the held torque h)
SHAPE_W = 4.5                      # deg/s: width of the smooth sign at >= 50 km/h ...
SHAPE_W_LOW = 9.0                  # deg/s: ... widening to this at <= 30 km/h (linear in between)
SHAPE_W_BP = (8.33, 13.89)         # m/s: 30 and 50 km/h
ERROR_TAU = 1.0                    # s: the steering-wheel angle error counts as a wheel rate of error / ERROR_TAU
INTENT_TAU = 0.05                  # s: low-pass of the intended wheel rate x
FADE_BETA = 0.5                    # share of the amplitude that fades once the wheel moves
FADE_RATE = 10.0                   # deg/s: |steering rate| at which the fading share is halved
FADE_TAU = 0.1                     # s: low-pass of |steering rate|


class InsterStictionFriction:
  """Stiction friction term for v0, one update() per controlsd step (dt). Returns raw command units, + = right (v0-internal); v0 adds
  it to its feed-forward as term / STEER_MAX_RAW x latAccelFactor, so the torque it adds does not depend on the learned factor.

    x  = LP_INTENT_TAU( (theta_future - theta_now) / lat_delay + (theta_now - theta_measured) / ERROR_TAU )   intended wheel rate, deg/s
    s  = sign(x) (1 - exp(-(x / w)^2))                  smooth sign: value and slope 0 at x = 0, no dead zone, |s| < 1
    h  = LP_HELD_TAU(own last output, raw);  hs = sqrt(h^2 + h0^2) - h0
    F  = min(FRICTION_MAX, FRICTION_A + (FRICTION_B_IN if x h > 0 else FRICTION_B_OUT) hs)
    g  = 1 / (1 + (LP_FADE_TAU(|steering rate|) / FADE_RATE)^2)
    term = F s ((1 - FADE_BETA) + FADE_BETA g)
  theta_*: steering-wheel angles (deg, + right) of the curvature planned for t + lat_delay (the desired curvature now), of the
  curvature requested lat_delay ago (the plan for now) and of the measured curvature (roll-compensated, like v0's measurement).
  No latches or switching states: only first-order low-pass filters; F switches between its in / out slopes only where s and its
  slope are 0 (x = 0) or where both slopes give the same value with zero slope (h = 0). reset() clears the filters; the first update
  after it starts each filter at its input (settled), as the closed-loop simulator does at the start of each active stretch."""

  def __init__(self, dt: float):
    self.dt = dt
    self.alpha_x = dt / (INTENT_TAU + dt)
    self.alpha_h = dt / (HELD_TAU + dt)
    self.alpha_om = dt / (FADE_TAU + dt)
    self.inv_tau_e = 1.0 / ERROR_TAU
    self.h0_sq = HELD_H0 * HELD_H0
    self.reset()

  def reset(self) -> None:
    self.initialized = False
    self.x = 0.0     # low-passed intended wheel rate (deg/s)
    self.h = 0.0     # low-passed held torque (raw)
    self.om = 0.0    # low-passed |steering rate| (deg/s)

  def update(self, v_ego: float, theta_future: float, theta_now: float, theta_measured: float, lat_delay: float,
             steer_rate_abs: float, last_output_raw: float) -> float:
    x_raw = (theta_future - theta_now) / (lat_delay if lat_delay > self.dt else self.dt) + (theta_now - theta_measured) * self.inv_tau_e
    rate = abs(steer_rate_abs)
    if not self.initialized:
      self.x, self.h, self.om = x_raw, last_output_raw, rate
      self.initialized = True

    self.x += self.alpha_x * (x_raw - self.x)
    x = self.x
    if v_ego >= SHAPE_W_BP[1]:
      w = SHAPE_W
    elif v_ego <= SHAPE_W_BP[0]:
      w = SHAPE_W_LOW
    else:
      w = SHAPE_W_LOW + (SHAPE_W - SHAPE_W_LOW) * (v_ego - SHAPE_W_BP[0]) / (SHAPE_W_BP[1] - SHAPE_W_BP[0])
    if x == 0.0:
      s = 0.0
    else:
      q = x / w
      s = 1.0 - math.exp(-q * q)
      if x < 0.0:
        s = -s

    self.h += self.alpha_h * (last_output_raw - self.h)
    h = self.h
    hs = math.sqrt(h * h + self.h0_sq) - HELD_H0
    amplitude = FRICTION_A + (FRICTION_B_IN if x * h > 0.0 else FRICTION_B_OUT) * hs
    if amplitude > FRICTION_MAX:
      amplitude = FRICTION_MAX

    self.om += self.alpha_om * (rate - self.om)
    g = self.om / FADE_RATE
    g = 1.0 / (1.0 + g * g)
    return amplitude * s * ((1.0 - FADE_BETA) + FADE_BETA * g)


# ---------------------------------------------------------------------------------------------------------------------------------
# Steering-angle PI "F" (switch InsterAngleErrorPI; the owner's 6-parameter controller, set "recommended_F" of the 23 Oct 2026 search in
# the closed-loop steering simulator, SIM only: 9 drives x 8 plant variants x 2 seeds, on top of v0 with both switches above at 409).
# Since 29 Oct 2026 it runs one of two controller types in place of F's gains: PI or PID (gains PI-30Oct / PID-30Oct since 30 Oct 2026,
# G6 / P6 before), all below. It
# replaces only v0's P and I (and adds D with the PID):
#   e  = delta_plan - delta_meas   steering-wheel angle error, rad, + right (v0-internal sign)
#        delta_plan = wheel angle the plan's curvature needs (inverse vehicle model: steer ratio, slip factor, roll),
#        delta_meas = steeringAngleDeg - learned angleOffsetDeg.
#        The vehicle model is linear in the angle, so e = R(v) x (desired curvature - measured curvature) with
#        R(v) = VM.get_steer_from_curvature(1.0, v, 0.0) (rad per 1/m) and v0's roll-compensated measured curvature (angle_error()).
#   p  = kp(v) e,   i += ki(v) e dt   (v = vEgo in m/s; p and i in v0's lateral-acceleration units, m/s^2; kp, ki quadratic in v,
#   clipped at >= 0, no speed hold above 130 km/h (owner's choice))
# The integrator runs from standstill; it freezes while steeringPressed or when the car-side limiter (cap, 3 / 6 raw ramp, driver rule)
# held the last request back in the direction of this step's update (since 29 Oct 2026, see freeze_angle_integrator below; before:
# controlsd's steer_limited_by_safety flag in both directions), and it is reset whenever lateral control is inactive (v0 keeps its own
# integrator, but F's can be wound at low speed, which v0's cannot: without the reset it would come back as a command towards the old
# curve on re-engagement).
# Anti-windup and output clip are common/pid.py's (InsterAnglePI is a PIDController with these gains).
# Logs (controlsState.lateralControlState.torqueState) with F on: version = angle_pi_log_version(): PI 64105, PID 80106, with option 5
# 72105 / 88106 for the gain sets PI-30Oct / PID-30Oct (base 105 / 106 + 1000 x mask bits; bit 64 = the freeze rule since 29 Oct 2026),
# and with the fixed factor F0 (bit 256, since 30 Oct 2026, no learner factor) base + 1000 x (64 | 256): PI 320105, PID 336106, with
# option 5 328105 / 344106; 29 Oct 2026 with G6 / P6: 64103 / 80104 / 72103 / 88104; drives before the freeze rule: 103 / 16104 /
# 8103 / 24104 (v0 logs 0, the upstream controller 1; older drives: 100 / 101 F, 102 G2); error stays
# v0's lateral-acceleration error (setpoint - measurement, m/s^2), p / i / d / f are in m/s^2 as in v0 (d is 0 except with the PID).
# F's own error is e = p / kp(vEgo) (rad, + right; kp of the gain set in force, > 0 at every speed the car drives), or recomputed from
# carState steeringAngleDeg, liveParameters
# angleOffsetDeg / roll / steerRatio / stiffnessFactor and controlsState desiredCurvature with angle_error() (with option 5, version
# bit 8: p / kp = sigma e; use angle_error()).
# History, for reading older logs (no longer selectable since 29 Oct 2026): version 100 = F (kp 4.3447 + 0.40366 v - 0.0072954 v^2,
# ki 0.93525 + 0.27948 v - 0.0057456 v^2) until 26 Oct 2026, 101 = F with controlsd's crawl plan (crawl_plan_curvature), 102 = gains G2
# (kp 3.17477 + 0.606402 v - 0.0119531 v^2, ki 0.93525 + 0.329782 v - 0.00677043 v^2; Nelder-Mead group 2, objective v5), 8102 = G2
# with option 5.
# Gains G6 = the PI (27 Oct 2026, SIM only; controller type PI): Nelder-Mead group 2, objective v6 (owner 27 Oct: no
# 'getting worse' penalties), project doc claude/inster-steering-simulator.md. Less P and more I than G2 at 10-130 km/h. The search's
# coefficients rounded to 6 significant digits (gains within 6e-6 relative up to 160 km/h). Clipped at >= 0 as G2: ki reaches 0
# above 176.7 km/h, kp only above 233 km/h. kp 3.42 / 4.50 / 8.02 / 9.24 / 7.54, ki 0.94 / 2.10 / 5.54 / 5.52 / 2.04 at
# 0 / 10 / 55 / 115 / 160 km/h.
ANGLE_PI_G6_KP = (3.4164, 0.410763, -0.00715263)
ANGLE_PI_G6_KI = (0.93525, 0.44623, -0.00948069)
ANGLE_PI_G6_LOG_VERSION = 103
# Gains P6 = the PID (27 Oct 2026, SIM only; controller type PID): PID candidate of the Nelder-Mead group-2 search, objective v6 (project doc
# claude/inster-steering-simulator.md). P and I as G2 / G6, plus D on the measured wheel angle (rad, + right; v0's roll-compensated
# measured curvature x R(v), the quantity e is built from; = -radians(steeringAngleDeg - angleOffsetDeg) minus a roll-compensation
# term that does not depend on speed): d = -kd(v) x d/dt LP2(theta_meas), LP2 = two equal first-order stages with a = 1 - exp(-dt / tau), tau = 0.03 s, states
# set to the current value on the first active step after lateral was inactive (no kick). D is in common/pid.py's anti-windup test
# and output clip, as P and I. As simulated (CarPID, d_mode 'meas'; its plan filter tau_p 0.1 s only acts in d_mode 'split'), with
# one deviation: D = 0 while steeringPressed (not simulated; it would otherwise resist the driver's hand, about 90 raw at 100 deg/s).
# Coefficients rounded to 6 significant digits (gains within 2e-6 relative up to 160 km/h). Clipped at >= 0: ki reaches 0 above
# 178.6 km/h, kp above 214 km/h, kd stays > 0. kp 3.33 / 4.66 / 8.86 / 9.86 / 7.18, ki 0.94 / 2.08 / 5.46 / 5.51 / 2.20,
# kd 0.362 / 0.364 / 0.373 / 0.380 / 0.383 (m/s^2 per rad/s) at 0 / 10 / 55 / 115 / 160 km/h.
ANGLE_PI_P6_KP = (3.33059, 0.505828, -0.00943131)
ANGLE_PI_P6_KI = (0.93525, 0.436114, -0.00917132)
ANGLE_PI_P6_KD = (0.361727, 0.000854274, -8.68703e-06)
ANGLE_PI_D_TAU = 0.03
# torqueState.version: gain-set base + 1000 x mask, D = bit 16 (the options design's scheme): P6 = 104 + 16000 = 16104
ANGLE_PI_P6_BASE_VERSION = 104
ANGLE_PI_VERSION_D_BIT = 16
ANGLE_PI_P6_LOG_VERSION = ANGLE_PI_P6_BASE_VERSION + 1000 * ANGLE_PI_VERSION_D_BIT
# Gain sets the car runs since 30 Oct 2026 (owner: refined fits go to the car as soon as they exist). G6 / P6 above stay for reading
# older logs (versions 103 / 16104 and their option / freeze-rule variants).
# PI = gains "PI-30Oct": refined plateau centroid (4 simulator members, +-1 % jitter set) of the PI refit under the large-error objective
# (interim path metric, lane changes cut) with the integrator-freeze rule of 29 Oct 2026; SIM J7 -0.289 vs v0 (G6 -0.253; 2 members).
# kp 3.97 / 5.49 / 9.99 / 10.13 / 5.82, ki 0.94 / 2.05 / 5.30 / 5.19 / 1.77 at 0 / 10 / 55 / 115 / 160 km/h; clipped at >= 0: ki reaches
# 0 above 175 km/h, kp above 194 km/h. Coefficients rounded to 6 significant digits (within 1.1e-5 relative up to 160 km/h).
ANGLE_PI_PI_KP = (3.97145, 0.57866, -0.012084)
ANGLE_PI_PI_KI = (0.93525, 0.425251, -0.00914645)
ANGLE_PI_PI_BASE_VERSION = 105
# PID = gains "PID-30Oct": refined plateau centroid of the PID refit, same objective and freeze rule, D path unchanged (D on the measured
# wheel angle through LP2, tau ANGLE_PI_D_TAU = 0.03 s, D = 0 while steeringPressed); SIM J7 -0.333 vs v0 (P6 -0.314; 2 members).
# kp 3.54 / 5.21 / 10.26 / 10.70 / 6.31, ki 0.94 / 2.17 / 5.79 / 5.71 / 1.97, kd 0.400 / 0.388 / 0.342 / 0.304 / 0.292 at
# 0 / 10 / 55 / 115 / 160 km/h; clipped at >= 0: ki reaches 0 above 175 km/h, kp above 195 km/h, kd stays > 0. Rounded to 6 significant
# digits (within 2.7e-5 relative up to 160 km/h). Caveats (SIM): interim path metric, logged plan, learned latAccelFactor fixed at 2.8 in
# the simulator (the car divides P / I / D by the learned factor: about 7.7 % stronger at 2.60), no 32-member re-score yet.
ANGLE_PI_PID_KP = (3.53638, 0.637723, -0.0129455)
ANGLE_PI_PID_KI = (0.93525, 0.47245, -0.0101064)
ANGLE_PI_PID_KD = (0.4, -0.00448574, 4.62303e-05)
ANGLE_PI_PID_BASE_VERSION = 106
# Option 5 "InsterSoftSmallErrorP" (28 Oct 2026, SIM only; options design v2.1 section 5, project doc
# claude/inster-steering-simulator.md): p = kp(v) sigma e, I and D unchanged (no sigma on I), with
#   v_c = max(v, 7 m/s), e_a = |e| v_c^2 / R(v) (lateral-acceleration size of the raw wheel-angle error, R in rad per 1/m, >= 1 deg),
#   a_p = max(|desired curvature|, |curvature requested lat_delay ago|) v_c^2 (the stiction term's two plan inputs), phi(x) = x^2 / (1 + x^2),
#   sigma = [1 - (1 - rho)(1 - phi(e_a / e0))(1 - phi(a_p / a0))] (1 + (gamma - 1) phi(a_p / a0)),   rho <= sigma <= gamma.
# p(e) stays strictly increasing (slope rho kp at e = 0 on a straight). Mild parameters fitted with P6 (Nelder-Mead option fit,
# objective v6; the bound-limited full fit was not taken): rho 0.5, e0 0.11 m/s^2, a0 0.3 m/s^2, gamma 1.2. As the kit's
# candidates_opts.OptsPID option 'o5'. torqueState.version = gain-set base + 1000 x (D bit 16 | option-5 bit 8): PI 8103, PID 24104
# (angle_pi_log_version). Logs: nothing new; sigma = p / (kp(vEgo) e), or recomputed from the logged inputs.
SOFT_P_RHO = 0.5
SOFT_P_E0 = 0.11
SOFT_P_A0 = 0.3
SOFT_P_GAMMA = 1.2
SOFT_P_V_MIN = 7.0
SOFT_P_R_MIN = math.radians(1.0)
ANGLE_PI_VERSION_SOFT_P_BIT = 8


def angle_pi_log_version(controller: int, soft_p: bool, mpc: bool = False, mpc_ramp: bool = False, mpc_fixed: bool = False) -> int:
  """torqueState.version with F on: the controller type's base + 1000 x mask (D bit with the PID, option-5 bit, freeze-rule bit 64,
  fixed-factor bit 256, MPC bit 128, ramp-aware MPC bit 512 (only with the MPC), learned values held at MPC_FIXED bit 1024). Since 30 Oct
  2026 (gain sets PI-30Oct / PID-30Oct, fixed factor): PI 320105, PID 336106, with option 5 328105 / 344106; PID + MPC 464106, + ramp-aware
  976106 (builds up to 36584a3, learned values in force); since 9 Nov 2026 with the held values 1488106 / 2000106 (1360106: MPC selected
  but its set-up failed, plain PID with the held values); since 11 Nov 2026 every value + 1000 x 2048 (parameter set 11 Nov:
  PI 2368105, PID 2384106, option 5 2376105 / 2392106, PID + MPC + ramp-aware + held 4048106, PID + MPC + held 3536106, MPC set-up failed
  3408106); since 12 Nov 2026 (A7, full scale 1.0 = 409 raw) every value + 1000 x 4096: PI 6464105, PID 6480106, option 5 6472105 /
  6488106, PID + MPC + ramp-aware + held 8144106, PID + MPC + held 7632106, MPC set-up failed 7504106); since 16 Nov 2026 (parameter
  set MPC 16 Nov) every value + 1000 x 8192: PI 14656105, PID 14672106, option 5 14664105 / 14680106, PID + MPC + ramp-aware + held
  16336106, PID + MPC + held 15824106, MPC set-up failed 15696106); since 20 Nov 2026 (feed-forward table joint fit d32 x 1.00)
  every value + 1000 x 16384: PI 31040105, PID 31056106, option 5 31048105 / 31064106, PID + MPC + ramp-aware + held 32720106,
  PID + MPC + held 32208106, MPC set-up failed 32080106)."""
  if controller == LATERAL_PID:
    base, mask = ANGLE_PI_PID_BASE_VERSION, ANGLE_PI_VERSION_D_BIT
  else:
    base, mask = ANGLE_PI_PI_BASE_VERSION, 0
  if soft_p:
    mask |= ANGLE_PI_VERSION_SOFT_P_BIT
  if mpc:
    mask |= ANGLE_PI_VERSION_MPC_BIT
    if mpc_ramp:
      mask |= ANGLE_PI_VERSION_MPC_RAMP_BIT
  if mpc_fixed:
    mask |= ANGLE_PI_VERSION_MPC_FIXED_BIT
  return base + 1000 * (mask | ANGLE_PI_VERSION_FREEZE_DIR_BIT | ANGLE_PI_VERSION_FIXED_FACTOR_BIT | ANGLE_PI_VERSION_SET_11NOV_BIT |
                        ANGLE_PI_VERSION_FULL_SCALE_409_BIT | ANGLE_PI_VERSION_SET_16NOV_BIT | ANGLE_PI_VERSION_FF_TABLE_D32_BIT)


# ---------------------------------------------------------------------------------------------------------------------------------
# Integrator freeze of the steering-angle controller (PI and PID, with or without option 5; owner 29 Oct 2026: a fix for every variant).
# Before (versions without bit 64): frozen while controlsd's steer_limited_by_safety or steeringPressed. controlsd sets the flag in
# publish() from |actuators.torque - carOutput.actuatorsOutput.torque| > 0.01, but that carOutput belongs to a request about 2 frames
# older (LOG: the car's command matches the request of 2 frames earlier in 81-86 % of active steps on three drives), so any request that
# moves by more than ~2 raw per frame read as "limited" although no limiter acted; and it froze the integrator in both directions.
# LOG (kit steps of 000000aa / a1 / 97): integrator frozen 56-67 % of active time (curves 78-82 %), ~20 points of it the lag alone.
# Now: InsterSteerLimitObserver re-runs the car-side limiter (opendbc apply_driver_steer_torque_limits with the Inster's
# CarControllerParams: 409 cap, ramp 3 up / 6 down, driver-torque rule) on this controller's own requests, so the limiting of a request
# is known in the same frame; the integrator is frozen while the driver steers, or when the previous request was held back by more than
# LIMIT_TOL_RAW and this step's integrator update would push the output further in that direction. Unwinding is always allowed (the
# conditional integration form of anti-windup; common/pid.py's clip against the output limit stays). controlsd's flag still drives
# pid_log.saturated and every other controller. Version bit 64 marks the rule in the logs.
ANGLE_PI_VERSION_FREEZE_DIR_BIT = 64
ANGLE_PI_VERSION_FIXED_FACTOR_BIT = 256   # 30 Oct 2026: fixed factor F0 on the Inster path (INSTER_FIXED_FACTOR); 128 is kept free
# 11 Nov 2026: parameter set 11 Nov (feed-forward table CMD_RAW = joint-fit shape x 0.95 for summer and winter, MPC_PARAMS /
# ANGLE_PI_MPC_* / MPC_RAMP_PARAMS set MPC 11 Nov), always set with F on, so drives on this set are told apart in the logs from drives on
# the 7 Nov set (earlier table and parameter-set changes did not change the version; this one does, owner 11 Nov). No behaviour hangs
# on the bit. 16 Nov 2026: the feed-forward table changed (joint fit d31 x 1.00, the table of 16 - 20 Nov 2026) while the MPC / PID set
# stays the set of 11 Nov; the bit stays set and from then on marks the parameter set only, not the table. Since the set MPC 16 Nov
# (bit 8192 below) it stays set as well: the bits are "since" markers that add up, and log readers key on it (builds from 9031ad2 on).
ANGLE_PI_VERSION_SET_11NOV_BIT = 2048
# 12 Nov 2026 (A7, owner): full scale actuators.torque 1.0 = 409 raw (was 384), always set with F on, so drives on the new unit are told
# apart in controlsState too (the unit also shows in every rlog as CarParams latAccelFactor 3.94 vs 3.70, and as torqueOutputCan /
# actuatorsOutput.torque). No behaviour hangs on the bit.
ANGLE_PI_VERSION_FULL_SCALE_409_BIT = 4096
# 16 Nov 2026: parameter set MPC 16 Nov (MPC_PARAMS / ANGLE_PI_MPC_* / MPC_RAMP_PARAMS below; the tuning round's candidate "final 1",
# fitted on the feed-forward table of 16 Nov 2026, joint fit d31 x 1.00), always set with F on, as the 11 Nov bit, so drives on this set
# are told apart in the logs from drives on MPC 11 Nov (on either table). The set changes the controller only while InsterMPC runs
# (PI and PID without the MPC keep PI-30Oct / PID-30Oct); the bit marks the build's set in every F mode. No behaviour hangs on the bit.
# The feed-forward table of 16 Nov 2026 itself has no bit: drives on that table with MPC 11 Nov (builds from 3d8d8fd3f up to this set)
# show bit 2048 without bit 8192 and are told from earlier ones by the build (initData.gitCommit). Since 20 Nov 2026 the bit stays set
# with the table bit below (the set did not change with the table).
ANGLE_PI_VERSION_SET_16NOV_BIT = 8192
# 20 Nov 2026: feed-forward table joint fit d32 x 1.00 (CMD_RAW above), always set with F on, as the two parameter-set bits, so drives
# on this table are told apart in the logs from drives on the table before (joint fit d31 x 1.00: bit 8192 without bit 16384 from
# 085a516ad on; builds 3d8d8fd3f up to 085a516ad by the build only). The first bit for a table alone: the parameter set stays MPC
# 16 Nov (bits 2048 and 8192 stay set). The bit marks the build's table in every F mode, whether or not the table is in use
# (InsterSpeedFeedforward and the other switches are in the log's initData params); with F off the version is the stock path's, as
# before, and the build (initData.gitCommit) tells the table. No behaviour hangs on the bit.
ANGLE_PI_VERSION_FF_TABLE_D32_BIT = 16384
LIMIT_TOL_RAW = 1.5          # rounding (+-0.5 raw) and the limiter's driver-torque frame (one carState later on the car side)


class InsterSteerLimitObserver:
  """the car-side command for this controller's requests (CODE: hyundai carcontroller, apply_torque = apply_driver_steer_torque_limits(
  round(actuators.torque x STEER_MAX), apply_torque_last, steeringTorque, params); 0 while lateral control is inactive) and the
  direction in which the last request was held back: +1 / -1 in actuators.torque sign, 0 if it passed within LIMIT_TOL_RAW."""

  def __init__(self, ccp):
    self.ccp = ccp
    self.reset()

  @classmethod
  def for_car(cls, CP):
    return cls(CarControllerParams(CP))

  def reset(self) -> None:
    self.apply_torque_last = 0
    self.direction = 0

  def update(self, torque: float, driver_torque: float) -> int:
    if not math.isfinite(torque):
      torque = 0.0              # controlsd replaces a non-finite actuators.torque by 0 after this update (its NaN guard)
    if not math.isfinite(driver_torque):
      driver_torque = 0.0
    new_torque = int(round(torque * self.ccp.STEER_MAX))
    apply_torque = apply_driver_steer_torque_limits(new_torque, self.apply_torque_last, driver_torque, self.ccp)
    self.apply_torque_last = apply_torque
    gap = new_torque - apply_torque
    self.direction = 1 if gap > LIMIT_TOL_RAW else (-1 if gap < -LIMIT_TOL_RAW else 0)
    return self.direction


def freeze_angle_integrator(steering_pressed: bool, limit_direction: int, e: float) -> bool:
  """freeze of the steering-angle integrator for this step: while the driver steers, or when the previous request was held back in
  the direction this step's integrator update pushes. e: the integrator input (wheel-angle error, rad, + right = output + right =
  actuators.torque negative, so the update pushes actuators.torque by -sign(e) x ki x dt x |e|)."""
  if steering_pressed:
    return True
  if limit_direction == 0 or e == 0.0:
    return False
  return (limit_direction > 0) == (e < 0.0)


# ---------------------------------------------------------------------------------------------------------------------------------
# Cooperative steering with the driver's torque (owner 22 Dec 2026 01:14: "if i hold against the controller, it should'nt buil up, it
# also should not drop it (unless i really completely overrule it, in which case it should drop smooth but fast), it should instead keep
# it ... steer togehter, correcting each other, but not against each other"; inster-dev results/2026-12-22_cooperative_steering).
# Before: below carState.steeringPressed (|steeringTorque| > 150 raw for 5 frames) P, I and D acted at full strength on the error the
# driver's hand creates; the integrator wound against him (LOG: median 26 raw per hold, see the results) and P pushed back; at
# steeringPressed the integrator froze and D dropped to 0 in one step, P stayed. Now four factors, each continuous in value and rate (two
# first-order stages; so the request has no step in its value or rate and the car's heading stays C2), each acting only on a part that
# pushes against the driver (review round 1: a factor on the sum P + I + D could remove P's help or keep P's push-back when I dominates):
#   g      P x (1 - (1 - g) w_p). g = 1 - smoothstep((torque against P - COOP_TORQUE[0]) / (COOP_TORQUE[1] - COOP_TORQUE[0]));
#          "against P" = the driver's torque opposite to P at full strength, kp(v) e (torque x P / (|P| + COOP_P_EPS), positive part).
#          w_p = smoothstep(2 x direction), direction = P / (|P| + COOP_P_EPS) x m / (|m| + COOP_TORQUE[0]), m = his torque through a
#          slower first-order filter (COOP_DIR_TAU, the side he has been pushing to): P that helps the driver (the wheel crossed to the
#          far side of the plan) is not reduced from the step it turns (review round 2: g's return alone kept it reduced for 0.3-0.6 s;
#          the change is continuous because P passes 0 there), while at a let-go m keeps his side for a while and P returns with g's
#          smooth rise (gates on the instantaneous torque brought P back as fast as his hand let go: request steps 15-58 raw per 10 ms
#          in the SIM). When he reverses his torque with P large, P's now-helpful part is held back for about 0.18 s (the gate waits ~0.14 s,
#          then moves over ~0.07 s; review round 3: up to 41 raw, request steps 4-6 raw per 10 ms).
#   g_i    the integrator's update x (1 - (1 - g_i) w): g_i = 1 - smoothstep((|torque| - COOP_I_TORQUE[0]) / (COOP_I_TORQUE[1] -
#          COOP_I_TORQUE[0])) through faster stages (COOP_I_TAU_FALL; back with COOP_TAU_RISE), w = smoothstep(torque against the
#          update / COOP_I_TORQUE[0]), the update against the driver when it moves the request away from his side (torque x e / (|e| +
#          COOP_E_EPS), positive part; e = the wheel-angle error the update integrates). So the integrator holds (no wind-up, no drop)
#          while he holds against it, from a lower band than P (the build-up is what the owner feels first; LOG: in typical 40-100 raw
#          holds) and unwinds toward him at the full rate. The gate w switches only where e is within COOP_E_EPS of 0, where the update
#          itself is ~0: the integrator's rate stays continuous.
#   g_prs  D x g_prs: the earlier "D = 0 while steeringPressed", made continuous (fast fall, COOP_PRESSED_TAU_FALL per stage). D is not
#          faded below the threshold (it damps the wheel, LOG: median 0 raw against the driver in holds).
#   g_out  the whole request x g_out: full override. g_out = 1 - smoothstep((torque against the controller's own request -
#          COOP_FULL_TORQUE[0]) / (COOP_FULL_TORQUE[1] - COOP_FULL_TORQUE[0])); "against the request" = the driver's torque opposite to
#          the PID's unfaded output of the last step (the faded one would lose its sign and bring the request back). Fades fast
#          (COOP_FULL_TAU_FALL per stage), comes back smoothly after the let-go (COOP_FULL_TAU_RISE per stage). The integrator stays
#          frozen while pressed, as before (kept, not dropped). Turning further in the direction the controller already steers is no
#          override: nothing fades.
# Feed-forward, the stiction term, the MPC's feed-forward shift and the held I stay, so the controller keeps its share and the two add
# up; between the band ends both correct each other in proportion.
# Driver-torque measure: raw carState.steeringTorque (+ left), the measure and sign of Keep Right's B3c (blendful_right.py,
# DRIVER_YIELD_TORQUE 30 / 120 raw against Keep Right's correction), through one first-order filter (COOP_TQ_TAU). Not double counted
# with B3c: B3c moves the TARGET (Keep Right's share of the plan gives way); this acts on how hard the controller pushes toward whatever
# target is left. No reaction compensation: below 100 raw the wheel's rate, acceleration, angle and the request together explain 8 % of
# the variance of steeringTorque on the archived drives (LOG), so a resting hand does not look like a hold by its motion. Its static
# weight does: a hand resting against the integrator's update with more than COOP_I_TORQUE[0] slows its trim (review round 1 S2: the
# measured torque grows by about 0.1 raw per raw of request, so in tight curves with a resting hand this is common).
# Safety: the car-side limits (409 cap, 3 / 6 raw ramp, driver rule 50 x 2) and the panda are unchanged; every factor only acts on a
# part that pushes against the driver's torque. No alert, nothing shown to the driver. Not in the logs as its own field: g =
# torqueState.p / (kp(vEgo) e), or recomputed from carState steeringTorque and the logged terms.
# Variant V2 (owner 22 Dec 2026 09:00, "integrator only"; inster-dev results/2026-12-22_cooperative_steering_v2): P keeps its full
# strength (it keeps centring the driver's own steering loop; results/2026-12-22_cooperative_steering section 5, W1 / W2), so g is not
# used: COOP_TORQUE is set beyond any measurable torque (the signal spans +-1024 raw), g stays exactly 1.0 for every torque below 1e9
# raw (and NaN) and P x p_scale = P bit for bit. g_i, g_prs and g_out (the full-override fade) act as described. V1 (P yields too) is
# COOP_TORQUE = (30.0, 120.0), B3c's band.
COOP_TORQUE = (1e9, 2e9)           # raw, against P: g from 1 (at or below) to 0 (at or above); V2: off
COOP_I_TORQUE = (20.0, 60.0)       # raw, |torque|: g_i from 1 to 0, applied to integrator updates against the driver
COOP_FULL_TORQUE = (150.0, 250.0)  # raw, against the controller's request: g_out from 1 to 0 (the car-side driver rule cuts to 0 at 254.5)
COOP_P_EPS = 0.05                  # m/s^2 (about 7 raw): P's smooth sign P / (|P| + eps)
COOP_DIR_TAU = 0.3                 # s, first-order filter of the torque for P's direction gate (the side he has been pushing to)
COOP_E_EPS = math.radians(0.02)    # rad (wheel angle): the integrator update's smooth sign e / (|e| + eps)
COOP_OUT_EPS = 0.02                # m/s^2: the request's smooth sign
COOP_TQ_TAU = 0.03                 # s, first-order filter of the driver torque
COOP_TAU_FALL = 0.05               # s per stage, g toward less authority
COOP_I_TAU_FALL = 0.02             # s per stage, g_i toward a held integrator
COOP_TAU_RISE = 0.15               # s per stage, g back after the let-go
COOP_PRESSED_TAU_FALL = 0.02       # s per stage, g_prs at steeringPressed
COOP_FULL_TAU_FALL = 0.05          # s per stage, g_out at a full override
COOP_FULL_TAU_RISE = 0.2           # s per stage, g_out back after the let-go
# Setting (task 2026-12-23-04; default on = the behaviour of push 14): off = the integrator and the whole request do not yield to the
# driver's torque (i_scale = g_out = p_scale = 1 exactly, as before push 14); the integrator still freezes while steeringPressed and D still
# fades at steeringPressed (g_prs, continuous). Read once when controlsd starts (the next drive).
COOP_PARAM = "InsterCooperativeSteering"


class _TwoStageFactor:
  """a factor through two first-order stages with separate time constants for falling and rising: value and rate stay continuous
  (each stage switches its constant only where its own rate changes sign or its input steps). Starts at its first input."""

  def __init__(self, dt: float, tau_fall: float, tau_rise: float):
    self.a_fall = 1.0 - math.exp(-dt / tau_fall)
    self.a_rise = 1.0 - math.exp(-dt / tau_rise)
    self.reset()

  def reset(self) -> None:
    self.x1 = None
    self.x2 = 1.0

  def update(self, u: float) -> float:
    if self.x1 is None:
      self.x1 = self.x2 = u
      return u
    self.x1 += (self.a_fall if u < self.x1 else self.a_rise) * (u - self.x1)
    self.x2 += (self.a_fall if self.x1 < self.x2 else self.a_rise) * (self.x1 - self.x2)
    return self.x2


class InsterDriverCooperation:
  """the factors above, once per active step before the PID update (reset() on every inactive step: g, g_i and g_prs start at the
  first active step's own values; g_out at 1, its measure needs a last request)."""

  def __init__(self, dt: float, enabled: bool = True):
    self.dt = dt
    self.enabled = enabled  # COOP_PARAM
    self.a_tq = 1.0 - math.exp(-dt / COOP_TQ_TAU)
    self.a_dir = 1.0 - math.exp(-dt / COOP_DIR_TAU)
    self.f_g = _TwoStageFactor(dt, COOP_TAU_FALL, COOP_TAU_RISE)
    self.f_i = _TwoStageFactor(dt, COOP_I_TAU_FALL, COOP_TAU_RISE)
    self.f_prs = _TwoStageFactor(dt, COOP_PRESSED_TAU_FALL, COOP_TAU_RISE)
    self.f_out = _TwoStageFactor(dt, COOP_FULL_TAU_FALL, COOP_FULL_TAU_RISE)
    self.reset()

  def reset(self) -> None:
    self.tq = None
    self.tq_dir = 0.0
    self.f_g.reset()
    self.f_i.reset()
    self.f_prs.reset()
    self.f_out.reset()
    self.g = 1.0
    self.g_i = 1.0
    self.g_prs = 1.0
    self.g_out = 1.0
    self.i_scale = 1.0
    self.p_scale = 1.0
    self.against_p = 0.0
    self.against_i = 0.0
    self.against_out = 0.0

  def update(self, steering_torque: float, steering_pressed: bool, p_full: float, e: float, last_control: float) -> None:
    """steering_torque: carState.steeringTorque (raw, + left); p_full: this step's P at full strength, kp(v) e (m/s^2, + right); e: the
    wheel-angle error the integrator integrates (rad, + right); last_control: the PID's unfaded output of the last active step (m/s^2,
    + right; 0 on the first). Sets p_scale (P), i_scale (the integrator's update), g_prs (D) and g_out (the whole request)."""
    tq = steering_torque if math.isfinite(steering_torque) else 0.0
    self.tq_dir = tq if self.tq is None else self.tq_dir + self.a_dir * (tq - self.tq_dir)
    self.tq = tq if self.tq is None else self.tq + self.a_tq * (tq - self.tq)
    p_full = p_full if math.isfinite(p_full) else 0.0
    e = e if math.isfinite(e) else 0.0
    last_control = last_control if math.isfinite(last_control) else 0.0
    # + left torque against a + right part: the product of the torque and the part's smooth sign is positive
    self.against_p = max(self.tq * p_full / (abs(p_full) + COOP_P_EPS), 0.0)
    self.against_i = max(self.tq * e / (abs(e) + COOP_E_EPS), 0.0)
    self.against_out = max(self.tq * last_control / (abs(last_control) + COOP_OUT_EPS), 0.0)
    u = 1.0 - _smoothstep((self.against_p - COOP_TORQUE[0]) / (COOP_TORQUE[1] - COOP_TORQUE[0]))
    u_i = 1.0 - _smoothstep((abs(self.tq) - COOP_I_TORQUE[0]) / (COOP_I_TORQUE[1] - COOP_I_TORQUE[0]))
    u_out = 1.0 - _smoothstep((self.against_out - COOP_FULL_TORQUE[0]) / (COOP_FULL_TORQUE[1] - COOP_FULL_TORQUE[0]))
    if not self.enabled:  # setting off: nothing yields to the driver's torque (every factor stays exactly 1.0, g_prs as before)
      u = u_i = u_out = 1.0
    self.g = self.f_g.update(u)
    direction = p_full / (abs(p_full) + COOP_P_EPS) * self.tq_dir / (abs(self.tq_dir) + COOP_TORQUE[0])
    self.p_scale = 1.0 - (1.0 - self.g) * _smoothstep(2.0 * direction)
    self.g_i = self.f_i.update(u_i)
    self.i_scale = 1.0 - (1.0 - self.g_i) * _smoothstep(self.against_i / COOP_I_TORQUE[0])
    self.g_prs = self.f_prs.update(0.0 if steering_pressed else 1.0)
    self.g_out = self.f_out.update(u_out)


def soft_p_sigma(e: float, v_ego: float, r_rad: float, curvature_now: float, curvature_past: float) -> float:
  """option 5's P multiplier sigma (see above) for the raw wheel-angle error e (rad) and R(v) = r_rad (rad per 1/m)"""
  vc = v_ego if v_ego > SOFT_P_V_MIN else SOFT_P_V_MIN
  rr = r_rad if r_rad > SOFT_P_R_MIN else SOFT_P_R_MIN
  xe = abs(e) * vc * vc / rr / SOFT_P_E0
  xa = max(abs(curvature_now), abs(curvature_past)) * vc * vc / SOFT_P_A0
  pe = xe * xe / (1.0 + xe * xe)
  pa = xa * xa / (1.0 + xa * xa)
  return (1.0 - (1.0 - SOFT_P_RHO) * (1.0 - pe) * (1.0 - pa)) * (1.0 + (SOFT_P_GAMMA - 1.0) * pa)


def angle_lateral_controller(params) -> int:
  """the selected controller type (LATERAL_PI / LATERAL_PID); unset: the legacy gain-set selector (before the migration ran;
  P6 -> PID, anything else -> PI); unknown values: PI"""
  sel = params.get(LATERAL_CONTROLLER_PARAM)
  if sel is None:
    return LATERAL_PID if params.get(ANGLE_PI_GAINS_PARAM) == ANGLE_PI_GAINS_LEGACY_P6 else LATERAL_PI
  return sel if sel in (LATERAL_PI, LATERAL_PID) else LATERAL_PI


def angle_pi_gain(coeffs: tuple[float, float, float], v_ego: float) -> float:
  """quadratic speed gain c0 + c1 v + c2 v^2, clipped at >= 0"""
  g = coeffs[0] + coeffs[1] * v_ego + coeffs[2] * v_ego * v_ego
  return g if g > 0.0 else 0.0


def angle_error(VM, v_ego: float, desired_curvature: float, measured_curvature: float) -> float:
  """steering-wheel angle error (rad, + right as v0's curvatures): the plan's wheel angle minus the measured one (minus the learned
  offset). R(v) x (desired - measured curvature); exact for the linear vehicle model when measured_curvature is v0's roll-compensated
  -VM.calc_curvature(radians(steeringAngleDeg - angleOffsetDeg), v, roll)."""
  return VM.get_steer_from_curvature(1.0, v_ego, 0.0) * (desired_curvature - measured_curvature)


class InsterAnglePI(PIDController):
  """common/pid.py with the speed gains of "F" (PI: G6, PID: P6, kp / ki / kd above; kd 0 unless given). update(e, rate, ...)
  takes the wheel-angle error in rad (and, with kd, the D input in rad/s); p, i, d, f and the limits are in v0's lateral-acceleration
  units."""

  def __init__(self, rate: float, kp: tuple[float, float, float], ki: tuple[float, float, float],
               kd: tuple[float, float, float] | None = None):
    super().__init__(0.0, 0.0, 0.0, rate=rate)
    self.kp_coeffs = kp
    self.ki_coeffs = ki
    self.kd_coeffs = kd
    self.p_sigma: float | None = None     # option 5: P multiplier of the current step (None: off)
    self.coop = 1.0                       # cooperative steering: P x p_scale of the current step
    self.coop_i = 1.0                     # cooperative steering: the integrator's update x i_scale
    self.coop_d = 1.0                     # cooperative steering: D x g_prs

  @property
  def k_p(self):
    kp = angle_pi_gain(self.kp_coeffs, self.speed) * self.coop
    return kp if self.p_sigma is None else kp * self.p_sigma

  @property
  def k_i(self):
    return angle_pi_gain(self.ki_coeffs, self.speed) * self.coop_i

  @property
  def k_d(self):
    return (super().k_d if self.kd_coeffs is None else angle_pi_gain(self.kd_coeffs, self.speed)) * self.coop_d


class InsterWheelRateFilter:
  """P6's D input: d/dt of the measured wheel angle through LP2 (two equal first-order stages, a = 1 - exp(-dt / tau)), rad/s. The
  states start at the first value after reset(), so the first rate is 0."""

  def __init__(self, dt: float, tau: float = ANGLE_PI_D_TAU):
    self.dt = dt
    self.a = 1.0 - math.exp(-dt / tau)
    self.reset()

  def reset(self) -> None:
    self.initialized = False
    self.x1 = 0.0
    self.x2 = 0.0

  def update(self, theta: float) -> float:
    if not self.initialized:
      self.x1 = self.x2 = theta
      self.initialized = True
    prev = self.x2
    self.x1 += self.a * (theta - self.x1)
    self.x2 += self.a * (self.x1 - self.x2)
    return (self.x2 - prev) / self.dt


# ---------------------------------------------------------------------------------------------------------------------------------
# Model predictive control (switch InsterMPC; on top of the PID only; SIM only, NOT validated on the car). Unconstrained LQ-MPC
# (LQ preview controller), a 2-degree-of-freedom trajectory generator: every 5 steps (20 Hz) it plans the lateral-acceleration command
# for the next 1.2 s (24 blocks of 50 ms) on a nominal steering model (dead time 1 block, first-order lag tau_a(v)), with the plan's
# preview; the PID's P / I / D stay the 100 Hz feedback with the MPC variant's OWN gain set (ANGLE_PI_MPC_KP / KI / KD, D filter
# ANGLE_PI_MPC_D_TAU; fitted jointly with MPC_PARAMS, NOT PID-30Oct once the fit is in). Table at the fixed factor F0 (no learned-factor
# scaling); effective only with InsterSpeedFeedforward on (the feed-forward shift's ramp conversion uses that table's slope).
# Design: simulator kit agents/mpc/design_mpc.md (candidates_mpc.MPCPID; this class reproduces it step for step, kit-vs-car match
# test agents/mpc/scripts/kit_car_match.py).
#   nominal state [y, psi, kappa_n, a_prev] (offset / heading vs the plan, nominal curvature, in-flight command); y0 = psi0 = 0 at each
#   solve (the plan is re-anchored at the car; no plan reaction is assumed); cost sum q_y y^2 + q_psi psi^2 + q_a v^4 (kappa_n - kappa_p)^2
#   + r_d du^2 + r_u (u - v^2 kappa_p(j + 1))^2; optimum u0 = K(v) . [kappa_n, a_prev, kappa_p(0 .. 24)] with K precomputed per speed
#   (1 m/s grid, linear in v) once at start-up (mpc_gain_rows, ~0.1 s here, ~0.7 s EST on the device).
#   Outputs, blended with w = g(v) h f_v (g: g_vlo at 5, g_lo at 15, g at 40 km/h, linear between; f_v: smoothstep from 1 m/s to the
#   fitted full-strength speed v_on (no fixed low-speed limit; below 1 m/s the plan is floored by modeld / rewritten by the crawl rule);
#   h: fallback weight):
#     feed-forward  delta added to v0's gravity-adjusted feed-forward lateral acceleration (before the table), rate-limited to the car's
#                   ramp in raw-equivalent units (3 raw / step growing, 6 shrinking; table slope floor 30 raw per m/s^2) and to 5 m/s^3;
#     reference     kappa_ref = kappa_des + w (kappa_nom - kappa_des) for the angle error of P and I (and the integrator-freeze direction);
#                   kappa_nom = the nominal model driven by the command (dead time 5 steps), not reset to the measurement.
#   The stiction term, option 5's plan inputs and D keep the unshifted plan / the measurement.
#   Preview kappa_p(t + tau), tau = 0 .. 1.2 s: tau <= lat_delay from the plan's own past (1 s buffer of desired curvature); beyond from the
#   latest modelV2 frame (orientationRate.z / velocity.x at T = tau + 0.075 s + frame age; anchored to the desired curvature within
#   0.15 m/s^2, age <= 15 steps, laneChangeState off), else the plan held; clipped to 3.3 m/s^2 / v^2. |u0| <= max(3.3, |kappa_des| v^2).
#   Fallback (h -> 0, low-pass 0.15 s; the nominal state resynchronised to the measured wheel while h < 0.05): steeringPressed, lane
#   change (state >= 2), non-finite numbers (held until the next finite solve), three solves in a row over MPC_BUDGET_S.
#   On the car the controller state is reset whenever lateral control is inactive (as the kit at a stretch start); missed model frames
#   only age the preview (hold beyond 15 steps) and never reset the feed-forward part.
# torqueState.version: + 1000 x ANGLE_PI_VERSION_MPC_BIT (128). Parameters: MPC_PARAMS (set MPC 16 Nov, fitted at ramp 3 / 6 with the
# ramp-aware MPC below on the feed-forward table of 16 - 20 Nov 2026, joint fit d31 x 1.00, for summer and winter together; replaces
# MPC 11 Nov; since 20 Nov 2026 it runs unchanged on the table above, joint fit d32 x 1.00, on which it was not refitted).
MPC_PARAM = "InsterMPC"
ANGLE_PI_VERSION_MPC_BIT = 128
# Parameter set MPC 16 Nov (16 Nov 2026; the tuning round's candidate "final 1", round rtk100; accepted by the owner with its warnings),
# SIM: fitted on the simulator with the feed-forward table of 16 - 20 Nov 2026 (joint fit d31 x 1.00; since 20 Nov 2026 the car runs this
# set unchanged on the joint fit d32 x 1.00, CMD_RAW above, not refitted), the car-side ramp 3 / 6, the ramp-aware MPC
# and the learned values held at MPC_FIXED (delay 0.20 s), all MPC, PID and ra_* parameters jointly. Nelder-Mead in three stages from
# the best set of the round before (round rtj100, on the same table): 44 evaluations on 12 simulator variants, 37 on the same 12, then 446
# on 24 variants (converged: best value improved < 0.001 over 30 iterations).
# Objective J: 0.5 x summer + 0.5 x winter, each the per-step ideal-controller objective from 6 km/h with speed-band weights + the
# low-frequency oscillation term (0.15-0.35 Hz, weight 4.3043) + the command-smoothness term (weight 1.14658); summer = both plant files,
# winter = winter steering plants with torque gain 0.86 / 0.90 / 0.95 and the fitted pull plus a fixed-centre variant (weights 0.2 / 0.2 /
# 0.4 / 0.2); stability weight 10 (stress and noise tests on a summer and a winter variant).
# Scores on the full sets (11 runs, 32 summer and 4 x 32 winter variants; SIM, lower is better): J 9.8728, against 10.0959 for MPC 11 Nov
# on that table (d31 x 1.00) and 10.3435 for MPC 11 Nov on the table before it (x 0.95). Worse than MPC 11 Nov on d31 x 1.00 (SIM, per band):
# path inside +5.8 / +7.4 / +0.8 % at 30-60 / 60-90 / 90-130 km/h, at 60-90 km/h path outside +5.9 %, heading +4.7 %, lateral
# acceleration +5.7 %; largest stress ratio of the winter fixed-centre set 1.0156 (1.0020). Better: all four criteria at 0-30 km/h
# (0.7-3.5 %), all five objective sets, the held-out drives as a whole. Three parameters lie at a bound of the search: g_vlo and
# ra_out (low), ra_pd (0). Values as fitted, bit for bit. SIM only, not validated on the car.
# Before 16 Nov 2026: parameter set MPC 11 Nov (11 Nov 2026, owner: one controller for summer and winter), SIM: Nelder-Mead on the simulator with the
# feed-forward table of 11 - 16 Nov 2026 (joint-fit shape x 0.95; from the table change of 16 Nov 2026 to the set MPC 16 Nov the
# car ran this set on the joint fit d31 x 1.00), the car-side ramp 3 / 6 and the ramp-aware MPC, all MPC, PID and ra_* parameters
# fitted jointly, in two stages: 227 evaluations from MPC 7 Nov (oscillation weight 3.5, smoothness 0.188), then 207 evaluations from
# that point on the final objective (objective 13.010 -> 12.939 on the 12 tuning variants; stopped by wall clock, not converged).
# Final objective: 0.5 x summer + 0.5 x winter, each the per-step ideal-controller objective from 6 km/h + low-frequency oscillation
# term (0.15-0.35 Hz, weight 5.25) + command-smoothness term (weight 0.69284 = 5 % of J for MPC 7 Nov in summer); summer = both
# plant files, winter = winter steering plants with torque gain 0.86 / 0.90 / 0.95 and the fitted pull plus a fixed-centre variant
# (weights 0.2 / 0.2 / 0.4 / 0.2); stability weight 10 (stress tests on a summer and a winter variant).
# Scores on the full sets (11 drives, 32 summer and 4 x 32 winter variants; red11 reduced kit, EST against the 16-run objective; SIM):
# summer 13.520 / winter 12.610 / joint 13.065 vs MPC 7 Nov on the car's previous table 13.679 / 12.867 / 13.273 (joint: tracking
# 10.151 vs 10.321, oscillation 2.213 vs 2.261, smoothness 0.696 vs 0.687, i.e. slightly less smooth); paired better on 97 % of the
# summer and all winter variants. Worse: 60-90 km/h in every set (0.035-0.152), 90-120 km/h on every variant (100-110 km/h 0.16 in
# summer, 0.21-0.23 in winter). F950 stress check 0.071 (<= 1; EST, reduced stress drives). Values as fitted, bit for bit. SIM only,
# not validated on the car.
MPC_PARAMS = {'g': 0.2686201669884946, 'g_lo': 0.43586811426626626, 'g_vlo': 0.010662091320919055, 'wy': 0.3736743269794651,
              'wpsi': 1.9499513055835962, 'wdu': 7.665039432279762, 'wu': 6.881644795672081, 'tau_vlo': 1.404447801720307,
              'tau_lo': 0.4767127050379273, 'tau_hi': 0.5291962164955547, 'v_on': 35.09361097817012}
# MPC 11 Nov (11 - 16 Nov 2026): {'g': 0.24904231631222715, 'g_lo': 0.407151427781796, 'g_vlo': 0.031453772040196726,
#   'wy': 0.5167014477912737, 'wpsi': 1.9488175405472, 'wdu': 7.776907967981213, 'wu': 7.205549294493615, 'tau_vlo': 1.4681135029991168,
#   'tau_lo': 0.5259044466169603, 'tau_hi': 0.5918330423708914, 'v_on': 39.98938116414386}
# the PID's gain set and D filter when the MPC is in use (selected only then; PI-30Oct / PID-30Oct unchanged otherwise): fitted jointly
# with MPC_PARAMS (same parameter set MPC 16 Nov), coefficients in m/s as PID-30Oct; each gain is clipped at >= 0 (angle_pi_gain, in the
# fit as on the car). With MPC 16 Nov: the D gain is 0 below 8.30 m/s (29.9 km/h; its constant term is negative), the I gain 0 above
# 38.72 m/s (139.4 km/h) and positive from standstill (0.87 at 0 m/s); P > 0 everywhere. (MPC 11 Nov: D 0 below 9.21 m/s (33.2 km/h),
# I 0 below 0.13 m/s and above 39.05 m/s (140.6 km/h).)
ANGLE_PI_MPC_KP = (1.8199668304414598, 0.33339106685916153, -0.002398250973265501)
ANGLE_PI_MPC_KI = (0.8722440264929658, 2.749409665008769, -0.0715840399867188)
ANGLE_PI_MPC_KD = (-0.5169236354858001, 0.06818415680457855, -0.0007080717813811476)
ANGLE_PI_MPC_D_TAU = 0.6558229212588982
# MPC 11 Nov: KP (1.190859156488378, 0.6758686070047979, -0.011033469480174404), KI (-0.3173593295080285, 2.504047318684433,
#   -0.06391789776183339), KD (-0.4187312142480444, 0.049049588286649445, -0.00038912116593913096), D_TAU 0.9395176649192107
MPC_WA = -1.0                      # log10 q_a (fixed)
MPC_NBLK = 5                       # control steps per block / solve (20 Hz at dt 0.01)
MPC_NH = 24                        # horizon blocks (1.2 s)
MPC_DT = 0.01                      # the kit's step; the car's controlsd step DT_CTRL (checked in __init__)
MPC_DTB = MPC_DT * MPC_NBLK
MPC_V_FLOOR = 3.6                  # km/h (1 m/s): f_v = 0 below; full strength at MPC_PARAMS['v_on'] (fitted)
MPC_V_TVLO, MPC_V_TLO, MPC_V_THI = 5.0, 15.0, 100.0   # km/h: tau_vlo / tau_lo / tau_hi knots
MPC_V_GVLO, MPC_V_GLO, MPC_V_GHI = 5.0, 15.0, 40.0    # km/h: g_vlo / g_lo / g knots
MPC_TAU_H = 0.15                   # s: fallback weight low-pass
MPC_ANCHOR = 0.15                  # m/s^2: frame preview anchored to the desired curvature within this
MPC_AGE_MAX = 15                   # steps: oldest usable model frame
MPC_A_LIM = 3.3                    # m/s^2: preview / command clip
# the car-side ramp (raw per step, |command| growing / shrinking): opendbc's Inster values, the numbers CarControllerParams and the panda
# use (3 / 6 since 5 Nov 2026; 3 / 5 before). The default of InsterMPC's car-ramp model; latcontrol_torque_v0 passes
# CarControllerParams(CP).STEER_DELTA_UP / DOWN.
MPC_RAMP_UP, MPC_RAMP_DOWN = float(INSTER_STEER_DELTA_UP), float(INSTER_STEER_DELTA_DOWN)
MPC_SLOPE_MIN = 30.0               # raw per m/s^2: floor of the table slope for the ramp conversion
MPC_JERK_MAX = 5.0                 # m/s^3: jerk limit of the feed-forward part
MPC_BUDGET_S = 0.002               # s per solve (with the ramp-aware shift); three solves in a row over it -> fallback
MPC_NBUF = 101                     # own desired-curvature buffer (1 s)

# Ramp-aware MPC (sub-option of InsterMPC, switch InsterMPCRampAware, default on, acts only with InsterMPC; owner 3 Nov 2026 "change the
# controller, not the limit", "the earlier release too"; SIM only, NOT validated on the car; simulator kit
# agents/ramp/r6kit/candidates_mpc_ra.py, this code reproduces it step for step). The car-side ramp (MPC_RAMP_UP / DOWN, the car's
# CarControllerParams) is not in the LQ model; at each solve, with feed-forward quantities only (no measured state):
#   1. the planned command over the horizon u_j = K_j(v) . c (the full gain matrix of mpc_gain_matrix, the same c as u_0);
#   2. the planned feed-forward lateral acceleration F_j = la0 + v^2 (kd_j - kd) + w (a_j - v^2 kd_j) at t_j = j x 50 ms (a_0 = the block's
#      start command, a_j = u_(j-1), kd_j = preview at lat_delay + t_j), its table torque T_j (raw);
#   3. the release cause, a latched step: where the plan's own wheel rate x_j = R(v) (kappa_p(lat_delay + t_j + lead) - kappa_p(t_j +
#      lead)) / lat_delay opposes the torque held now (x_j T_0 < 0, T_j still on T_0's side),
#      the magnitude M_j of InsterStictionFriction's term (held torque T_j, wheel at rest); G_j = max_{i <= j} M_i (a plateau: the
#      prediction never returns, so it never asks for a re-growth); predicted request R_j = clip(T_j - sign(T_0) ra_st G_j), pre-drop
#      request D_j = clip(T_j - sign(T_0) ra_pd f(v) G_j)
#      (+-409 raw; f = 1 at <= 40 km/h, 0 at >= v0_out);
#   4. backward passes with exactly the car ramp (block rates UP x 5 / DOWN x 5, growing / shrinking |x|): E for T, E^R for R, E^D for D,
#      the ramp-feasible trajectories never later than them (mpc_ramp_envelope);
#   5. anticipation at j = 0 and 1: A = lam_in(v) x (growing part of T -> E) + lam_out(v) x (shrinking part)     (the table plan's ramp)
#        + lam_out(v) x ((E^R - R) - (E - T))   (the release step's lead; the step itself stays with the runtime stiction term)
#        + (E^D - E)                             (the release pre-drop, the step included; it ends ra_pd_t after the predicted flip
#                                                  reaches now, removed at the down rate: no double drop with the runtime term)
#      the two release parts only in the release direction, lam_in never on them; lam(v) = lam_lo at <= 15 km/h, lam at 40 km/h, 0 at
#      >= v0 (linear between);
#   6. shift s_j = finv(T_j + A_j) - F_j (finv: exact inverse of the table, ff_table_inverse; F_j itself where T_j is on the table's top,
#      finv(T_j) otherwise), first-order hold over the block, x h f_v, added to the feed-forward shift target BEFORE its car-ramp + jerk
#      limiter (so the MPC part stays inside the ramp);
#   7. the P / I reference follows it: kappa_ref += k_a, the nominal model's (dead time + lag) response to the shift.
# Parameters MPC_RAMP_PARAMS (ra_* as in the kit; all weights 0 = the plain InsterMPC). torqueState.version + 1000 x 512.
# MPC_PARAMS and ANGLE_PI_MPC_* (every set since MPC 6 Nov, MPC 16 Nov too) were fitted with this option ON, hence its default on (6 Nov
# 2026): turning on InsterMPC
# gives the fitted controller. InsterMPCRampAware off stays as an A/B option: the car then runs them without the anticipation,
# a combination that was not fitted or scored.
MPC_RAMP_PARAM = "InsterMPCRampAware"
ANGLE_PI_VERSION_MPC_RAMP_BIT = 512
# MPC 16 Nov (fitted jointly with MPC_PARAMS, ramp 3 / 6, feed-forward table joint fit d31 x 1.00): turn-in anticipation lam_in 0.674 at
# <= 15 km/h, 0.850 at 40 km/h, 0 from 113.6 km/h; release anticipation lam_out 0.0454 / 0.0083 (<= 15 / 40 km/h, 0 at 156.8 km/h), release
# step 0.083 x the predicted stiction term with a lead of 0.013 s (the first set with a lead other than 0), no pre-drop (ra_pd 0; its end
# time 0.069 s then has no effect).
# Before (MPC 11 Nov, joint-fit table x 0.95): turn-in anticipation lam_in 0.637 at <= 15 km/h, 0.805 at 40 km/h, 0 from 115.5 km/h;
# release anticipation lam_out 0.0201 / 0.0140 (<= 15 / 40 km/h, 0 at 159.9 km/h), release step 0.061 x the predicted stiction term, no
# lead, no pre-drop (ra_pd 0).
MPC_RAMP_PARAMS = {'ra_in_lo': 0.6739738085037419, 'ra_in': 0.8497412274274787, 'ra_v0': 113.56048010452663,
                   'ra_out_lo': 0.04537143266834667, 'ra_out': 0.008252515995994372, 'ra_v0_out': 156.77739117565358,
                   'ra_st': 0.08268633598068, 'ra_lead': 0.012945664842366103, 'ra_pd': 0.0, 'ra_pd_t': 0.06908020155905367}
# MPC 11 Nov: {'ra_in_lo': 0.6366800074413821, 'ra_in': 0.8047902275045123, 'ra_v0': 115.50503377218267,
#   'ra_out_lo': 0.020080860987339636, 'ra_out': 0.014029555874718797, 'ra_v0_out': 159.87249223026686, 'ra_st': 0.06106149583776907,
#   'ra_lead': 0.0, 'ra_pd': 0.0, 'ra_pd_t': 0.051058342512113705}
MPC_RAMP_RANGES = {'ra_in_lo': (0.0, 1.0), 'ra_in': (0.0, 1.0), 'ra_v0': (45.0, 160.0), 'ra_out_lo': (0.0, 1.0), 'ra_out': (0.0, 1.0),
                   'ra_v0_out': (45.0, 160.0), 'ra_st': (0.0, 1.0), 'ra_lead': (0.0, 0.5), 'ra_pd': (0.0, 1.0),
                   'ra_pd_t': (0.05, 0.5)}
MPC_RAMP_CAP = float(INSTER_STEER_MAX)    # raw: the predicted request is clipped to the cap

# Learned values held fixed while the MPC runs (owner 9 Nov 2026). Part of the parameter set above (unchanged since MPC 7 Nov; MPC 11 Nov
# and MPC 16 Nov were fitted with them held on every simulated step): the values the fit
# drives carried, which the simulator read per step from the logs. While InsterMPC is selected (mpc_fixed_values: Inster, v0, PID,
# InsterSpeedFeedforward, no NNLC), controlsd and modeld use these instead of the learners' values:
#   lat_delay         s       lagd's lateralDelay: controlsd's controller delay (v0 setpoint, MPC preview split, stiction plan history)
#                             and modeld's plan action time (stock modeld and modeld_v2). Fit drives: 0.194-0.220 s (14 drives, active
#                             time mean 0.205); learned since: 0.31-0.39 s on winter tyres (9 Nov 2026).
#   steer_ratio       -       paramsd's steerRatio in controlsd's VehicleModel (measured curvature, curvature <-> wheel angle of P / I / D,
#   stiffness_factor  -       the stiction term and the MPC). Fit drives: steer ratio 15.34-15.94 per drive (active time mean 15.54),
#                             stiffness 0.998-1.011 (mean 1.004); winter: 16.0-16.2 / 0.98-1.00. The two are learned jointly by paramsd, so
#                             both are held (a learned stiffness with a fixed steer ratio would mix two vehicle models).
#   lat_accel_offset  m/s^2   torqued's latAccelOffsetFiltered (ff -= offset, before the feed-forward table; 0.01 m/s^2 is 0.76-0.90 raw
#                             at a = 0, more in curves). Fit drives: -0.039-0 as applied (mean -0.017; 0 on the three earliest). Winter
#                             regime, not used: torqued 0.12-0.14 (9 Nov 2026); the ~17 raw pull seen on winter tyres is 0.19-0.22 at a = 0.
# Not held: angle offset and roll (sensor and road quantities; the simulator reads them per step and they move with the tyres, e.g. the
# +1.2-1.3 deg straight-ahead offset on winter tyres), torqued's factor (replaced by F0 with any Inster switch) and friction (replaced by
# the stiction term with InsterStictionFriction; learned friction still reaches get_friction with the MPC and that switch off).
# lagd, paramsd and torqued keep running, publishing and saving, so the next fit can use their recorded values; a fit moves these
# values (commit), never a learner. torqueState.version + 1000 x 1024 marks drives that ran with them.
MPC_FIXED = MappingProxyType({'lat_delay': 0.2, 'steer_ratio': 15.55, 'stiffness_factor': 1.0, 'lat_accel_offset': 0.0})
ANGLE_PI_VERSION_MPC_FIXED_BIT = 1024


def mpc_fixed_values(CP, params) -> MappingProxyType | None:
  """MPC_FIXED while controlsd runs the Inster MPC (the selection of ControlsExt.initialize_lateral_control and
  LatControlTorque v0's InsterMPC rules; a failed MPC set-up keeps them, so controlsd and modeld always agree), else None. Read once at
  start from CarParams and params (the switches change only offroad)."""
  if not is_inster(CP):
    return None
  if params.get_bool("EnforceTorqueControl"):
    if params.get("TorqueControlTune") != 0.0:
      return None
  elif CP.lateralTuning.which() != 'torque':
    return None
  if params.get_bool("NeuralNetworkLateralControl"):
    return None
  if not (params.get_bool("InsterAngleErrorPI") and params.get_bool("InsterSpeedFeedforward") and params.get_bool(MPC_PARAM)):
    return None
  if angle_lateral_controller(params) != LATERAL_PID:
    return None
  return MPC_FIXED


def fixed_or_learned(fixed, key: str, learned: float) -> float:
  """the fixed value `key` of MPC_FIXED while the Inster MPC runs (fixed not None), else the learner's value"""
  return learned if fixed is None else fixed[key]


def _smoothstep(x: float) -> float:
  if x <= 0.0:
    return 0.0
  if x >= 1.0:
    return 1.0
  return x * x * (3.0 - 2.0 * x)


def _mpc_pwl(x: float, xs: tuple, ys: tuple) -> float:
  """piecewise linear through (xs, ys), flat outside (the same arithmetic as the kit's pwl)"""
  if x <= xs[0]:
    return float(ys[0])
  for i in range(1, len(xs)):
    if x <= xs[i]:
      return float(ys[i - 1]) + (float(ys[i]) - float(ys[i - 1])) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
  return float(ys[-1])


def mpc_tau(p: dict, v_ego: float) -> float:
  """nominal model lag (s): tau_vlo at 5 km/h, tau_lo at 15 km/h, tau_hi at 100 km/h, linear in between, flat outside"""
  return _mpc_pwl(v_ego * 3.6, (MPC_V_TVLO, MPC_V_TLO, MPC_V_THI), (p['tau_vlo'], p['tau_lo'], p['tau_hi']))


def mpc_fade(p: dict, v_ego: float) -> float:
  """f_v: smoothstep from MPC_V_FLOOR to the fitted full-strength speed p['v_on'] (km/h)"""
  w = float(p['v_on']) - MPC_V_FLOOR
  return _smoothstep((v_ego * 3.6 - MPC_V_FLOOR) / (w if w > 0.1 else 0.1))


def mpc_strength(p: dict, v_ego: float) -> float:
  """g(v): g_vlo at 5 km/h, g_lo at 15 km/h, g at 40 km/h, linear in between, flat outside"""
  return _mpc_pwl(v_ego * 3.6, (MPC_V_GVLO, MPC_V_GLO, MPC_V_GHI), (p['g_vlo'], p['g_lo'], p['g']))


def mpc_gain_rows(p: dict):
  """K rows (len(MPC_VGRID) x (2 + MPC_NH + 1)): u0 = K . [kappa_n, a_prev, kappa_p(0 .. NH)] (least squares; as the kit's lq_rows)"""
  return mpc_gain_matrix(p)[:, 0, :].copy()


def mpc_gain_matrix(p: dict):
  """the full gain matrix (len(MPC_VGRID) x MPC_NH x (2 + MPC_NH + 1)): u_j = K_j . [kappa_n, a_prev, kappa_p(0 .. NH)], j = 0 .. NH - 1
  (row 0 = mpc_gain_rows)"""
  import numpy as np
  qy, qp, rd, ru = (10.0 ** float(p[k]) for k in ('wy', 'wpsi', 'wdu', 'wu'))
  qa = 10.0 ** MPC_WA
  nc = 4 + MPC_NH + 1
  rows = np.zeros((len(MPC_VGRID), MPC_NH, 2 + MPC_NH + 1))
  for iv, v in enumerate(MPC_VGRID):
    v2 = v * v
    al = math.exp(-MPC_DTB / mpc_tau(p, v))
    Fx = np.zeros((4, nc))
    Fx[:, :4] = np.eye(4)
    Fu = np.zeros((4, MPC_NH))
    Rc, Ru = [], []
    for j in range(MPC_NH):
      ec = np.zeros(nc)
      eu = np.zeros(MPC_NH)
      eu[j] = 1.0
      if j == 0:
        ec[3] = -1.0
      else:
        eu[j - 1] = -1.0
      s = math.sqrt(rd)
      Rc.append(s * ec)
      Ru.append(s * eu)
      ec = np.zeros(nc)
      eu = np.zeros(MPC_NH)
      eu[j] = 1.0
      ec[4 + min(j + 1, MPC_NH)] = -v2
      s = math.sqrt(ru)
      Rc.append(s * ec)
      Ru.append(s * eu)
      nFx = np.zeros_like(Fx)
      nFu = np.zeros_like(Fu)
      nFx[0] = Fx[0] + MPC_DTB * v * Fx[1]
      nFu[0] = Fu[0] + MPC_DTB * v * Fu[1]
      nFx[1] = Fx[1] + MPC_DTB * v * Fx[2]
      nFx[1, 4 + j] -= MPC_DTB * v
      nFu[1] = Fu[1] + MPC_DTB * v * Fu[2]
      nFx[2] = al * Fx[2] + (1.0 - al) / v2 * Fx[3]
      nFu[2] = al * Fu[2] + (1.0 - al) / v2 * Fu[3]
      nFu[3, j] = 1.0
      Fx, Fu = nFx, nFu
      s = math.sqrt(qy)
      Rc.append(s * Fx[0])
      Ru.append(s * Fu[0])
      s = math.sqrt(qp)
      Rc.append(s * Fx[1])
      Ru.append(s * Fu[1])
      ec = Fx[2].copy()
      ec[4 + j + 1] -= 1.0
      s = math.sqrt(qa) * v2
      Rc.append(s * ec)
      Ru.append(s * Fu[2])
    Rc = np.array(Rc)
    Ru = np.array(Ru)
    K = -np.linalg.solve(Ru.T @ Ru, Ru.T @ Rc)
    rows[iv] = K[:, 2:]
  return rows


def ff_table_inverse(raw: float, v_ego: float) -> float:
  """exact inverse of ff_raw (raw units in, signed lateral acceleration out, m/s^2): the acceleration whose table command is raw; on
  the table's plateau (its top: 409 raw at <= 32 km/h, falling to 358.0 raw at >= 111 km/h since 20 Nov 2026; 360.3 there 16 - 20 Nov
  2026, 388.55 at <= 32 km/h before that) the first acceleration that reaches it; beyond the top the same as the top"""
  if raw == 0.0:
    return 0.0
  r = abs(raw)
  j, w = _table_speed_cell(v_ego)
  t0, t1 = CMD_RAW[j], CMD_RAW[j + 1]
  top = _table_top_raw(j, w)
  if r > top:
    r = top
  an = A_NODES
  a = an[-1]
  for i in range(len(an) - 1):
    c0 = _row_blend(t0[i], t1[i], w)
    c1 = _row_blend(t0[i + 1], t1[i + 1], w)
    if c1 >= r:
      a = an[i] + (r - c0) * (an[i + 1] - an[i]) / (c1 - c0)
      break
  return a if raw > 0.0 else -a


def ff_table_top(raw: float, v_ego: float) -> bool:
  """|raw| at or above the table's top at v_ego (the plateau, where ff_table_inverse answers the knee). Raw units on both sides and
  the same expression as table_raw's plateau, so every command ff_raw returns on the plateau tests True, also after the clip to the
  cap (the top never exceeds the table's largest cell, <= 409, so the clip leaves it unchanged; tops above the cap are not clipped here)."""
  j, w = _table_speed_cell(v_ego)
  return abs(raw) >= _table_top_raw(j, w)


def mpc_ramp_envelope(T: list, up_block: float, down_block: float) -> list:
  """backward pass: the trajectory closest to T that the ramp can follow (per block at most up_block more |x|, down_block less, crossing
  zero = shrink to 0 then grow) and that is never later than T"""
  E = list(T)
  for j in range(len(T) - 2, -1, -1):
    y = E[j + 1]
    if y >= 0.0:
      hi = y + down_block
      lo = y - up_block if y >= up_block else -down_block * (1.0 - y / up_block)
    else:
      lo = y - down_block
      hi = y + up_block if -y >= up_block else down_block * (1.0 + y / up_block)
    t = T[j]
    E[j] = lo if t < lo else (hi if t > hi else t)
  return E


def mpc_ramp_anticipation(t: float, e: float, lam_in: float, lam_out: float) -> float:
  """lam_in x the growing part of t -> e + lam_out x the shrinking part (crossing zero: shrink to 0, then grow); continuous"""
  if t * e >= 0.0:
    return (lam_in if abs(e) >= abs(t) else lam_out) * (e - t)
  return lam_out * (-t) + lam_in * e


def stiction_predicted(x: float, held_raw: float, v_ego: float) -> float:
  """InsterStictionFriction's term (raw, v0-internal sign) for an intended wheel rate x (deg/s) and held torque held_raw, wheel at rest
  (no fade): the plan-predicted value the ramp-aware MPC uses"""
  if x == 0.0:
    return 0.0
  if v_ego >= SHAPE_W_BP[1]:
    w = SHAPE_W
  elif v_ego <= SHAPE_W_BP[0]:
    w = SHAPE_W_LOW
  else:
    w = SHAPE_W_LOW + (SHAPE_W - SHAPE_W_LOW) * (v_ego - SHAPE_W_BP[0]) / (SHAPE_W_BP[1] - SHAPE_W_BP[0])
  q = x / w
  s = 1.0 - math.exp(-q * q)
  if x < 0.0:
    s = -s
  hs = math.sqrt(held_raw * held_raw + HELD_H0 * HELD_H0) - HELD_H0
  amplitude = FRICTION_A + (FRICTION_B_IN if x * held_raw > 0.0 else FRICTION_B_OUT) * hs
  if amplitude > FRICTION_MAX:
    amplitude = FRICTION_MAX
  return amplitude * s


MPC_VGRID = tuple(float(v) for v in range(1, 46))                    # m/s
MPC_TG = tuple(round(0.05 * i, 3) for i in range(31))                # s after the frame: the frame profile grid
MPC_TAUS = tuple(MPC_DTB * j for j in range(MPC_NH + 1))             # preview offsets


class InsterMPC:
  """The MPC on top of the PID (see above). observe_model() every controlsd step (active or not), update() on active steps, reset()
  while lateral control is inactive. Signs: v0-internal curvatures (desired and measured curvature as v0 uses them)."""

  def __init__(self, dt: float, params: dict | None = None, model_t_idxs=None, ramp_aware: dict | None = None,
               ramp: tuple[float, float] = (MPC_RAMP_UP, MPC_RAMP_DOWN)):
    """ramp_aware: the ramp-aware sub-option's parameters (MPC_RAMP_PARAMS; None = off); ramp: the car-side ramp (raw per step, |command|
    growing / shrinking): latcontrol_torque_v0 passes the car's CarControllerParams STEER_DELTA_UP / DOWN"""
    import numpy as np
    if abs(dt - MPC_DT) > 1e-9:
      raise ValueError(f'InsterMPC is built for dt {MPC_DT} (blocks of {MPC_NBLK} steps), got {dt}')
    self.np = np
    self.p = dict(MPC_PARAMS if params is None else params)
    self.ramp_up, self.ramp_down = float(ramp[0]), float(ramp[1])
    if not (self.ramp_up > 0.0 and self.ramp_down > 0.0):
      raise ValueError(f'InsterMPC: ramp {ramp}')
    self.ra = None
    if ramp_aware is not None:
      ra = {k: float(ramp_aware[k]) for k in MPC_RAMP_RANGES}
      for k, (lo, hi) in MPC_RAMP_RANGES.items():
        if not (math.isfinite(ra[k]) and lo <= ra[k] <= hi):
          raise ValueError(f'InsterMPC ramp-aware: {k} = {ra[k]} outside {lo} .. {hi}')
      if any(ra[k] != 0.0 for k in ('ra_in_lo', 'ra_in', 'ra_out_lo', 'ra_out', 'ra_pd')):
        self.ra = ra
    if self.ra is not None:
      self.full = mpc_gain_matrix(self.p)    # start-up: never in the control loop
      self.rows = self.full[:, 0, :].copy()
    else:
      self.rows = mpc_gain_rows(self.p)      # start-up: never in the control loop
    self.vgrid0 = MPC_VGRID[0]
    self.al_h = 1.0 - math.exp(-dt / MPC_TAU_H)
    self.taus = np.array(MPC_TAUS)
    self.tg = np.array(MPC_TG)
    self.t_idxs = None if model_t_idxs is None else np.array(model_t_idxs, dtype=np.float64)
    # model frame bookkeeping (kept across resets: the frame stream does not stop when lateral control does)
    self.frame_id = None
    self.row = None
    self.age = 0
    self.lane_change = 0
    self.overruns = 0
    self.n_solve = 0
    self.w = 0.0
    self.bad = False                         # non-finite solve: fallback held until the next finite solve
    self.reset()

  def reset(self) -> None:
    self.fresh = True
    self.ra_s0 = self.ra_s1 = 0.0            # ramp-aware: the shift at the block's start / end
    self.ra_ka = 0.0                         # ramp-aware: the nominal response to the shift (reference-follow)
    self.ra_abuf = [0.0] * (MPC_NBLK + 1)
    self.ra_ant = 0.0
    self.ra_pdn = 0                          # ramp-aware: solves in a row with the predicted release flip at now (the pre-drop's end)

  # ---- model frames ---------------------------------------------------------------------------------------------------------------
  def frame_row(self, yaw_rate, v_x):
    """instantaneous plan curvature on MPC_TG (s after the frame) from one model frame (lists on the model's T_IDXS)"""
    np = self.np
    yr = np.interp(self.tg, self.t_idxs, np.asarray(yaw_rate, dtype=np.float64))
    vx = np.interp(self.tg, self.t_idxs, np.asarray(v_x, dtype=np.float64))
    return yr / np.maximum(vx, 1.0)

  def observe_model(self, model_v2) -> None:
    """one controlsd step: a new modelV2 frame restarts the age, otherwise the frame ages by one step"""
    if model_v2 is not None and self.t_idxs is not None and len(model_v2.orientationRate.z) == len(self.t_idxs) \
       and len(model_v2.velocity.x) == len(self.t_idxs):
      if model_v2.frameId != self.frame_id:
        self.frame_id = model_v2.frameId
        self.row = self.frame_row(model_v2.orientationRate.z, model_v2.velocity.x)
        self.age = 0
      else:
        self.age += 1
      # capnp enum (SubMaster reader: _DynamicEnum, int() raises) -> its raw value; plain ints (tests) pass through
      lcs = model_v2.meta.laneChangeState
      self.lane_change = int(getattr(lcs, 'raw', lcs))
    else:
      self.age += 1

  def set_frame(self, row, age: int, lane_change: int) -> None:
    """test hook (kit-vs-car match): the frame profile / age / lane-change state of this step, as the kit has them"""
    self.row = None if row is None else self.np.asarray(row, dtype=self.np.float64)
    self.age = age
    self.lane_change = lane_change

  # ---- preview ---------------------------------------------------------------------------------------------------------------------
  def preview(self, kd: float, v_ego: float, lat_delay: float):
    np = self.np
    P = np.empty(MPC_NH + 1)
    back = (lat_delay - self.taus) / MPC_DT
    m = back >= 0.0
    idx = np.clip(back[m], 0.0, MPC_NBUF - 1.0)
    P[m] = np.interp((MPC_NBUF - 1.0) - idx, np.arange(MPC_NBUF, dtype=np.float64), self.kbuf)
    fut = None
    if self.row is not None and self.age <= MPC_AGE_MAX and self.lane_change == 0:
      a0 = 0.075 + MPC_DT * self.age
      k_now = float(np.interp(lat_delay + a0, self.tg, self.row))
      if abs(k_now - kd) * v_ego * v_ego <= MPC_ANCHOR:
        fut = np.interp(self.taus[~m] + a0, self.tg, self.row) + (kd - k_now)
    P[~m] = kd if fut is None else fut
    lim = MPC_A_LIM / max(v_ego * v_ego, 1.0)
    np.clip(P, -lim, lim, out=P)
    return P

  # ---- one active step -------------------------------------------------------------------------------------------------------------
  def update(self, v_ego: float, kd: float, k_meas: float, lat_delay: float, steering_pressed: bool, la0: float, slope_raw: float,
             clock=None, steer_deg_per_curvature: float = 0.0) -> tuple[float, float]:
    """(kappa_ref, delta): the P / I reference curvature and the feed-forward lateral-acceleration shift for this step.
    la0: v0's unshifted feed-forward lateral acceleration (gravity-adjusted, offset removed); slope_raw: |d table / d a| at la0 in raw per
    m/s^2 (the caller's ff table); clock: optional monotonic clock for the solve budget (None: no budget check);
    steer_deg_per_curvature: R(v) (deg of steering wheel per 1/m, the vehicle model's; the ramp-aware stiction prediction)"""
    np = self.np
    v2 = v_ego * v_ego
    v2c = v2 if v2 > 1.0 else 1.0
    if self.fresh:
      self.kbuf = np.full(MPC_NBUF, kd)
      self.k_nom = k_meas
      self.a_prev = kd * v2
      self.u0 = self.a_prev
      self.abuf = [self.a_prev] * (MPC_NBLK + 1)
      self.h = 0.0
      self.delta = 0.0
      self.nb = 0
      self.bad = False
      self.fresh = False
      self.ra_s0 = self.ra_s1 = 0.0
      self.ra_pdn = 0
      self.ra_ka = 0.0
      self.ra_abuf = [0.0] * (MPC_NBLK + 1)
    self.kbuf[:-1] = self.kbuf[1:]
    self.kbuf[-1] = kd
    fv = mpc_fade(self.p, v_ego)
    ok = not steering_pressed and self.lane_change < 2 and fv > 0.0
    plan = None
    t0 = None                                # solve-budget clock: from the solve's start to the end of the ramp-aware shift
    if self.nb % MPC_NBLK == 0:
      if fv > 0.0:
        t0 = clock() if clock is not None else None
        P = self.preview(kd, v_ego, lat_delay)
        rows = self.rows
        vv = min(max(v_ego, MPC_VGRID[0]), MPC_VGRID[-1])
        i = min(int(vv - self.vgrid0), len(MPC_VGRID) - 2)
        fr = vv - MPC_VGRID[i]
        Kr = rows[i] + fr * (rows[i + 1] - rows[i])
        u0 = float(Kr[0] * self.k_nom + Kr[1] * self.a_prev + Kr[2:] @ P)
        self.bad = not math.isfinite(u0)
        if self.bad:
          u0 = kd * v2
          if not math.isfinite(u0):
            u0 = 0.0
        al_ = MPC_A_LIM if MPC_A_LIM > abs(kd) * v2 else abs(kd) * v2
        u0 = al_ if u0 > al_ else (-al_ if u0 < -al_ else u0)
        if self.ra is not None and not self.bad:
          # ramp-aware: the planned command over the horizon, the same c as u0
          Kf = self.full[i] + fr * (self.full[i + 1] - self.full[i])
          U = Kf[:, 0] * self.k_nom + Kf[:, 1] * self.a_prev + Kf[:, 2:] @ P
          U = np.clip(U, -al_, al_)
          U[0] = u0
          plan = (P, lat_delay, self.u0, U)
        elif self.bad:
          # non-finite solve: no ramp-aware shift (not the last block's values) while the fallback fades the MPC out
          self.ra_s0 = self.ra_s1 = 0.0
          self.ra_pdn = 0
        self.a_prev, self.u0 = self.u0, u0
        self.n_solve += 1
      else:
        self.a_prev = self.u0 = kd * v2
        self.ra_s0 = self.ra_s1 = 0.0
        self.ra_pdn = 0
    if self.overruns >= 3 or self.bad:
      ok = False
    s_ = (self.nb % MPC_NBLK + 1) / MPC_NBLK
    a_cmd = self.a_prev + s_ * (self.u0 - self.a_prev)
    self.nb += 1
    self.abuf.append(a_cmd)
    self.abuf.pop(0)
    al_n = math.exp(-MPC_DT / mpc_tau(self.p, v_ego))
    self.k_nom = al_n * self.k_nom + (1.0 - al_n) * self.abuf[0] / v2c
    if not math.isfinite(self.k_nom):
      self.k_nom = k_meas
    self.h += self.al_h * ((1.0 if ok else 0.0) - self.h)
    fallback = self.h < 0.05
    if fallback:
      self.k_nom = k_meas
      self.a_prev = self.u0 = kd * v2
      self.abuf = [kd * v2] * (MPC_NBLK + 1)
      if self.ra is not None:
        self.ra_s0 = self.ra_s1 = 0.0
        self.ra_pdn = 0
        self.ra_ka = 0.0
        self.ra_abuf = [0.0] * (MPC_NBLK + 1)
    w = mpc_strength(self.p, v_ego) * self.h * fv
    self.w = w
    tgt = w * (a_cmd - kd * v2)
    if self.ra is not None:
      if plan is not None:
        s0, s1 = self._ramp_shift(plan, v_ego, kd, la0, w, steer_deg_per_curvature)
        if fallback:
          # computed (so the solve budget sees its cost and can recover) but not used: no shift in the fallback
          self.ra_pdn = 0
        else:
          self.ra_s0, self.ra_s1 = s0, s1
      ant = self.h * fv * (self.ra_s0 + s_ * (self.ra_s1 - self.ra_s0))
      self.ra_ant = ant
      tgt += ant
      self.ra_abuf.append(ant)
      self.ra_abuf.pop(0)
      self.ra_ka = al_n * self.ra_ka + (1.0 - al_n) * self.ra_abuf[0] / v2c
      if not math.isfinite(self.ra_ka):
        self.ra_ka = 0.0
    if t0 is not None:
      # the budget covers the solve and the ramp-aware shift; three solves in a row over it -> fallback from the next step
      self.overruns = self.overruns + 1 if clock() - t0 > MPC_BUDGET_S else 0
    slope = slope_raw if slope_raw > MPC_SLOPE_MIN else MPC_SLOPE_MIN
    d_ = tgt - self.delta
    grow = abs(tgt) > abs(self.delta) and tgt * self.delta >= 0.0
    lim = (self.ramp_up if grow else self.ramp_down) / slope
    jl = MPC_JERK_MAX * MPC_DT
    lim = lim if lim < jl else jl
    self.delta += lim if d_ > lim else (-lim if d_ < -lim else d_)
    if not math.isfinite(self.delta):
      self.delta = 0.0
    kref = kd + w * (self.k_nom - kd)
    if self.ra is not None:
      kref += self.ra_ka
    if not math.isfinite(kref):
      kref = kd
    return kref, self.delta

  def _ramp_shift(self, plan, v_ego: float, kd: float, la0: float, w: float, r_deg: float) -> tuple[float, float]:
    """the ramp-aware shift (m/s^2) at the block's start and end (steps 2 - 6 above), feed-forward quantities only"""
    np = self.np
    P, ld, ap, U = plan
    ra = self.ra
    v2 = v_ego * v_ego
    ldc = ld if ld > MPC_DT else MPC_DT
    kmh = v_ego * 3.6
    st_on = ra['ra_st'] != 0.0 or ra['ra_pd'] != 0.0
    fpd = ra['ra_pd'] * _mpc_pwl(kmh, (MPC_V_GLO, MPC_V_GHI, ra['ra_v0_out']), (1.0, 1.0, 0.0))
    cap = MPC_RAMP_CAP
    T, Rq, PD, F01 = [], [], [], []
    t0s, gmax, jf = 0.0, 0.0, -1
    dn_b = self.ramp_down * MPC_NBLK
    for j in range(MPC_NH + 1):
      tj = j * MPC_DTB
      kdj = kd if j == 0 else float(np.interp(ld + tj, self.taus, P))
      aj = ap if j == 0 else float(U[j - 1])
      Fj = la0 + v2 * (kdj - kd) + w * (aj - v2 * kdj)
      Tj = ff_raw(Fj, v_ego)
      if j < 2:
        F01.append(Fj)
      if j == 0:
        t0s = 1.0 if Tj > 0.0 else (-1.0 if Tj < 0.0 else 0.0)
      Rj = Tj
      if st_on and t0s != 0.0:
        # beyond the preview's reach (lat_delay + t + lead > the last preview offset) the plan's wheel rate is held at its last valid value
        tx = MPC_TAUS[-1] - ld - ra['ra_lead']
        tx = tj if tj < tx else (tx if tx > 0.0 else 0.0)
        xj = r_deg * (float(np.interp(ld + tx + ra['ra_lead'], self.taus, P)) - float(np.interp(tx + ra['ra_lead'], self.taus, P))) / ldc
        if xj * t0s < 0.0 and Tj * t0s > 0.0:      # the plan unwinds against the torque held now: the gap, latched
          m = abs(stiction_predicted(xj, Tj, v_ego))
          if m > gmax:
            gmax = m
        Rj = Tj - t0s * ra['ra_st'] * gmax
        if jf < 0 and gmax > 0.0:
          jf = j
      if j == 0:
        self.ra_pdn = self.ra_pdn + 1 if jf == 0 else 0
      # the pre-drop ends ra_pd_t after the predicted flip reaches now, removed at the down rate (plan only)
      dec = 0.0
      if jf >= 0:
        e = (j - jf + (self.ra_pdn - 1 if jf == 0 else 0)) * MPC_DTB - ra['ra_pd_t']
        if e > 0.0:
          dec = e * (dn_b / MPC_DTB)
      g = fpd * gmax - dec
      dj = Tj - t0s * (g if g > 0.0 else 0.0)
      T.append(cap if Tj > cap else (-cap if Tj < -cap else Tj))
      Rq.append(cap if Rj > cap else (-cap if Rj < -cap else Rj))
      PD.append(cap if dj > cap else (-cap if dj < -cap else dj))
    up_b = self.ramp_up * MPC_NBLK
    E = mpc_ramp_envelope(T, up_b, dn_b)
    ER = mpc_ramp_envelope(Rq, up_b, dn_b) if gmax > 0.0 and ra['ra_st'] != 0.0 else None
    ED = mpc_ramp_envelope(PD, up_b, dn_b) if gmax > 0.0 and fpd != 0.0 else None
    lam_in = _mpc_pwl(kmh, (MPC_V_GLO, MPC_V_GHI, ra['ra_v0']), (ra['ra_in_lo'], ra['ra_in'], 0.0))
    lam_out = _mpc_pwl(kmh, (MPC_V_GLO, MPC_V_GHI, ra['ra_v0_out']), (ra['ra_out_lo'], ra['ra_out'], 0.0))
    s = []
    for j in (0, 1):
      A = mpc_ramp_anticipation(T[j], E[j], lam_in, lam_out)
      if ER is not None:
        ar = lam_out * ((ER[j] - Rq[j]) - (E[j] - T[j]))
        A += 0.0 if ar * t0s > 0.0 else ar
      if ED is not None:
        ap_ = ED[j] - E[j]
        A += 0.0 if ap_ * t0s > 0.0 else ap_
      base = F01[j] if ff_table_top(T[j], v_ego) else ff_table_inverse(T[j], v_ego)
      s.append(ff_table_inverse(T[j] + A, v_ego) - base if A != 0.0 else 0.0)
    if not (math.isfinite(s[0]) and math.isfinite(s[1])):
      return 0.0, 0.0
    return s[0], s[1]


def ff_table_slope_raw(lateral_accel: float, v_ego: float) -> float:
  """|d ff_raw / d a| (raw per m/s^2) at lateral_accel, central difference over +-0.05 m/s^2 (the MPC's ramp conversion; the table
  at the fixed factor F0)"""
  return abs(ff_raw(lateral_accel + 0.05, v_ego) - ff_raw(lateral_accel - 0.05, v_ego)) / 0.1


# ---------------------------------------------------------------------------------------------------------------------------------
# Plan at crawl speed (with "F" only; controlsd, crawl_plan_curvature). Below ~1 m/s the model's desired curvature collapses towards
# straight although the turn goes on (LOG, owner's drives 0000007[26f]/8[78]/9[7b], 26 Oct 2026):
#   * modeld converts the planned heading to curvature with v floored at 1 m/s (drive_helpers.curv_from_psis, CODE): the plan shrinks
#     by v / 1 m/s below 1 m/s (logged action.desiredCurvature reproduced from the logged plan to 1e-10);
#   * the plan's own heading change also straightens on the approach to a stop: without the floor it still gives only 0.2-0.6 of the
#     curvature the car was in at 1 m/s, while the model's current yaw rate / v still matches it (model lookahead unreliable there).
# At standstill lateral is inactive and the plan is the measured curvature (stock). In between, "F" pulled the wheel towards straight.
# Rule: a road's curvature changes with distance travelled, not with time. Below CRAWL_PLAN_SPEED the plan moves from the previous plan
# towards the model's by at most c x vEgo x dt (c in 1/m per metre travelled):
#   * towards straight (|curvature| down, up to zero): c = CRAWL_STRAIGHTEN_PER_M + |previous plan| / CRAWL_STRAIGHTEN_LENGTH
#     (a constant rate plus a proportional relaxation over CRAWL_STRAIGHTEN_LENGTH metres, which bounds a hold of a tight curve);
#   * away from straight (further into the turn, from zero, or past zero to the other side): c = CRAWL_TURN_IN_PER_M;
#   both open linearly from CRAWL_PLAN_RELEASE_SPEED to at least CRAWL_PER_M_RELEASE at CRAWL_PLAN_SPEED; from CRAWL_PLAN_SPEED up the
#   plan is the model's (a gap left by a hard acceleration through 1.4 m/s is closed by clip_curvature's jerk limit, 0.0255 1/m per step).
# Worst cases (100 Hz with clip_curvature, extra heading / lateral offset vs following the model): creep at 0.5 m/s out of a curve
# whose plan goes straight at once: 0.1 1/m (204 deg wheel) 4.0 deg / 0.08 m, 0.2 1/m (full lock) 11.4 deg / 0.35 m; S-bend at creep:
# no plan step above 7 deg steering wheel per 10 ms; turn-in from a residual opposite curvature of -0.01 / -0.03 1/m: crosses zero
# after 0.24 / 0.65 m of travel.
# Stateless here: the state is controlsd's previous desired curvature, which is the measured curvature whenever lateral is inactive
# (standstill, disengaged); while the driver steers (steeringPressed) controlsd passes the measured curvature instead of the previous
# plan, so the plan starts from the driver's wheel and F does not pull against it.
CRAWL_PLAN_SPEED = 1.4                 # m/s (5 km/h): unchanged from here up
CRAWL_PLAN_RELEASE_SPEED = 1.0         # m/s: the limits start to open here (the floor of curv_from_psis)
CRAWL_STRAIGHTEN_PER_M = 0.04          # 1/m per metre: constant part of the rate towards straight
CRAWL_STRAIGHTEN_LENGTH = 2.0          # m: proportional part, |previous plan| / this (0.2 1/m -> 0.1 1/m per metre more)
CRAWL_TURN_IN_PER_M = 0.4              # 1/m per metre away from straight (0 -> 0.1 1/m in 0.25 m)
CRAWL_PER_M_RELEASE = 1.0              # 1/m per metre: both rates are at least this at CRAWL_PLAN_SPEED (0.014 1/m per 10 ms step)


def _crawl_rate(c: float, v_ego: float) -> float:
  if v_ego <= CRAWL_PLAN_RELEASE_SPEED:
    return c
  w = (v_ego - CRAWL_PLAN_RELEASE_SPEED) / (CRAWL_PLAN_SPEED - CRAWL_PLAN_RELEASE_SPEED)
  return c + w * (max(c, CRAWL_PER_M_RELEASE) - c)


def crawl_plan_curvature(v_ego: float, prev_curvature: float, new_curvature: float, dt: float) -> float:
  """the plan's desired curvature at crawl speed (rule above): new_curvature from CRAWL_PLAN_SPEED up; below, prev_curvature moved
  towards new_curvature by the distance travelled in this step (v_ego * dt), first towards straight, then away from it"""
  if v_ego >= CRAWL_PLAN_SPEED:
    return new_curvature
  ds = max(v_ego, 0.0) * dt
  k = prev_curvature
  if k != 0.0 and (new_curvature - k) * k < 0.0:
    # towards straight: to the model's plan if it is on this side, else to zero
    target = new_curvature if new_curvature * k > 0.0 else 0.0
    c = _crawl_rate(CRAWL_STRAIGHTEN_PER_M + abs(k) / CRAWL_STRAIGHTEN_LENGTH, v_ego)
    if abs(target - k) > c * ds:
      return k - math.copysign(c * ds, k)
    ds -= abs(target - k) / c
    k = target
    if k == new_curvature:
      return k
  # away from straight (further into the turn, from zero, or past zero) with the distance left in this step
  step = _crawl_rate(CRAWL_TURN_IN_PER_M, v_ego) * ds
  delta = new_curvature - k
  return k + (delta if abs(delta) <= step else math.copysign(step, delta))
