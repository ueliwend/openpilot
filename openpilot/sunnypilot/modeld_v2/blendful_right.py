"""
Right-line Blendful ("keep right", task A8): follows the right lane line (or road edge) at a speed dependent gap, never left of the lane
centre, and hands back to regular upstream Blendful where the right reference is not usable.  Design: inster-dev
results/2026-11-12_a8_right_line_blendful/DESIGN.md rev 5.1 / 6.2 (section letters B.. below refer to it); implementation round 2
(results/2026-11-12_a8_impl_r2) answers the E1 replay causes C1-C11 / K1 (results/2026-11-12_a8_replay), round 3 Part 1
(results/2026-11-12_a8_impl_r3) the review of round 2: trigger aggregator with per-trigger obstacle sides (B1), the yield cap whenever this
instance runs (B2), yield state reset while fading (S2), non-finite guard (S3), centre-limit hysteresis (S4), whole update time (S5).

Everything is expressed as a lateral plan shift (plan_correction.py): the profile amplitude k0 is the quantity that is blended, capped
and rate limited; the instantaneous desired-curvature correction is c = F k0 (F per frame with the plan's own v_x(0), C11).

Junctions (owner 20:55, Q10): in mode Right line a junction episode lets both corrections fade through the final limiter and the model
steers alone; Regular is unchanged.  Appendix J of the design (hold / latch / ramp context / split classifier) is documentation only.

Signs: model frame [forward, right, down], y > 0 is right; curvature > 0 is a right turn.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2.blendful import Blendful, LANE_WIDTH_DEFAULT, LINE_STD, LOOKAHEAD_TIME, MIN_LOOKAHEAD, MIN_SPEED
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants, Plan
from openpilot.sunnypilot.modeld_v2.plan_correction import LC_FACTOR, approach_length, fit_amplitude, instant_gain, profile_length, shift_plan, \
  smoothstep
from openpilot.sunnypilot.modeld_v2.radar_clearance import RadarClearance, RadarFrame, clearance_q

X_IDXS = np.array(ModelConstants.X_IDXS)
NX = len(X_IDXS)

# modes (BlendfulMode param: 0 Regular, 1 Right line; with Blendful off the mode is OFF)
MODE_OFF, MODE_REGULAR, MODE_RIGHT = 0, 1, 2

# geometry (B1, B8)
W_R = 0.81  # m, rear outer wheel edge from the car centreline
L_D = 1.95  # m, device ahead of the no-slip point
EDGE_EXTRA = 0.1  # m, the radar's roadside rule reads the right edge this much further in (owner 16:55; the lane limit uses EDGE_ADJUST)
GAP_SPEEDS = (50 / 3.6, 120 / 3.6)  # m/s, the gap is gap_low at and below 50 km/h, gap_high from 120 km/h (rev 8 item 4; was 100 km/h)
LINE_BOUND = 0.2  # m, rear wheel stays this far from the right line (plus off-tracking)
EDGE_BOUND = 0.3  # m, same for a clear right edge
# measurement filter (B2)
MEAS_TAU = 0.5  # s
COAST_Q, COAST_MAX, REINIT_Q = 0.3, 1.0, 0.5
# reference formation (B3)
# Keep Right lane limit (owner 22 Nov 2026 02:31, inster-dev docs/decisions/2026-11-22.md; design results/2026-11-22_kr_lane_limit/DESIGN.md).
# Per side (right and left alike), replacing rev 9b's soft blend of the line and the edge, its confidence push, the line hold and the left
# ConfGate:
# (1) the adjusted road edge is the filtered road edge moved EDGE_ADJUST toward the lane centre;
# (2) the raw lane limit is the filtered line where the line is present (its confidence through the 0.5 s filter above LINE_PRESENT_Q) and
#     lies closer to the lane centre than the adjusted edge, else the adjusted edge (per point; without road edges in the model output: the
#     line);
# (3) the lane limit is that raw limit through a motion compensated first-order filter that moves toward the lane centre with LIMIT_TAU_IN and
#     outward with LIMIT_TAU_OUT (the conservative side);
# (4) the unified confidence (at the look-ahead): the inner one's confidence when the line and the adjusted edge are UNIFY_SPAN or more apart,
#     the higher one's when they coincide, a smoothstep between (a line that is not present does not count: the edge's confidence);
# (5) the weighted line strength is the unified confidence through a first-order filter falling with STRENGTH_TAU_WEAKER and rising with
#     STRENGTH_TAU_STRONGER, starting at 0 after a (re)start (rev 9b final's seed is not kept, see WeightedStrength).
EDGE_ADJUST = 0.25  # m
LINE_PRESENT_Q = 0.1
LIMIT_TAU_IN = 0.1  # s
LIMIT_TAU_OUT = 1.5  # s
UNIFY_SPAN = 0.25  # m
STRENGTH_TAU_WEAKER = 1.0  # s
STRENGTH_TAU_STRONGER = 2.0  # s
PLAUS_TOL, WIDTH_RANGE = 0.3, (2.0, 8.0)
# correction (B4, B11)
STRENGTH_RIGHT_ONLY = 0.8
RISING_STRENGTH = False  # owner 17:24: flat 0.8; True = 0.8 -> 1.0 with |k_m| v^2 over 0.18 .. 0.53 m/s^2 (one-line option)
FIT_WINDOW = (0.5, 1.5)  # of L_a
ERROR_CLIP = 1.0  # m
D_MAX = 1.0  # m, the fitted profile amplitude is clipped here (C9)
BUILD, RELEASE, FADING_RELEASE, SWERVE_RELEASE = 0.5, 2.0, 0.5, 5.0  # m/s^3, final limiter (blendful.py:57-60; 5 = controlsd's limit)
# authority (B5)
# ground-fixed target T_lim (B5 step 3, C1): glide rate in both directions, lag-bound rate, far points re-seeded from T_raw
TARGET_RATE = 0.25  # m/s, both directions (rev 6.3: the speed of moves to the right is set by the final move-speed limit)
LAG_BOUND, LAG_RATE = 1.0, 0.5  # m, m/s: where the target lags its raw value by more, that point moves at LAG_RATE (still glide-limited)
RESEED_LOOKAHEADS = 2.0  # points beyond 2 L take T_raw every frame (rev 6.4)
# final move-speed limit (B5 step 4b, rev 6.5 / 6.7): the approach to the right reference grows at this rate.  Rev 8 item 5 (owner 15 Nov
# 09:27 / 09:13): ONE fixed sideways speed for the car's move and the radar object bound's release (radar_clearance, passed in as rise);
# replaces r_ref 0.042 m/s and the 0.05 m/s car move speed
MOVE_SPEED = 0.2  # m/s
CAR_LEFT_HYST = 0.02  # m, hysteresis of 'car left of the centre' for the larger-of rule (rev 6.12, R4-S2)
# Keep Right build 18 Dec 2026, C2 (owner 18 Dec 01:35, inster-dev results/2026-12-18_keep_right_build): in Right line, Regular Blendful's
# centring share fades with the WEAKER lane line's confidence (smoothstep 0.3 -> 0.6).  Between two clear lines it is today's; between
# weak lines, and with one line faint or missing, the model's own path drives where Keep Right is weak (Blendful Off behaviour there).
# This replaces the 13 Nov 11:23 rule ("where Keep Right hands back, Right line behaves like Regular") for the weak-line case.  While
# the left blinker fades Keep Right out, Regular's share comes back with the same fade (owner 12 Nov 17:06: the left blinker hands back
# to upstream centring); the Regular hand-back window (mode Regular) keeps Regular's full share.
REGULAR_SHARE_LINES_Q = (0.3, 0.6)  # (-2.0, -1.0) switches C2 off (factor 1 always; the log field stays)
C2_BACK_DONE = 1e-6  # in Regular the instance runs until C2's factor is within this of 1 (then Regular's own correction, no visible step)
# A8 (b): an outward switch of the right reference never holds the Keep Right target left of the centre limit (MoveSpeedLimit); False = before
A8_SWITCH_CAP = True
SMOOTH_STAGE_TAU = 0.25  # s, each of the two stages of SmoothFactor (the factor's value and rate stay continuous)
# Keep Right build 18 Dec 2026, B3c (owner 18 Dec 01:35): Keep Right's share gives way continuously to the driver's torque against its
# delivered correction: factor 1 at or below DRIVER_YIELD_TORQUE[0], 0 at or above [1] (raw carState.steeringTorque; steeringPressed is at
# 150), smoothstep between, through a two-stage SmoothFactor (falls with 2 x 0.25 s, about 0.5 s; returns after the let-go with
# DRIVER_YIELD_TAU_RISE in its first stage).  Like the detector's factor it hands the share to the model's own path, not to Regular; no
# threshold switch, no dwell, no reset.
DRIVER_YIELD_TORQUE = (30.0, 120.0)  # (1e9, 2e9) switches B3c off (factor 1 always; the log field stays)
# smooth sign of the correction, k / (|k| + eps), so a correction near 0 does not flip the yield each frame; eps is the curvature amplitude of
# a 1 cm shift at the frame's speed (6 x 0.01 m / L_c^2), so the torque thresholds hold at every speed for shifts well above 1 cm (review
# round 2 S1: a fixed 1e-4 1/m was a 22 cm shift at 120 km/h and raised the thresholds there)
DRIVER_YIELD_SIGN_SHIFT = 0.01  # m
DRIVER_YIELD_TAU_RISE = SMOOTH_STAGE_TAU  # s, first stage of the return after the let-go (the fast return, owner 18 Dec 14:05)
# Driver line (owner 22 Dec 2026 19:12; inster-dev results/2026-12-22_cooperative_steering_follow_line): when the driver clearly holds the
# car on another line (torque sustained in one direction, not a resting hand), the line all corrections steer to is shifted slowly toward
# where he holds the car, until the torque he needs is about 0.  One lateral offset delta (m, model frame: > 0 right), added ONCE to the
# final correction target of BlendfulCorrection (modes Regular and Right line), outside every share: it equals shifting Keep Right's target
# (its fit is linear) and Regular's / the model's path by delta, so nothing pulls back against it and B3c's yield (Keep Right's share on his
# present torque, fast) and this offset (on his torque held over a distance, slow) add without counting twice: once his torque is ~0, B3c's
# factor is 1 again and the offset holds the line.  P / I / D in controlsd keep their full strength around the shifted line.
#  - engagement: the filtered torque above DRIVER_LINE_ENGAGE in one direction for DRIVER_LINE_ONSET metres (distance, smoothstep) arms the
#    adoption; below it the engagement decays over DRIVER_LINE_DECAY metres; a reversal of his torque restarts it.
#  - rate: engagement x smoothstep(|torque| over DRIVER_LINE_TORQUE) x the room factor x r(v), r(v) = R tanh(K v / R) (one C2 curve over the
#    whole speed range: distance-based K at low speed, at most R m/s); fades to 0 toward the override (DRIVER_LINE_OVERRIDE, a manoeuvre)
#  - room: the car stays DRIVER_LINE_ROOM inside the line (LINE_BOUND) / edge (EDGE_BOUND) bounds Keep Right uses, |delta| <= DRIVER_LINE_MAX
#  - forget: kept DRIVER_LINE_HOLD metres after the last adoption, then back to 0 at half the rate with a soft landing; at once (2x the
#    rate) on a blinker, a junction / roundabout episode, a line jump, a radar clearance no-growth or swerve hand-over, or once either
#    ego lane line has been missing for DRIVER_LINE_LINES_GONE metres (no adoption then either); reset with the correction's own release (lane change, lateral
#    control off, below MIN_SPEED, mode Off, invalid input)
#  - smoothness: every step of the target rate passes two first-order stages, so delta's rate is C1 and delta C2; the delivered correction
#    passes the final limiter as before
DRIVER_LINE = True  # False = off (the class is not consulted: the car as before, bit for bit)
DRIVER_LINE_OFF_DONE = 1e-4  # m (and m/s): setting off, an adopted line this close to 0 ends (task 2026-12-23-04)
DRIVER_LINE_TORQUE_TAU = 0.5  # s, first-order filter of carState.steeringTorque (the resting hand's zero-mean jitter)
DRIVER_LINE_ENGAGE = 50.0  # raw: the filtered torque above this in one direction counts toward the onset distance
# onset distance held above DRIVER_LINE_ENGAGE (m): engagement 0 -> 1 (smoothstep) between a + b v and c + d v (straight lines in v, one
# smooth curve each over the whole speed range): 30 km/h 18 -> 37 m (2.2 -> 4.4 s), 100 km/h 38 -> 76 m (1.4 -> 2.7 s)
DRIVER_LINE_ONSET = ((10.0, 1.0), (20.0, 2.0))  # ((a m, b s), (c m, d s))
DRIVER_LINE_DECAY = 150.0  # m: the engagement falls by 1 over this distance while the torque is below DRIVER_LINE_ENGAGE
DRIVER_LINE_TORQUE = (25.0, 45.0)  # raw: adoption weight 0 -> 1 of the filtered torque once engaged (the residual he keeps: ~25-30 raw)
DRIVER_LINE_OVERRIDE = (130.0, 150.0)  # raw: the weight falls back to 0 toward steeringPressed (150): a full override is a manoeuvre
DRIVER_LINE_RATE_K = 0.004  # m of line shift per m driven at full weight, low speed (0.3 m in 75 m)
DRIVER_LINE_RATE_MAX = 0.08  # m/s, the rate's ceiling (tanh), so r(v) is one C2 curve over the whole speed range
DRIVER_LINE_MAX = 1.0  # m
DRIVER_LINE_ROOM = 0.2  # m: the adoption toward a side fades out within this of that side's bound (and of DRIVER_LINE_MAX)
DRIVER_LINE_HOLD = 300.0  # m: the adopted line is kept this far after the last adoption
DRIVER_LINE_BACK = 0.5  # share of r(v) for the return to the normal line after the hold
DRIVER_LINE_LAND = 20.0  # m: soft landing of a return: rate <= |delta| v / DRIVER_LINE_LAND
DRIVER_LINE_EVENT_RATE = 2.0  # share of r(v) for the return at a blinker / junction / line jump
DRIVER_LINE_STAGE_TAU = SMOOTH_STAGE_TAU  # s, each of the two stages of the rate
DRIVER_LINE_ACTIVE_W = 0.05  # adoption weight above which the hold distance restarts
DRIVER_LINE_LINES_GONE = 10.0  # m with either ego lane line missing before that counts as an event (one bad frame does not)
# Keep Right C2 shape + line filter (owner 22 Dec 2026 00:19; inster-dev results/2026-12-22_keep_right_c2_filter):
# (1) INPUT_TIME_FILTER 'brown': the four motion compensated input filters (lines, edges) keep a level and a drift per point (Brown's
#     double exponential, discount exp(-dt / MEAS_TAU) per frame) instead of the first-order MEAS_TAU filter: a line whose position the
#     model revises steadily is followed without the first-order filter's 0.5 s delay (no lag on a steady drift), a constant passes
#     unchanged.  'first' = the first-order filter as before, the DEFAULT: on the drives Brown's filter weakened Keep Right's pull by
#     22 % and shifted the line left (D < -5 cm) more often (16 -> 17 % of frames; push 3+ drives 20 -> 23 %), the kind of shift drivers
#     correct (inster-dev results/2026-12-18_steering_corrections_by_kind); kept selectable for the owner's decision.
# (2) FINAL_SHAPE: while the right-line instance runs and no radar clearance yield or hand-over holds, the final limiter's rate limits
#     (BUILD away from 0, RELEASE / FADING_RELEASE toward 0) become an S-shaped transition: the delivered correction's rate follows the
#     rate that closes the error in one frame, within those limits and a braking curve, and may change by at most its largest rate limit /
#     SHAPE_SNAP_TIME per second (the same both ways, so jitter does not bias it).  A target that moves within the limits with a slowly
#     changing rate is followed without lag, as before; a step or frame-to-frame jitter no longer steps the rate (curvature C1 in time,
#     heading C2).  Mode Regular, the yields and the hand-over keep the limiter as before (no growth toward an obstacle is carried on by a
#     rate); the rate they deliver is kept, so the next shaped frame starts from it.  False = the limiter as before everywhere.
INPUT_TIME_FILTER = 'first'
FINAL_SHAPE = True
SHAPE_TAU = 0.05  # s, one frame
SHAPE_SNAP_TIME = 0.5  # s: the largest rate limit is reached at the earliest after this
SHAPE_BRAKE = 0.5  # the braking curve's deceleration, share of the rate's change limit (no overshoot of a step)
SHAPE_DONE = 1e-7  # 1/m: within this of the target with a rate below this per frame the shaper sits on the target (a release ends at 0)
AUTHORITY_LIMITED_TIME = 2.0  # s: Regular delivered while T_RL is right of the centre this long -> 'authority-limited' (C611-2)
# measurement-filter rotation lever (B2, rev 6.3): "design" = lever x (scale 1, default); "model_axis" = lever x vEgo / v_x(0)
ROTATION_SCALES = ("design", "model_axis")
# delivered right-line share (rev 6.10, log): the right-line correction, or the larger of Regular's and it while T_RL is left of the centre
DELIVER_RIGHT_LINE, DELIVER_REGULAR, DELIVER_LARGER_RIGHT_LINE = 0, 1, 2
FILTER_ROTATION_SCALE = "design"
# yields (B6, C7, C8)
Q_NO_GROWTH, Q_CAP_START, Q_CAP_FULL = 0.1, 0.15, 0.2
USUAL_TAU, USUAL_TAU_AROUND = 10.0, 20.0  # s
SWERVE_YIELD = (0.2, 0.45)  # m, upstream Blendful's YIELD (blendful.py)
# rev 8 item 2 (owner 15 Nov 09:11 / 09:41): the obstacle detector scales Keep Right's strength down continuously with its deviation (the
# swerve value): factor 1 at or below the lower level, 0 at or above the upper level, linear between, smoothed by a 1 s low-pass like the
# strength.  Review B1 / S3 (owner 13 Nov 09:27 / 11:23: hand over to the model's path, not to Blendful; Right line = Regular where it hands
# back): the filtered factor multiplies Keep Right's share a k_R in Right line (not a, not Regular's share), so the scale-down goes to the
# model's own path; with a = 1 factor 0 = correction 0 = the hand-over level.
# Owner 15 Nov 10:53 (docs/decisions/2026-11-15.md, on the measurement inster-dev results/2026-11-15_rev8_constants at adaea0f4): the safer
# side at all speeds: the scale-down starts at the 75th percentile of the normal deviation, strength zero and hand-over at the 95th.  Each
# band's pair sits at its band centre, linear over speed between the centres, held outside them: <= 50 km/h band 18-50 km/h (the detector
# runs from MIN_SPEED 18 km/h) -> 34 km/h; 50-80 km/h -> 65 km/h; 80-120 km/h -> 100 km/h (held above 120 km/h).  The 50-120 km/h lower
# levels are interpolated from the measurement's time-above table (EST) until the exact p75 values are posted.
# Rows: (band centre km/h, lower m, upper m).
DETECTOR_LEVELS = ((34.0, 0.22, 0.55), (65.0, 0.07, 0.25), (100.0, 0.04, 0.14))
# rev 8 items 1a / 3: a right reference with q_R above this (the strength's zero point, STRENGTH_Q[0]) is usable for the radar's line filters
REF_USABLE_Q = 0.2
# jumps (B5 table, C6)
JUMP_LINE, JUMP_EDGE, JUMP_FRAMES, JUMP_HOLD, JUMP_WEIGHT = 0.6, 1.2, 2, 2.0, 0.5  # m, m, frames, s, candidate weight
# junctions (B7); all thresholds are EST start values, set on E1
CUE_WIDEN_FRAME, CUE_WIDEN_TIME, CUE_EDGE_DIV, CUE_EDGE_ANGLE = 0.5, 0.5, 0.6, 4.0  # m, m, m, deg
CUE_GORE_SEP, CUE_GORE_SPREAD, CUE_KINK, CUE_BEND = 0.6, 0.5, 4.0, 0.5  # m, m, deg, b
EPISODE_ON_TIME, EPISODE_QUIET_TIME, EPISODE_QUIET_DIST = 0.2, 2.0, 30.0  # s, s, m
EPISODE_WIDENING, EPISODE_WIDENING_TIME, EPISODE_MAX = 0.15, 1.0, 300.0  # m, s, m
WIDTH_TAU, WIDTH_STALE, WIDTH_REMEASURE = 10.0, 20.0, 2.0  # s
# road class (B5 table, C4)
ROAD_DWELL = 5.0  # s
# Keep Right off on marked roads (owner 23 Dec 2026 11:54 "yes": Keep Right is switched off on roads with a centre line and on motorways;
# inster-dev results/2026-12-23_kr_marked_road_gate).  A slow gate per road stretch, by distance, not per frame:
#  - evidence per frame from the model's lane geometry in the look-ahead window GATE_X: 'marked' = the left inner line is there
#    (probability smoothstep GATE_LINE_Q) AND it bounds a lane, i.e. the left line lies at most GATE_LANE_W from the right reference (the
#    right inner line where it is there, else the right road edge moved EDGE_ADJUST in), so a core-lane road (dashed cycle-lane lines, no
#    centre line) or a road with edge lines only stays 'unmarked'; above GATE_MARKED it counts toward marked, below GATE_UNMARKED toward
#    unmarked, between it holds.  Optional map hint (RightInputs.map_marked: mapd's speed limit >= GATE_MAP_SPEED or a mapped motorway exit
#    ahead) counts toward marked over the shorter GATE_MAP_CLOSE, but only while the camera does not see an unmarked road (evidence above
#    GATE_UNMARKED; review S2: unmarked rural roads with a 100 km/h limit in Austria);
#  - an evidence integrator z in [0, 1] moves by the distance driven: up over GATE_CLOSE metres of marked evidence, down over GATE_OPEN
#    metres of unmarked evidence; the gate closes (Keep Right off) when z reaches 1 and opens when it is back at 0 (hysteresis over the
#    whole range: the gate cannot flip again within min(GATE_CLOSE, GATE_OPEN) metres; standing still moves nothing);
#  - the factor g fades between 1 and 0 over GATE_FADE metres as a smootherstep of the distance (6p^5 - 15p^4 + 10p^3: value, slope and
#    curvature continuous at both ends); g multiplies the event factors that hand Keep Right's share back to Regular (like the blinker or a
#    junction), so with the gate closed only Right line's C2 share is left: Regular's centring between two clear lines, the model's own path
#    where a line is weak or missing (e.g. a centre line without a right edge line; not Regular's single-line centring, review M1); the
#    strength filter and the final S-shaper smooth it further.  With the gate open g is exactly 1.0: the car as before, bit for bit (the gate resets and reads nothing else).
# KeepRightMarkedRoadsOff (BOOL, default on) switches it (RightInputs.road_gate); off = g fades back to 1 and stays there (the class keeps
# running for the log).
GATE_X = (9.0, 25.0)  # m, look-ahead window of the lane geometry (model grid points inside it)
GATE_LINE_Q = (0.35, 0.65)  # left inner line probability: 0 -> 1 (smoothstep)
GATE_LANE_W = (4.2, 4.7)  # m, left line to the right reference: a lane (1) -> a core lane / the whole road (0) (smoothstep)
GATE_MARKED, GATE_UNMARKED = 0.7, 0.3  # per-frame evidence thresholds (between: hold)
GATE_CLOSE = 150.0  # m of marked evidence to close the gate (Keep Right off)
GATE_OPEN = 200.0  # m of unmarked evidence to open it again
GATE_MAP_CLOSE = 50.0  # m with the map hint to close it
GATE_MAP_SPEED = 100.0 / 3.6  # m/s, mapd speed limit at or above which the map hint holds
GATE_FADE = 100.0  # m, the fade of g in either direction
GATE_KR_ON, GATE_KR_OFF = 0, 1  # gate state (log): Keep Right allowed / switched off (marked road)
# yield trigger aggregation (B6 / C8; review B1, N10)
SIDE_RIGHT, SIDE_LEFT = 1, -1
BOTH_SIDES = (SIDE_RIGHT, SIDE_LEFT)
LOG_SIDE_BOTH = 2  # log value of the yield side while both directions are capped
# left-limit formula hysteresis (review S4): two references from q > 0.5 on both sides, back to one when either falls below 0.4
CENTRE_BOTH_ON, CENTRE_BOTH_OFF, CENTRE_SIDE_SWITCH, CENTRE_DWELL = 0.5, 0.4, 0.1, 0.5  # quality, quality, quality, s (rev 6.3)
# episode end reasons and road classes (log)
END_NONE, END_QUIET, END_WIDENING, END_MAX = 0, 1, 2, 3
ROAD_EDGES, ROAD_SHARED, ROAD_LANES, ROAD_MOTORWAY = 0, 1, 2, 3


def ss(z):
  return smoothstep(z)


def quad_interp(xq, xs, ys):
  """Three point Lagrange interpolation on the (non uniform) model grid, exact for parabolas; beyond the last point it extrapolates the
  last parabola (a frame moves the grid by v dt only), below the first point xq is clamped."""
  xq = np.maximum(np.asarray(xq, dtype=float), xs[0])
  j = np.clip(np.searchsorted(xs, xq) - 1, 0, len(xs) - 2)
  j = np.where(j > len(xs) - 3, len(xs) - 3, j)
  x0, x1, x2 = xs[j], xs[j + 1], xs[j + 2]
  y0, y1, y2 = ys[j], ys[j + 1], ys[j + 2]
  return (y0 * (xq - x1) * (xq - x2) / ((x0 - x1) * (x0 - x2)) + y1 * (xq - x0) * (xq - x2) / ((x1 - x0) * (x1 - x2)) +
          y2 * (xq - x0) * (xq - x1) / ((x2 - x0) * (x2 - x1)))


def shaped_rate(rate: float, e: float, r_up: float, r_dn: float, acc: float, dt: float) -> float:
  """One frame of the S-shaped transition (FINAL_SHAPE) toward a target e away (e = target - value); returns the new rate.  The wanted rate
  closes e within SHAPE_TAU, within [-r_dn, r_up] and the braking curve sqrt(2 SHAPE_BRAKE acc |e|) (it can still arrive without
  overshoot); the rate moves to it by at most acc dt per frame, so it never steps."""
  r_brk = float(np.sqrt(2.0 * SHAPE_BRAKE * acc * abs(e)))
  want = float(np.clip(e / SHAPE_TAU, -min(r_dn, r_brk), min(r_up, r_brk)))
  return rate + float(np.clip(want - rate, -acc * dt, acc * dt))


def gap_for_speed(v_ego: float, low: float, high: float) -> float:
  return float(np.interp(v_ego, GAP_SPEEDS, (low, high)))


def motion_predict(y_prev: np.ndarray, vx0: float, yaw_rate: float, dt: float, scale: float = 1.0) -> np.ndarray:
  """Own-motion prediction of a lateral position profile into the next car frame (B2): shifted by the model's v_x(0) dt, rotated by the
  yaw step, with the device's lever arm and the rear axle's own arc.  Shared by the input filters and the ground-fixed target.
  scale = vEgo / v_x(0): the lines' x axis carries the model's distance scale (x_model = x_true v_x(0) / vEgo), so the rotation acts at the
  true distance x_model * scale + l_d + vEgo dt / 2 (DESIGN check 19; for scale = 1 this is the formula of B2 verbatim)."""
  return quad_interp(X_IDXS + vx0 * dt, X_IDXS, y_prev) - yaw_rate * dt * (X_IDXS * scale + L_D + vx0 * scale * dt / 2)


class InputFilter:
  """Motion compensated first order filter of one 33 point lateral position (B2).  Rev 5 (K1): the shift is the model's own speed
  v_x(0) of the raw plan times the true frame interval dt (the lane lines' x axis carries the model's distance scale)."""
  def __init__(self, tau: float = MEAS_TAU):
    self.tau = tau
    self.y = np.zeros(NX)
    self.y_pred = np.zeros(NX)
    self.innovation = np.zeros(NX)
    self.q = 0.0
    self.initialized = False
    self.gap = 0.0
    self.coast = False
    self.reinit = False
    self.step = np.zeros(NX)  # on a re-initialisation (or coast expiry) frame: the jump of the estimate against its own prediction
    self.slope = np.zeros(NX)  # INPUT_TIME_FILTER 'brown': the estimate's own drift, m/s per point (carried along the lane)

  def predict(self, vx0: float, yaw_rate: float, dt: float = DT_MDL, scale: float = 1.0) -> np.ndarray:
    return motion_predict(self.y, vx0, yaw_rate, dt, scale)

  def update(self, y_meas: np.ndarray, q_meas: float, vx0: float, yaw_rate: float, dt: float = DT_MDL,
             scale: float = 1.0) -> tuple[np.ndarray, float]:
    q_meas = float(np.clip(q_meas, 0.0, 1.0))
    self.reinit = False
    self.step = np.zeros(NX)
    alpha = dt / (dt + self.tau)
    was_initialized = self.initialized
    pred_prev = self.predict(vx0, yaw_rate, dt, scale)
    if self.initialized:
      pred = pred_prev
      self.y_pred = pred
      self.innovation = y_meas - pred
      if q_meas >= COAST_Q:
        self.gap, self.coast = 0.0, False
        if INPUT_TIME_FILTER == 'brown':  # level and drift, discount lam per frame (no lag on a steady drift)
          lam = float(np.exp(-dt / self.tau))
          slope = np.interp(X_IDXS + vx0 * dt, X_IDXS, self.slope)
          pred = pred + slope * dt
          self.y_pred = pred
          self.innovation = y_meas - pred
          self.y = pred + (1.0 - lam ** 2) * q_meas * self.innovation
          self.slope = slope + (1.0 - lam) ** 2 * q_meas * self.innovation / dt
        else:
          self.y = pred + alpha * q_meas * self.innovation
        self.q = q_meas
      else:
        self.gap += dt
        self.slope = np.zeros(NX)
        if self.gap <= COAST_MAX:
          self.coast = True
          self.y = pred
          self.q = q_meas * (1.0 - self.gap / COAST_MAX)
        else:
          self.initialized, self.coast = False, False
          self.y, self.q = np.array(y_meas, dtype=float), 0.0
    else:
      self.y = np.array(y_meas, dtype=float)
      self.y_pred = self.y.copy()
      self.innovation = np.zeros(NX)
      self.slope = np.zeros(NX)
      self.coast = False
      if q_meas > REINIT_Q:
        self.initialized, self.reinit, self.gap = True, True, 0.0
        self.q = q_meas
      else:
        self.q = 0.0
    if was_initialized != self.initialized:  # re-initialised from the measurement, or the coast expired: a step that is not road
      self.step = self.y - pred_prev
    return self.y, self.q


class LaneLimit:
  """Keep Right lane limit, steps 1-3 (owner 22 Nov 2026 02:31), one side; side = +1 right (outward = larger y), -1 left.  Reads the filtered
  line and edge (InputFilter outputs) and the line's confidence through its 0.5 s filter.  The raw limit is the line where it is present and inward of the
  adjusted edge, else the adjusted edge (per point); the limit follows it through a motion compensated first-order filter, LIMIT_TAU_IN
  toward the lane centre and LIMIT_TAU_OUT outward (per point, by the direction of its innovation).
  The switch part (B5 amendment 1, for the move-speed limit): the share of the limit's change that comes from a change of the selection
  (line <-> adjusted edge) or a candidate's re-initialisation step, not from the road.  Such a jump J enters a carried remainder Z; each
  frame the filter absorbs the fraction alpha of its innovation, and alpha Z of that is switch part (Z -= alpha Z).  So an outward switch is
  rebased in the move-speed limit as the limit creeps out (the target then approaches at MOVE_SPEED), and the road's own motion is not."""
  def __init__(self, side: int):
    self.side = side
    self.y: np.ndarray | None = None
    self.sel_prev: np.ndarray | None = None
    self.z = np.zeros(NX)
    self.raw = np.zeros(NX)
    self.sel = np.zeros(NX)
    self.present = False

  def update(self, y_line: np.ndarray, q_line: float, y_edge: np.ndarray, edge_ok: bool, vx0: float, yaw_rate: float, dt: float,
             scale: float, step_line: np.ndarray, step_edge: np.ndarray, q_edge: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    s = self.side
    adj = y_edge - s * EDGE_ADJUST
    self.present = bool(q_line > LINE_PRESENT_Q)
    if not edge_ok:  # no road edges in the model output: the line is the only candidate
      sel = np.ones(NX)
    elif self.present or q_edge <= LINE_PRESENT_Q:
      # the line where it lies inward of the adjusted edge; with neither candidate confident (no line present and the edge's confidence
      # not above the same level, e.g. the first frames after a restart, when both confidence filters start from 0) the inner of the two
      sel = (s * (y_line - adj) < 0.0).astype(float)
    else:
      sel = np.zeros(NX)
    raw = sel * y_line + (1.0 - sel) * adj
    jump = sel * step_line + (1.0 - sel) * step_edge
    if self.sel_prev is not None:
      jump = jump + (sel - self.sel_prev) * (y_line - adj)
    self.sel_prev, self.raw, self.sel = sel, raw, sel
    if self.y is None:  # (re)start: the limit starts at the raw limit (the move-speed limit is created on the same frame)
      self.y = raw.copy()
      self.z = np.zeros(NX)
      return self.y.copy(), np.zeros(NX)
    pred = motion_predict(self.y, vx0, yaw_rate, dt, scale)
    z = np.interp(X_IDXS + vx0 * dt, X_IDXS, self.z) + jump  # the remainder is carried along the lane like the move limit's start
    inward = s * (raw - pred) < 0.0
    alpha = np.where(inward, dt / (dt + LIMIT_TAU_IN), dt / (dt + LIMIT_TAU_OUT))
    self.y = pred + alpha * (raw - pred)
    sw = alpha * z
    self.z = z - sw
    return self.y.copy(), sw


def unified_confidence(y_line: float, q_line: float, y_edge_adj: float, q_edge: float, side: int, present: bool, edge_ok: bool) -> float:
  """Keep Right lane limit, step 4 (owner 22 Nov 2026 02:31), at one distance: line and adjusted edge UNIFY_SPAN or more apart -> the inner
  one's confidence; coinciding -> the higher confidence; between: smoothstep from the inner one's to the higher one.  A line that is not
  present does not count (the raw limit is the adjusted edge: its confidence) unless the edge's confidence is not above the same level either
  (the raw limit is then the inner of the two); without road edges the line's."""
  if not edge_ok:
    return float(q_line)
  if not present and q_edge > LINE_PRESENT_Q:
    return float(q_edge)
  line_inner = side * (y_line - y_edge_adj) < 0.0
  q_in = q_line if line_inner else q_edge
  q_hi = max(q_line, q_edge)
  return float(q_in + (q_hi - q_in) * smoothstep(1.0 - abs(y_line - y_edge_adj) / UNIFY_SPAN))


class WeightedStrength:
  """Keep Right lane limit, step 5 (owner 22 Nov 2026 02:31): the unified confidence through a first-order filter that falls with
  STRENGTH_TAU_WEAKER and rises with STRENGTH_TAU_STRONGER.  Start-up: 0 after a (re)start, rising with STRENGTH_TAU_STRONGER like any other
  rise.  Rev 9b final's seed (owner 22 Nov 00:37: the 5 s confidence part seeded at the first usable q_R) is not kept: it was made for the 5 s
  filter, and without rev 9b's unusable-reference event (which held the event part at 0 until then) it would step the strength from 0 to
  about 0.6 in one frame (results/2026-11-22_kr_lane_limit/DESIGN.md); with a 2 s rise the start is about as fast as base."""
  def __init__(self):
    self.q = 0.0

  def update(self, u: float, dt: float) -> float:
    tau = STRENGTH_TAU_WEAKER if u < self.q else STRENGTH_TAU_STRONGER
    self.q += (u - self.q) * dt / (dt + tau)
    return self.q


class GroundTarget:
  """Ground-fixed, rate-limited target T_lim (B5 step 3, C1, R5-3, rev 6.3 / 6.4).  Last frame's T_lim is predicted into the new car frame
  with the filters' motion model and then moves toward the raw target by at most TARGET_RATE x dt per point in either direction (the speed
  of moves to the right is set by the final move-speed limit, step 4b).  Where it lags the raw target by more than LAG_BOUND the rate
  rises to LAG_RATE (still glide-limited).  Points beyond the last frame's horizon, and every point beyond reseed_x (2 L), take the raw
  target every frame, so far-field prediction errors are not carried into the fit window.  Inside reseed_x its own state cannot jump."""
  def __init__(self):
    self.t: np.ndarray | None = None
    self.lag = np.zeros(NX)

  def reset(self):
    self.t = None
    self.lag = np.zeros(NX)

  def update(self, t_raw: np.ndarray, vx0: float, yaw_rate: float, dt: float, scale: float = 1.0, reseed_x: float | None = None) -> np.ndarray:
    if self.t is None:
      self.t = np.array(t_raw, dtype=float)
      self.lag = np.zeros(NX)
      return self.t.copy()
    pred = motion_predict(self.t, vx0, yaw_rate, dt, scale)
    pred = np.where(X_IDXS + vx0 * dt > X_IDXS[-1], t_raw, pred)
    diff = t_raw - pred  # > 0: the raw target is further right
    rate = np.where(np.abs(diff) > LAG_BOUND, LAG_RATE, TARGET_RATE) * dt
    self.t = pred + np.clip(diff, -rate, rate)
    if reseed_x is not None:
      self.t = np.where(X_IDXS > reseed_x, t_raw, self.t)
    self.lag = t_raw - self.t
    return self.t.copy()


class MoveSpeedLimit:
  """Final move-speed limit (B5 step 4b, rev 6.5 / 6.7; "Start and floor" rev 6.10; question 9; reviews K62-1, C63-1; impl reviews B3,
  R3-S1).  Same frame, lane coordinates, no lateral prediction.  Per window point the gap of the step-4 target to the right reference is
  G4 = Y_R - T4; G0 is the gap at the last reset, carried along the lane by the model's own travel and rebased by the switch part of the
  change of Y_R (amendment 1).  The weighted approach A = w (G0 - G), w = a s_R f_yieldR, grows by at most r_ref dt per frame, any
  decrease passes at once: A_lim = min(w (G0 - G4), A_prev + r_ref dt), G = max(G4, G0 - A_lim / w) (G = max(G4, G0) at w = 0).  The
  right-line target is T_RL = Y_R - G, **not floored at the centre limit** (rev 6.10; the left limit acts through the delivered correction,
  RightLineBlendful).  Reset (A = 0): G0 := the car's own gap Y_R(0), wherever the car is; no hold.  The rev 6.10 follow rule is removed (review
  of rev 6.15 item 2: it fired ~970 times per hour on logged drives and its purpose only existed in the crude loop)."""
  def __init__(self):
    self.g0: np.ndarray | None = None
    self.a_lim = np.zeros(NX)
    self.limiting = False
    self.u = np.zeros(NX)  # rev 6.15: unweighted approach U = G0 - G >= 0
    self.created = True  # rev 6.15: the first update after creation (start, lane-tracking restart) is a logged reset
    self.centre_cap = np.zeros(NX)  # A8: how far the centre-limit cap moved the start this frame, m

  def _start_at_the_car(self, yr0: float):
    self.g0 = np.full(NX, yr0)
    self.a_lim = np.zeros(NX)
    self.u = np.zeros(NX)

  def update(self, y_r: np.ndarray, t4: np.ndarray, w: float, switch_part: np.ndarray, vx0: float, dt: float, reset: bool,
             c_ctr: np.ndarray | None = None) -> np.ndarray:
    yr0 = float(y_r[0])
    g4 = y_r - t4
    self.centre_cap = np.zeros(NX)
    if self.g0 is not None:
      xs = X_IDXS + vx0 * dt
      g0 = np.interp(xs, X_IDXS, self.g0)
      self.u = np.interp(xs, X_IDXS, self.u)
      sw = switch_part
      if c_ctr is not None and A8_SWITCH_CAP:
        # A8 (Keep Right build 18 Dec 2026, owner 18 Dec 01:35; trace: inster-dev results/2026-12-18_keep_right_build): an OUTWARD switch
        # of the right reference (line -> edge, a re-initialisation step) is rebased only as far as it keeps the TARGET gap G0 - U within
        # the centre gap (or the limited target T4 where a safety bound puts it left of the centre).  Before, the whole switch part was
        # rebased so the target held still while the centre limit moved out with the new reference: the target stayed metres left of the
        # centre (logged to -50 m) and was approached back at 0.2 m/s only.  Now the target holds still as before while it is right of the
        # centre limit, and is carried out with the centre limit (at the lane limit's outward pace, 1.5 s) only where it would fall left of
        # it; the approach U already made is kept (review round 1 M1: capping G0 alone moved the target right by up to U at once).  The
        # start at the car (creation) and inward switches are unchanged.
        room = np.maximum(np.maximum(y_r - c_ctr, g4) - (g0 - self.u), 0.0)
        sw = np.where(switch_part > 0.0, np.minimum(switch_part, room), switch_part)
        self.centre_cap = switch_part - sw
      self.g0 = g0 + sw
      self.a_lim = np.interp(xs, X_IDXS, self.a_lim)
    self.created = False
    if reset or self.g0 is None:
      self._start_at_the_car(yr0)
      self.centre_cap = np.zeros(NX)
    return self._target(y_r, g4, w, dt)

  def _target(self, y_r: np.ndarray, g4: np.ndarray, w: float, dt: float) -> np.ndarray:
    """rev 6.15 (E1 on round 5: the weighted state A could go negative and G = G0 - A / w diverged as w fell): state G0 (start) and the
    unweighted approach U = G0 - G >= 0.  A step-4 target left of the start moves the start with it (G stays within [G4, G0]); a falling w
    keeps U (G continuous); rev 7: the unweighted U grows by <= r_ref dt; only the limiter's creation resets."""
    self.g0 = np.maximum(self.g0, g4)
    u_want = self.g0 - g4
    # rev 7 (owner 13 Nov 11:15-12:19, one continuous controller): only the growth of the UNWEIGHTED approach U is limited (<= MOVE_SPEED dt
    # per frame, rev 8 item 5); U is kept while the weight w falls and when it rises again, so after a drop-out the
    # correction returns at the strength filter's pace, not with a restarted slow move.  A decrease passes at once.
    self.u = np.minimum(u_want, self.u + MOVE_SPEED * dt)
    self.limiting = bool(np.any(self.u < u_want - 1e-9))
    self.a_lim = w * self.u
    return y_r - (self.g0 - self.u)


STRENGTH_TAU = 1.0  # s, rev 7 (owner 13 Nov 11:55): the strength a is a first-order low-pass of a* with this time constant
# rev 9b (owner 20:12 / 20:42 "especially the size of the partial swings is very uncomfortable"): the strength is split into its two parts.
# (1) The confidence part: Keep Right lane limit (owner 22 Nov 2026 02:31) step 5: the right side's weighted line strength (the unified
#     confidence through its asymmetric filter, STRENGTH_TAU_WEAKER / STRENGTH_TAU_STRONGER, from 0 after a (re)start) sets the
#     line-confidence strength (STRENGTH_Q ramp) and the fit strength s_R.  It replaces rev 9b's 5 s low-pass both ways, its hold while the
#     reference is unusable (review N1), the start-up seed and the unusable reference as an event (the weighted strength itself falls with
#     1 s, today's fade speed).
# (2) The event part: every hand-back factor (bend, line jump, plausibility, blinker, radar yield, radar health, junction, lane change / below
#     5 m/s, Regular) passes the strength filter, which falls with STRENGTH_TAU_DOWN (today's 1 s) and rises with STRENGTH_TAU_UP (owner
#     22 Nov 2026 00:37: 1 s).  a = strength(weighted line strength) x event filter.
STRENGTH_TAU_UP = 1.0  # s
STRENGTH_TAU_DOWN = STRENGTH_TAU  # s, today's fade speed (kept)
STRENGTH_Q = (0.2, 0.7)  # rev 7 (owner 13 Nov 11:59): strength 0 at a right-line confidence <= 0.2, 1 at >= 0.7, linear in between


def strength_from_confidence(q: float) -> float:
  return float(np.clip((q - STRENGTH_Q[0]) / (STRENGTH_Q[1] - STRENGTH_Q[0]), 0.0, 1.0))


def detector_levels(v: float) -> tuple[float, float]:
  """rev 8 item 2: the detector's lower and upper level (m) at speed v (m/s), linear over speed between the band centres of DETECTOR_LEVELS."""
  kmh = [r[0] / 3.6 for r in DETECTOR_LEVELS]
  return (float(np.interp(v, kmh, [r[1] for r in DETECTOR_LEVELS])), float(np.interp(v, kmh, [r[2] for r in DETECTOR_LEVELS])))


def detector_strength(swerve: float, lower: float, upper: float) -> float:
  """rev 8 item 2: factor on the strength target, 1 at swerve <= lower, 0 at swerve >= upper, linear between."""
  return float(np.clip((upper - swerve) / max(upper - lower, 1e-6), 0.0, 1.0))


class Authority:
  """rev 7 (owner 13 Nov 11:48 / 11:55): a = first-order low-pass of a* (tau 1 s), updated every frame; no dead band, dwell, hold or
  rate limits.  Ends within 1e-3 of 0 or 1 snap there (reviewer note 4) (a = 0 is regular upstream exactly; the filter alone would never reach it).
  Rev 9b: its own time constant while a* is above a (tau_up) and while it is below (tau_down); both default to STRENGTH_TAU."""
  def __init__(self, tau_up: float | None = None, tau_down: float | None = None):
    self.a = 0.0
    self.a_cmd = 0.0  # = a* of the last frame (log / no-growth cap)
    self.tau_up = STRENGTH_TAU if tau_up is None else tau_up  # read at construction, like the module's other constants
    self.tau_down = STRENGTH_TAU if tau_down is None else tau_down

  def update(self, a_star: float, dt: float = DT_MDL) -> float:
    self.a_cmd = a_star
    tau = self.tau_up if a_star > self.a else self.tau_down
    self.a += (a_star - self.a) * dt / (dt + tau)
    if abs(self.a - a_star) < 1e-3 and a_star in (0.0, 1.0):
      self.a = a_star
    return self.a


class SmoothFactor:
  """A factor on a correction, kept smooth in time (smoothness rule, owner 18 Dec 2026 00:32 / 00:36: no step in curvature or in
  curvature rate).  Two first-order stages in series: a step of the input gives an output that is continuous AND has a continuous rate
  (it starts with zero rate, peaks, and fades out exponentially).  The first stage may move faster one way than the other (tau_fall when
  its input is below it, tau_rise when above); the second stage is symmetric, so the output's rate stays continuous when the direction
  changes.  Seeded from the first input (no transient at a (re)start)."""
  def __init__(self, tau_fall: float = SMOOTH_STAGE_TAU, tau_rise: float = SMOOTH_STAGE_TAU, tau_out: float = SMOOTH_STAGE_TAU):
    self.tau_fall, self.tau_rise, self.tau_out = tau_fall, tau_rise, tau_out
    self.s1: float | None = None
    self.x = 1.0

  def seed(self, x: float):
    """Start from x (value and first stage), as if it had rested there: the next inputs glide away from it."""
    self.s1 = self.x = float(x)

  def update(self, u: float, dt: float) -> float:
    u = float(u)
    if self.s1 is None:
      self.s1 = self.x = u
      return self.x
    tau1 = self.tau_rise if u > self.s1 else self.tau_fall
    self.s1 += (u - self.s1) * dt / (dt + tau1)
    self.x += (self.s1 - self.x) * dt / (dt + self.tau_out)
    return self.x


class Timed:
  """Boolean that turns on after `on_time` of the condition being true and off only after `off_time` of it being false."""
  def __init__(self, off_time: float = 0.0, on_time: float = 0.0):
    self.off_time, self.on_time = off_time, on_time
    self.state, self.t_on, self.t_off = False, 0.0, 0.0

  def update(self, cond: bool) -> bool:
    if cond:
      self.t_on, self.t_off = self.t_on + DT_MDL, 0.0
      if self.t_on >= self.on_time:
        self.state = True
    else:
      self.t_on, self.t_off = 0.0, self.t_off + DT_MDL
      if self.t_off >= self.off_time:
        self.state = False
    return self.state


class JumpDetector:
  """Per-input jump detection (B5 table, C6): the innovation at x = L of the right line (threshold 0.6 m) or right edge (1.2 m) above its
  threshold for JUMP_FRAMES frames in a row, only on a candidate whose weight in the reference is >= 0.5 (and a confident input); the
  trip is held for JUMP_HOLD."""
  def __init__(self):
    self.count = [0, 0]
    self.hold = 0.0

  def update(self, innovations: tuple[float, float], weights: tuple[float, float], confident: tuple[bool, bool], dt: float = DT_MDL) -> bool:
    tripped = False
    for i, thr in enumerate((JUMP_LINE, JUMP_EDGE)):
      over = abs(innovations[i]) > thr and weights[i] >= JUMP_WEIGHT and confident[i]
      self.count[i] = self.count[i] + 1 if over else 0
      tripped |= self.count[i] >= JUMP_FRAMES
    self.hold = JUMP_HOLD if tripped else max(0.0, self.hold - dt)
    return self.hold > 0.0


class RoadClass:
  """Road class with hysteresis and a 5 s dwell (B5 table, C4); it resets no estimator.  Classes: edges only (no line), shared (narrow),
  lanes, motorway.  Thresholds: width 3.0 +- 0.15 m (motorway 3.3 +- 0.15 m), speed 22 +- 1 m/s, line quality 0.3 (enter) / 0.4 (leave)."""
  def __init__(self):
    self.cls: int | None = None
    self.cand: int | None = None
    self.t = 0.0

  def raw(self, v: float, q_l: float, q_r: float, width: float) -> int:
    cur = self.cls
    thr_q = 0.4 if cur == ROAD_EDGES else 0.3
    if q_l < thr_q and q_r < thr_q:
      return ROAD_EDGES
    if width < (3.15 if cur == ROAD_SHARED else 2.85):
      return ROAD_SHARED
    fast = v > (21.0 if cur == ROAD_MOTORWAY else 23.0)
    wide = width > (3.15 if cur == ROAD_MOTORWAY else 3.45)
    return ROAD_MOTORWAY if fast and wide else ROAD_LANES

  def update(self, v: float, q_l: float, q_r: float, width: float, dt: float = DT_MDL) -> int:
    new = self.raw(v, q_l, q_r, width)
    if self.cls is None:
      self.cls = new
    elif new == self.cls:
      self.cand, self.t = None, 0.0
    else:
      if new != self.cand:
        self.cand, self.t = new, 0.0
      self.t += dt
      if self.t >= ROAD_DWELL:
        self.cls, self.cand, self.t = new, None, 0.0
    return int(self.cls)


def smootherstep(z):
  z = float(np.clip(z, 0.0, 1.0))
  return z * z * z * (z * (6.0 * z - 15.0) + 10.0)


def gate_evidence(lines: np.ndarray, probs: np.ndarray, edges: np.ndarray | None) -> float:
  """Per-frame 'marked road' evidence in [0, 1] (ROAD_GATE): left inner line there x it bounds a lane.  lines: lane line y 4 x NX
  (model frame, y > 0 right), probs: the four lane line probabilities, edges: road edge y 2 x NX or None.  Non-finite input: 0.5 (hold)."""
  win = (X_IDXS >= GATE_X[0]) & (X_IDXS <= GATE_X[1])
  p_l = float(probs[1])
  if not np.isfinite(p_l):
    return 0.5
  q_line = float(ss((p_l - GATE_LINE_Q[0]) / (GATE_LINE_Q[1] - GATE_LINE_Q[0])))
  if q_line <= 0.0:
    return 0.0
  y_l = lines[1][win]
  p_r = float(probs[2])
  if np.isfinite(p_r) and p_r >= 0.5:
    y_r = lines[2][win]
  elif edges is not None:
    y_r = edges[1][win] - EDGE_ADJUST
  else:
    return 0.5
  w = float(np.median(y_r - y_l))
  if not np.isfinite(w):
    return 0.5
  q_lane = 1.0 - float(ss((w - GATE_LANE_W[0]) / (GATE_LANE_W[1] - GATE_LANE_W[0])))
  return q_line * q_lane


GATE_MAP_AGE = 3.0  # s: an older liveMapDataSP gives no map hint


def map_marked_hint(sm) -> bool:
  """RoadGate's map hint from mapd's liveMapDataSP (a SubMaster that holds it): a mapped motorway exit ahead on the car's carriageway, or
  a valid map speed limit of at least GATE_MAP_SPEED (motorways and expressways).  False without a recent message (no mapd, no map)."""
  try:
    if not sm.seen['liveMapDataSP'] or time.monotonic() - sm.recv_time['liveMapDataSP'] > GATE_MAP_AGE:
      return False
    m = sm['liveMapDataSP']
    return bool(m.motorwayExitAheadLeft or m.motorwayExitAheadRight or (m.speedLimitValid and m.speedLimit >= GATE_MAP_SPEED))
  except (KeyError, AttributeError):
    return False


class RoadGate:
  """Keep Right off on marked roads (ROAD_GATE; owner 23 Dec 2026 11:54): evidence integrator over distance with hysteresis over its whole
  range, and a distance smootherstep fade of the factor g (1 = Keep Right allowed, 0 = off)."""
  def __init__(self):
    self.z = 0.0  # evidence integrator: 0 = unmarked stretch, 1 = marked stretch
    self.state = GATE_KR_ON
    self.p = 0.0  # fade progress: 0 = g 1, 1 = g 0
    self.g = 1.0
    self.e = 0.5  # last frame's evidence (log)
    self.map = False  # last frame's map hint (log)

  def update(self, e: float, map_marked: bool, ds: float, enabled: bool = True) -> float:
    """e: gate_evidence of the frame, map_marked: the map hint, ds: metres driven this frame (>= 0).  Returns g (1.0 exactly while the
    gate is open and not fading, or while disabled)."""
    ds = max(float(ds), 0.0) if np.isfinite(ds) else 0.0
    self.e = float(e)
    self.map = bool(map_marked)
    if map_marked and e > GATE_UNMARKED:  # the map hint only speeds up a camera that does not see an unmarked road (review S2)
      self.z = min(1.0, self.z + ds / GATE_MAP_CLOSE)
    elif e >= GATE_MARKED:
      self.z = min(1.0, self.z + ds / GATE_CLOSE)
    elif e <= GATE_UNMARKED:
      self.z = max(0.0, self.z - ds / GATE_OPEN)
    if self.state == GATE_KR_ON and self.z >= 1.0:
      self.state = GATE_KR_OFF
    elif self.state == GATE_KR_OFF and self.z <= 0.0:
      self.state = GATE_KR_ON
    target = 1.0 if (enabled and self.state == GATE_KR_OFF) else 0.0
    step = ds / GATE_FADE
    self.p = min(target, self.p + step) if self.p < target else max(target, self.p - step)
    self.g = 1.0 if self.p <= 0.0 else 1.0 - smootherstep(self.p)
    return self.g


# ---------------------------------------------------------------------------------------------------------------------------------
# shape detectors (B7)
def bend_score(x: np.ndarray, y_right: np.ndarray, y_ref: np.ndarray, v_ego: float) -> tuple[float, float, float, float]:
  """Relative shape of the right line against the reference over [2 m, max(1.5 L, 25 m)]: d(x) = alpha x + beta x^2 / 2;
  b = max(ss((beta - 1/100) / (1/40 - 1/100)), ss((psi_end - th) / th)), th = 10 deg at <= 50 km/h falling to 3 deg at >= 100 km/h."""
  look = max(1.5 * v_ego, MIN_LOOKAHEAD)
  m = (x >= 2.0) & (x <= max(1.5 * look, 25.0))
  xm = x[m] - x[m][0]
  d = (y_right[m] - y_right[m][0]) - (y_ref[m] - y_ref[m][0])
  alpha, beta = np.linalg.lstsq(np.stack([xm, xm ** 2 / 2], 1), d, rcond=None)[0]
  psi_end = np.degrees(np.arctan(alpha + beta * xm[-1]))
  th = float(np.interp(v_ego * 3.6, (50.0, 100.0), (10.0, 3.0)))
  b = max(float(ss((beta - 1 / 100) / (1 / 40 - 1 / 100))), float(ss((psi_end - th) / th)))
  return float(alpha), float(beta), float(psi_end), float(b)


def cue_window(v_ego: float) -> tuple[float, float]:
  """The window of the in-frame widening and edge divergence cues: x = 0.25 L .. 1.5 L, or [5, 60] m while L sits at its floor (low speed)."""
  look = max(v_ego * LOOKAHEAD_TIME, MIN_LOOKAHEAD)
  if v_ego * LOOKAHEAD_TIME <= MIN_LOOKAHEAD:
    return 5.0, 60.0
  return 0.25 * look, 1.5 * look


def growth(x: np.ndarray, d: np.ndarray, xa: float, xb: float) -> float:
  """d(xb) - d(xa) of a profile d(x)."""
  return float(np.interp(xb, x, d) - np.interp(xa, x, d))


def cue_widening_frame(x: np.ndarray, y_l: np.ndarray, y_r: np.ndarray, v_ego: float) -> float:
  """Cue 1: growth of the lane width between the references along x, within the frame (no memory needed)."""
  xa, xb = cue_window(v_ego)
  return growth(x, y_r - y_l, xa, xb)


def cue_edge_divergence(x: np.ndarray, line_r: np.ndarray | None, edge_r: np.ndarray, y_l: np.ndarray | None, v_ego: float) -> tuple[float, float]:
  """Cue 3: how far the right road edge diverges (to the right) from the right line or from the left reference over the window; returns
  (growth in m, relative angle in degrees)."""
  xa, xb = cue_window(v_ego)
  g = [growth(x, edge_r - ref, xa, xb) for ref in (line_r, y_l) if ref is not None]
  best = max(g) if g else 0.0
  return best, float(np.degrees(np.arctan(best / (xb - xa))))


def cue_gore(x: np.ndarray, near: np.ndarray, far: np.ndarray) -> float | None:
  """Cue 4a: V shape.  The separation of the right line and the far-right line (or the right edge) falls to its minimum and rises again; the
  minimum (m) is returned when the separation has fallen by >= CUE_GORE_SPREAD to it and risen by >= CUE_GORE_SPREAD beyond it, else None."""
  m = (x >= 5.0) & (x <= 100.0)
  sep = (far - near)[m]
  i = int(np.argmin(sep))
  if i == 0 or i == len(sep) - 1:
    return None
  smin = float(sep[i])
  if np.max(sep[:i]) - smin >= CUE_GORE_SPREAD and np.max(sep[i + 1:]) - smin >= CUE_GORE_SPREAD:
    return smin
  return None


def cue_kink(x: np.ndarray, y_r: np.ndarray, y_ref: np.ndarray, v_ego: float) -> float:
  """Cue 4b: kink (deg) of the right line relative to the reference between two neighbouring windows [5 m, xm] and [xm, x_end]."""
  look = max(v_ego * LOOKAHEAD_TIME, MIN_LOOKAHEAD)
  x_end = max(1.5 * look, 25.0)
  xm = 0.5 * (5.0 + x_end)
  d = y_r - y_ref
  slopes = []
  for lo, hi in ((5.0, xm), (xm, x_end)):
    k = (x >= lo) & (x <= hi)
    slopes.append(float(np.polyfit(x[k], d[k], 1)[0]))
  return float(np.degrees(np.arctan(slopes[1]) - np.arctan(slopes[0])))


class WidthMemory:
  """Short width memory for the 'widening over time' cue only (B7, C2).  Low-passes the measured width (tau 10 s) whenever both references
  are clear and no episode runs; decreases are always accepted.  Stale after 20 s without an update (cue off while stale).  After an episode,
  when stale, or on a change of the reference type (lines / edges) it is re-measured: the median of the next 2 s of clear measurements."""
  def __init__(self):
    self.w = 0.0
    self.age = 0.0
    self.armed = False
    self.key = None
    self.buf: list[float] = []

  def remeasure(self):
    self.armed, self.buf = False, []

  def end_of_episode(self):
    self.remeasure()

  @property
  def stale(self) -> bool:
    return self.armed and self.age > WIDTH_STALE

  def update(self, width: float, clear: bool, episode: bool, key, dt: float = DT_MDL) -> None:
    if key != self.key:
      self.key = key
      self.remeasure()
    self.age += dt
    if self.stale:
      self.remeasure()
    if not clear or episode:
      return
    width = float(np.clip(width, *WIDTH_RANGE))
    if not self.armed:
      self.buf.append(width)
      if len(self.buf) * dt >= WIDTH_REMEASURE - 1e-9:
        self.w, self.armed, self.age, self.buf = float(np.median(self.buf)), True, 0.0, []
    else:
      self.w += (width - self.w) * dt / (dt + WIDTH_TAU)
      self.age = 0.0

  def excess(self, width: float) -> float | None:
    """Width minus the memory (cue 2), or None while the memory is not armed or stale."""
    return None if (not self.armed or self.stale) else float(width - self.w)


class JunctionEpisodes:
  """Junction episode state (B7): starts when any cue has held for 0.2 s; ends after no cue for 2 s and 30 m, or when no cue is active and
  the widening has been below 0.15 m for 1 s, or after 300 m (then the cues must clear once before a new episode can start)."""
  def __init__(self):
    self.reset()

  def reset(self):
    self.episode = False
    self.cue_t = 0.0
    self.quiet_t = self.quiet_d = self.low_t = 0.0
    self.dist = 0.0
    self.blocked = False
    self.ended = END_NONE
    self.model_alone_time = 0.0

  def update(self, cue: bool, widening: float | None, v: float, dt: float = DT_MDL) -> bool:
    ds = max(v, 0.0) * dt
    self.ended = END_NONE
    if not self.episode:
      if self.blocked:
        if not cue:
          self.blocked = False
        self.cue_t = 0.0
        return False
      self.cue_t = self.cue_t + dt if cue else 0.0
      if self.cue_t >= EPISODE_ON_TIME - 1e-9:
        self.episode, self.dist, self.quiet_t, self.quiet_d, self.low_t = True, 0.0, 0.0, 0.0, 0.0
      return self.episode
    self.dist += ds
    self.model_alone_time += dt
    if cue:
      self.quiet_t = self.quiet_d = 0.0
    else:
      self.quiet_t, self.quiet_d = self.quiet_t + dt, self.quiet_d + ds
    self.low_t = self.low_t + dt if (not cue and widening is not None and widening < EPISODE_WIDENING) else 0.0
    if self.dist >= EPISODE_MAX:
      self.ended, self.blocked = END_MAX, True
    elif self.quiet_t >= EPISODE_QUIET_TIME and self.quiet_d >= EPISODE_QUIET_DIST:
      self.ended = END_QUIET
    elif self.low_t >= EPISODE_WIDENING_TIME - 1e-9:
      self.ended = END_WIDENING
    if self.ended != END_NONE:
      self.episode, self.cue_t = False, 0.0
    return self.episode


# ---------------------------------------------------------------------------------------------------------------------------------
DETECT_WINDOW = (1.4, 1.6)  # s of travel: the detector's path offset is the mean over this stretch (owner 13 Nov 12:13)
OWN_MODEL_TAU = 1.0  # s: the model's heading return in the own-move estimate (EST; the A8 test loop's model)
OWN_DRIFT_TAU = 30.0  # s: high-pass of the own-move estimate (bounds a drift of the integrated estimate; slower than usual's 10 s)
OWN_PULLBACK = 0.7  # rho_hat: the model pull-back assumed in the estimate and (1 - rho_hat) the subtracted share (fix 1: re-tuned, was 0.35)
LAT_OFF_RESTART = 1.0  # s: latActive false longer than this, then true again, restarts the move limiter (fix 1 review S1)
OWN_MEASURED_MARGIN = 0.05  # m: the subtracted own move never exceeds the car's measured move relative to the right reference + this (fix 1)


class SwerveDetector:
  """Rev 7.1 single obstacle detector (owner 13 Nov 12:08 / 12:13): upstream Blendful's swerve test (blendful.py) with two changes.
  (a) offset = mean of (plan_y - lane centre) over the plan points from 1.4 s to 1.6 s of travel (upstream: the point at 1.5 s);
  (b) the sideways move our own delivered correction causes is estimated and subtracted from the offset before usual and swerve are formed:
      c_d = c through a first-order lag lat_action_t (actuator delay); fix 1 (owner 13 Nov 13:37 "Estimate it but don't let it exceed the
      limit"): psi' = v c_d - psi / OWN_MODEL_TAU - 2 v rho_hat y / L^2 (heading return and the model's pull-back toward its own path, so a
      steady correction gives the bounded y = c L^2 / (2 rho_hat), where it balances the pull), y' = v psi; y_own = y high-passed with 30 s;
      the subtracted part is clamped, sign-consistent, to the car's measured move relative to the right reference over the same 30 s
      high-pass (road part of the change of Y_R(0), switch part removed) + 0.05 m; k = 1 - rho_hat; offset = raw - k y_own_clamped.
      While lateral control is not engaged the estimate is frozen and usual is reset; at re-engagement both start again (fix 1, F1).
  Then upstream: usual = 10 s low-pass (20 s while going around), swerve = |offset - usual| - 0.25 |k| L^2 / 2,
  away = swerve - |(-centre_now - k y_own) - usual| (the car-departure term uses the car's position without our own move as well, otherwise
  our move would count twice), latch on away > the hand-over level (2 s after a turn), off at swerve < half of it or inside a curve.  Rev 8
  item 2: the hand-over level is the detector's upper level (was upstream's 0.2 m, with the release at 0.1 m); the swerve value scales the
  strength target (detector_strength) instead of the no-growth / cap rules.
  departure = offset - usual (> 0: the path moved right of its usual place: obstacle on the left)."""
  def __init__(self):
    self.reset()

  def reset(self):
    self.usual: float | None = None
    self.going_around = False
    self.since_turning = 0.0
    self.c_d = 0.0
    self.psi = 0.0
    self.y = 0.0
    self.y_lp = 0.0
    self.y_own = 0.0
    self.y_own_raw = 0.0
    self.measured = 0.0  # the car's cumulative move to the right relative to the right reference (switch part removed), m
    self.measured_lp = 0.0
    self.yr0_prev: float | None = None
    self.lat_active_prev = True
    self.offset = 0.0
    self.swerve = 0.0
    self.away = 0.0
    self.departure = 0.0

  def own_move(self, c: float, v: float, look: float, lat_action_t: float, yr0: float, sw0: float, dt: float) -> float:
    self.c_d += (c - self.c_d) * dt / (dt + max(lat_action_t, 1e-3))
    self.psi += (v * self.c_d - self.psi / OWN_MODEL_TAU - 2.0 * v * OWN_PULLBACK * self.y / max(look, 1.0) ** 2) * dt
    self.y += v * self.psi * dt
    self.y_lp += (self.y - self.y_lp) * dt / (dt + OWN_DRIFT_TAU)
    self.y_own_raw = self.y - self.y_lp
    if self.yr0_prev is not None:
      self.measured -= (yr0 - self.yr0_prev) - sw0  # the road part of the change of Y_R(0): the car moving right lowers Y_R(0)
    self.yr0_prev = yr0
    self.measured_lp += (self.measured - self.measured_lp) * dt / (dt + OWN_DRIFT_TAU)
    m = self.measured - self.measured_lp
    self.y_own = float(np.clip(self.y_own_raw, min(m, 0.0) - OWN_MEASURED_MARGIN, max(m, 0.0) + OWN_MEASURED_MARGIN))
    return self.y_own

  def _restart_own_move(self):
    self.c_d = self.psi = self.y = self.y_lp = self.y_own = self.y_own_raw = 0.0
    self.measured = self.measured_lp = 0.0

  def update(self, plan_x: np.ndarray, plan_y: np.ndarray, centre: np.ndarray, v: float, look: float, model_curvature: float,
             lane_curvature: float, c: float, lat_action_t: float, dt: float, yr0: float = 0.0, sw0: float = 0.0,
             lat_active: bool = True, hand_over_level: float = SWERVE_YIELD[0]) -> float:
    xs = np.linspace(DETECT_WINDOW[0], DETECT_WINDOW[1], 5) * look / 1.5
    raw = float(np.mean(np.interp(xs, plan_x, plan_y) - np.interp(xs, X_IDXS, centre)))
    if lat_active and not self.lat_active_prev:  # re-engagement: the estimate and usual start again (fix 1, F1)
      self._restart_own_move()
      self.usual = None
    self.lat_active_prev = lat_active
    if lat_active:
      k_own = (1.0 - OWN_PULLBACK) * self.own_move(c, v, look, lat_action_t, yr0, sw0, dt)
    else:  # not engaged: the car does not follow c; the estimate is frozen, usual follows the offset (no swerve, no latch)
      self.yr0_prev = yr0
      k_own = (1.0 - OWN_PULLBACK) * self.y_own
      self.usual, self.going_around = None, False
    self.offset = raw - k_own
    if self.usual is None:
      self.usual = self.offset
    allow = 0.25 * abs(model_curvature) * look ** 2 / 2
    self.departure = float(self.offset - self.usual)
    self.swerve = float(abs(self.departure) - allow)
    self.away = float(self.swerve - abs(-float(centre[0]) - k_own - self.usual))
    inside_curve = abs(lane_curvature) * look ** 2 / 2 > 0.1 and self.departure * lane_curvature > 0
    self.since_turning = 0.0 if allow * 4 > 0.5 else self.since_turning + dt
    if inside_curve:
      self.going_around = False
    elif self.away > hand_over_level and self.since_turning > 2.0:
      self.going_around = True
    elif self.swerve < hand_over_level / 2:
      self.going_around = False
    tau = USUAL_TAU_AROUND if self.going_around else USUAL_TAU
    self.usual += (self.offset - self.usual) * dt / (dt + tau)
    return self.swerve


# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class TriggerReport:
  """One yield trigger's view of the current frame (B6, C8).  Every trigger supplies its own obstacle side: the endpoint gap from its
  departure, the reference instance from its own offset - usual, and (rev 6, B6a) the radar clearance check always the right."""
  name: str
  no_growth: bool  # the trigger asks for the no-growth rule and the cap logic this frame
  active: bool  # the trigger's yield is active (its own latch)
  q: float  # in the units of the B6 cap ramp: >= 0.1 no growth, 0.15 .. 0.2 early cap ramp, >= 0.2 full cap
  side: int = 0  # SIDE_RIGHT (+1, obstacle on the right), SIDE_LEFT (-1), 0 = not known this frame


class YieldAggregator:
  """Combines the yield triggers into one no-growth phase and the capped sides (review B1, N10).
  - The phase runs while any trigger asks for no growth; it ends (and everything below resets) when none does.
  - Each trigger latches its own side at the first frame of the phase in which it asks for no growth and knows its side; the latch holds
    until the phase ends.  The phase's sides are the union of the latched sides and are not removed before the phase ends.
  - While a trigger asks for no growth and has not latched a side yet, BOTH sides are capped.
  - Two triggers that latched different sides cap both directions (no correction toward either side; as B6a item 4 states for a
    clearance yield together with a left yield).
  - The cap quantity q of a side is the largest q of the triggers that currently ask for no growth with that side (or with no side yet);
    a latched side whose triggers no longer ask keeps q = 0, i.e. no growth only (its cap memory, which can only fall, still holds)."""
  def __init__(self):
    self.reset()

  def reset(self):
    self.phase = False
    self.latched: dict[str, int] = {}
    self.sides: set[int] = set()

  def update(self, reports: list[TriggerReport]) -> tuple[bool, bool, dict[int, float]]:
    """Returns (no_growth, yield_active, caps); caps maps each capped side to its q."""
    asking = [r for r in reports if r.no_growth]
    if not asking:
      self.reset()
      return False, False, {}
    self.phase = True
    for r in asking:
      if r.name not in self.latched and r.side in BOTH_SIDES:
        self.latched[r.name] = r.side
        self.sides.add(r.side)
    caps = dict.fromkeys(self.sides, 0.0)
    for r in asking:
      side = self.latched.get(r.name)
      for s in ((side,) if side is not None else BOTH_SIDES):
        caps[s] = max(caps.get(s, 0.0), float(r.q))
    return True, any(r.active for r in reports), caps


def log_side(caps: dict[int, float]) -> int:
  """Capped sides as one log value: 0 none, +1 right, -1 left, LOG_SIDE_BOTH both."""
  if len(caps) == 2:
    return LOG_SIDE_BOTH
  return next(iter(caps), 0)


class CentreLimitSource:
  """Which form the left limit T_C' uses (B3, rev 6.3; review S4).  Two references: their midpoint (the unclipped width); one reference:
  that reference minus / plus upstream's filtered half width.  The two-reference form is entered when the weaker side's quality has been
  above 0.5 for longer than 0.5 s and left when it has been below 0.4 for longer than 0.5 s; between the one-reference forms the side
  changes only when the other side's quality is higher by more than 0.1 (implementation choice; the design does not say).  Quality
  flicker around a threshold therefore cannot switch the form from frame to frame."""
  BOTH, RIGHT, LEFT = 0, 1, 2

  def __init__(self):
    self.src: int | None = None
    self.t = 0.0  # how long the switching condition has held, from its first frame
    self.pending = False

  def _single(self, q_r: float, q_l: float) -> int:
    if self.src == self.RIGHT:
      return self.LEFT if q_l > q_r + CENTRE_SIDE_SWITCH else self.RIGHT
    if self.src == self.LEFT:
      return self.RIGHT if q_r > q_l + CENTRE_SIDE_SWITCH else self.LEFT
    return self.RIGHT if q_r >= q_l else self.LEFT

  def update(self, q_r: float, q_l: float, dt: float = DT_MDL) -> int:
    weak = min(q_r, q_l)
    if self.src is None:
      self.src = self.BOTH if weak > CENTRE_BOTH_ON else self._single(q_r, q_l)
      return self.src
    cond = weak < CENTRE_BOTH_OFF if self.src == self.BOTH else weak > CENTRE_BOTH_ON
    self.t = (self.t + dt if self.pending else 0.0) if cond else 0.0
    self.pending = cond
    if cond and self.t > CENTRE_DWELL + 1e-9:  # held for longer than 0.5 s (a quality 0.5 +- 0.2 at 1 Hz is above 0.5 for exactly 0.5 s)
      self.src = self._single(q_r, q_l) if self.src == self.BOTH else self.BOTH
      self.t, self.pending = 0.0, False
    elif self.src != self.BOTH:
      self.src = self._single(q_r, q_l)
    return self.src


def finite_model_inputs(mo: dict, *scalars: float, right_line: bool = True) -> bool:
  """The model outputs this frame's instances read, and the given scalars, are finite (review S3).  Always: what the reference instance
  (upstream's Blendful) reads, the near lane lines with their stds and probabilities and the plan's x and y, and the plan speed of the gain F.
  With the right-line instance running also all four lane lines, their probabilities, the plan's yaw rate and the road edges when present.
  So Regular without the right-line instance reacts only to values that today's add-on or the plan-shift delivery reads."""
  plan = mo['plan'][0]
  arrays = [mo['lane_lines'][0, 1:3, :, 0], mo['lane_lines_stds'][0, 1:3, :, 0], mo['lane_lines_prob'][0, 3:6:2], plan[:, :2],
            plan[:, Plan.VELOCITY.start]]
  if right_line:
    arrays += [mo['lane_lines'][0, :, :, 0], mo['lane_lines_stds'][0, :, :, 0], mo['lane_lines_prob'][0], plan[0, Plan.ORIENTATION_RATE.start + 2]]
    if 'road_edges' in mo and 'road_edges_stds' in mo:
      arrays += [mo['road_edges'][0, :, :, 0], mo['road_edges_stds'][0, :, :, 0]]
  return bool(np.isfinite(np.concatenate([np.ravel(a) for a in arrays] + [np.asarray(scalars, dtype=float)])).all())


# ---------------------------------------------------------------------------------------------------------------------------------
# Junction policy (B7, owner 20:55 and Q10): the ONLY place that decides what a junction episode does to the correction.
@dataclass
class PolicyWeights:
  w_rl: float = 0.0  # right-line part
  w_up: float = 0.0  # upstream part (reference instance)

  def total(self) -> float:
    return self.w_rl + self.w_up


def junction_policy(episode: bool, a: float, right_line_mode: bool = True) -> PolicyWeights:
  """Per-frame split of the correction: k0 = w_rl k0_rl + w_up k0_up.  Outside an episode the right-line authority a blends with regular
  upstream.  Inside an episode, in mode Right line only (Q10: Regular unchanged), both fade out through the final limiter and the model
  steers alone: no Regular, no hold."""
  if episode and right_line_mode:
    return PolicyWeights()
  return PolicyWeights(a, 1.0 - a)


# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class RightInputs:
  """Per frame inputs of RightLineBlendful besides the model output."""
  gap_low: float = 0.5
  gap_high: float = 1.0
  c_set: float = 0.0  # CameraOffset setting = the device's mounting offset
  c_applied: float = 0.0  # the offset actually applied to the model frame
  left_blinker: bool = False
  right_blinker: bool = False
  frame_dt: float = DT_MDL  # true interval between model frames (timestampEof), s
  ref_lane_width: float = LANE_WIDTH_DEFAULT  # the reference instance's filtered lane width (left limit with one reference)
  # C2 (push 3): the reference (Regular) instance's 0.5 s filtered line probabilities (left, right), which a mode switch does not reset;
  # None (direct callers, tests) = this instance's own filtered probabilities
  ref_line_probs: tuple[float, float] | None = None
  c_delivered: float = 0.0  # last frame's delivered correction c, 1/m (rev 7.1: the detector's own-move estimate)
  lat_action_t: float = 0.275  # actuator delay, s (rev 7.1: the detector's own-move estimate)
  lat_active: bool = True  # carControl.latActive: the car follows the correction (fix 1: the own-move estimate is frozen while False)
  driver_torque: float = 0.0  # B3c: carState.steeringTorque, raw (> 0 = the driver steers left)
  radar: RadarFrame | None = None  # the newest radarTracks message (B6a); None = no radar data: f_radar = 0, Right line = Regular
  # KeepRightMarkedRoadsOff: Keep Right off on marked roads (RoadGate).  modeld passes the param (default on); direct callers (unit tests
  # of the other parts, replays) get off, so their frames are the car before the gate, bit for bit
  road_gate: bool = False
  map_marked: bool = False  # map hint for RoadGate: mapd's speed limit >= GATE_MAP_SPEED or a mapped motorway exit ahead
  gate_factor: float = 1.0  # RoadGate's factor g of this frame, set by BlendfulCorrection (direct callers: 1 = no gate)
  # KeepRightDriverLine (setting, default on; task 2026-12-23-04): follow the driver's line.  Off = nothing adopted, an adopted line
  # returns as at a blinker
  driver_line: bool = True


@dataclass
class RightResult:
  k0: float = 0.0  # profile amplitude before the yield cap and the final limiter
  fading: bool = False
  yield_active: bool = False
  no_growth: bool = False  # a trigger asks for no growth (endpoint gap q >= 0.1, or any yield active): the cap logic of BlendfulCorrection acts
  caps: dict = field(default_factory=dict)  # capped side (SIDE_RIGHT / SIDE_LEFT) -> its cap quantity q (YieldAggregator)
  yield_q: float = 0.0  # largest q of the capped sides (log)
  yield_side: int = 0  # log_side(caps): 0 none, +1 right, -1 left, 2 both
  episode: bool = False
  own_yield: bool = False  # the obstacle detector's hand-over latch holds this frame (owner 13 Nov 09:27; rev 8: at the upper level)
  log: dict = field(default_factory=dict)


class RightLineBlendful:
  def __init__(self, strength_rising: bool | None = None, rotation_scale: str | None = None):
    self.strength_rising = RISING_STRENGTH if strength_rising is None else strength_rising
    self.rotation_scale = FILTER_ROTATION_SCALE if rotation_scale is None else rotation_scale
    assert self.rotation_scale in ROTATION_SCALES, self.rotation_scale
    self.filters = [InputFilter() for _ in range(4)]  # left line, left edge, right line, right edge
    self.reset()

  def reset(self):
    self.authority = Authority(STRENGTH_TAU_UP, STRENGTH_TAU_DOWN)  # rev 9b: rises with STRENGTH_TAU_UP (1 s), fades as today (1 s)
    # Keep Right lane limit step 5: the weighted line strength per side (left, right), 0 at a (re)start
    self.strengths = [WeightedStrength(), WeightedStrength()]
    self.a_now = 0.0  # rev 9b: the strength a of the last frame
    # rev 8 review B1: the detector factor's own 1 s low-pass (same filter as the strength), starting at 1 (no scale-down)
    self.det_gain = Authority()
    self.det_gain.a = 1.0
    self.episodes = JunctionEpisodes()
    self.road = RoadClass()
    self.bend_active = Timed(off_time=1.0)
    self.blink_on = Timed(off_time=1.0, on_time=0.3)
    self.f_blink = 1.0
    self.f_up = SmoothFactor()  # C2: Regular's share in Right line
    self.g_drv = SmoothFactor(tau_rise=DRIVER_YIELD_TAU_RISE)  # B3c: Keep Right's share while the driver holds against it
    self.k_r_prev = 0.0  # B3c: last frame's Keep Right correction k_R (its sign: the side the driver may hold against)
    self.width_mem = WidthMemory()
    self.radar = RadarClearance()
    self.restart_lane_tracking()
    self.inactive_prev = False
    self.force_regular_prev = True
    self.mode_on = True  # the first frame after a (re)start is a re-entry of the move-speed limit

  def restart_lane_tracking(self):
    """Everything that describes the lane the car is in: the input filters, the probability filters, the lane limits, the
    ground-fixed target, the jump counters, the candidate weights, the left-limit formula, the width memory (re-measured) and the yield
    state.  Restarted on the first active frame after a lane change (review S2): the lines re-index during the change, and filters or
    references carried across it would compare the old lane with the new one (a re-indexed right line converging over about a second looks
    like a 0.37 m left swerve, a different lane width like a widening)."""
    for f in self.filters:
      f.__init__()
    self.limits = [LaneLimit(-1), LaneLimit(+1)]  # Keep Right lane limit steps 1-3 (left, right): start at the raw limits
    self.line_probs = FirstOrderFilter(np.zeros(2), 0.5, DT_MDL)
    self.edge_q = FirstOrderFilter(np.zeros(2), 0.5, DT_MDL)
    self.ground = GroundTarget()
    self.move = MoveSpeedLimit()
    self.lat_off_t = 0.0  # how long lateral control has been off (latActive false), s
    self.ref_present_prev = False
    self.car_left = False  # 'car left of the centre' with hysteresis (R4-S2)
    self.regular_right_t = 0.0  # how long Regular has been delivered while T_RL is right of the centre (C611-2)
    self.jumps = JumpDetector()
    self.centre_src = CentreLimitSource()
    self.w_prev = None
    self.width_mem.remeasure()
    self.reset_yields()

  def reset_yields(self):
    """Yield state: endpoint-gap trigger, both latches, the aggregator and the move flag (also while the instance fades, review S2)."""
    self.detector = SwerveDetector()
    self.gap_rebase = 0.0  # cumulative switch part of the right reference at L (log)
    self.yields = YieldAggregator()
    self.no_growth_prev = False

  @property
  def a(self) -> float:
    return self.a_now

  # ----------------------------------------------------------------------------------------------------------------------------
  def _correction(self, target: np.ndarray, plan_x, plan_y, v: float, strength: float):
    """Profile-basis fit (B4); the fitted amplitude D is clipped at D_MAX (C9).  Returns (D, strength k0, k0, D was clipped)."""
    la = approach_length(max(v, 1.0))
    l_c = profile_length(max(v, 1.0))
    win = (X_IDXS >= FIT_WINDOW[0] * la) & (X_IDXS <= FIT_WINDOW[1] * la)
    x = X_IDXS[win]
    err = np.clip(target[win] - np.interp(x, plan_x, plan_y), -ERROR_CLIP, ERROR_CLIP)
    d, _ = fit_amplitude(x, err, 1.0, l_c)
    clipped = abs(d) > D_MAX
    d = float(np.clip(d, -D_MAX, D_MAX))
    k = 6.0 * d / l_c ** 2
    return d, strength * k, k, clipped

  def update(self, mo: dict, v_ego: float, active: bool, model_curvature: float, k0_up: float, p: RightInputs,
             force_regular: bool = False) -> RightResult:
    """force_regular: mode Regular (hand-back window): a* = 0 and the junction policy does not act (Q10)."""
    t0 = time.perf_counter()
    dt = float(p.frame_dt) if 0.2 * DT_MDL <= p.frame_dt <= 5.0 * DT_MDL else DT_MDL
    v = max(float(v_ego), 0.0)
    fading = (not active) or v < MIN_SPEED
    if not active:  # lane change (or another desire): the width memory describes no lane until the car is in the new one (S2)
      self.width_mem.remeasure()
    elif self.inactive_prev:  # the first frame after it: restart from the new lane (S2)
      self.restart_lane_tracking()
    self.inactive_prev = not active
    look = max(v * LOOKAHEAD_TIME, MIN_LOOKAHEAD)
    iL = look  # look-ahead distance for scalar read outs
    lines = mo['lane_lines'][0, :, :, 0]
    lstds = mo['lane_lines_stds'][0, :, :, 0]
    plan = mo['plan'][0]
    plan_x, plan_y = plan[:, 0], plan[:, 1]
    yaw_rate = float(plan[0, Plan.ORIENTATION_RATE.start + 2])
    vx0 = float(plan[0, Plan.VELOCITY.start])  # the model's own speed: the x axis of the lines carries its distance scale (K1, C11)
    if not np.isfinite(vx0) or vx0 < 1.0:
      vx0 = max(v, 0.0)
    # rotation lever (B2, FILTER_ROTATION_SCALE): "model_axis" scales it by vEgo / v_x(0), "design" (default) uses x as it is
    scale = float(np.clip(v / vx0, 0.8, 1.25)) if (self.rotation_scale == "model_axis" and v >= 1.0 and vx0 >= 1.0) else 1.0
    if self.force_regular_prev and not force_regular:  # mode switched on (Regular -> Right line): a re-entry of the move-speed limit
      self.mode_on = True
    self.force_regular_prev = force_regular
    probs_raw = mo['lane_lines_prob'][0, 1::2]
    probs = self.line_probs.update(probs_raw[1:3])
    l_sf = np.interp(np.interp(0.5 * look, X_IDXS, lstds[1]), LINE_STD, [1.0, 0.0])
    r_sf = np.interp(np.interp(0.5 * look, X_IDXS, lstds[2]), LINE_STD, [1.0, 0.0])
    l_q = float(probs[0] * l_sf)
    r_q = float(probs[1] * r_sf)
    # C2 reads the lines as Regular does: the reference instance's filtered probabilities (not restarted with this instance, so a
    # Regular -> Right line switch between clear lines does not take Regular's share out while this instance's filter starts from 0)
    c2_probs = probs if p.ref_line_probs is None else p.ref_line_probs
    c2_q = min(float(c2_probs[0] * l_sf), float(c2_probs[1] * r_sf))
    edge_ok = 'road_edges' in mo and 'road_edges_stds' in mo
    if edge_ok:
      edges = mo['road_edges'][0, :, :, 0]
      estds = mo['road_edges_stds'][0, :, :, 0]
      eq_raw = np.array([np.interp(np.interp(0.5 * look, X_IDXS, estds[i]), (0.3, 1.0), (0.8, 0.0)) for i in range(2)])
    else:
      edges = np.stack([np.full(NX, -1e3), np.full(NX, 1e3)])  # absent: far outside whatever the road does
      eq_raw = np.zeros(2)
    e_q = self.edge_q.update(eq_raw)
    # --- B2: the four filters (left line, left edge, right line, right edge)
    raw = [lines[1], edges[0], lines[2], edges[1]]
    qraw = [l_q, float(e_q[0]), r_q, float(e_q[1])]
    filt, qf = [], []
    for f, y, q in zip(self.filters, raw, qraw, strict=True):
      yy, qq = f.update(y, q, vx0, yaw_rate, dt, scale)
      filt.append(yy.copy())
      qf.append(qq)
    t_filter = (time.perf_counter() - t0) * 1e3
    # --- B3, Keep Right lane limit (owner 22 Nov 2026 02:31) steps 1-4 per side: the lane limits are THE references, read by everything
    # (target, move-speed limit, centre limit, line bound, radar filters, detector, junction cues, width, plausibility)
    lim_l, lim_r = self.limits
    # "confidence after filtering" (owner): the candidates' confidences through their 0.5 s filters (line: probability filter x std ramp,
    # edge: std ramp filter), qraw; not the InputFilter's q, which stays 0 until a raw confidence above 0.5 has initialised the filter
    # (a line held at 0.3 would never count) and is the position filter's own gate
    y_l, _ = lim_l.update(filt[0], qraw[0], filt[1], edge_ok, vx0, yaw_rate, dt, scale, self.filters[0].step, self.filters[1].step, qraw[1])
    y_r, switch_part = lim_r.update(filt[2], qraw[2], filt[3], edge_ok, vx0, yaw_rate, dt, scale, self.filters[2].step, self.filters[3].step,
                                    qraw[3])
    sel_r, sel_l = lim_r.sel, lim_l.sel  # 1 where the line is the raw limit
    q_R = unified_confidence(float(np.interp(iL, X_IDXS, filt[2])), qraw[2], float(np.interp(iL, X_IDXS, filt[3])) - EDGE_ADJUST, qraw[3], +1,
                             lim_r.present, edge_ok)
    q_L = unified_confidence(float(np.interp(iL, X_IDXS, filt[0])), qraw[0], float(np.interp(iL, X_IDXS, filt[1])) + EDGE_ADJUST, qraw[1], -1,
                             lim_l.present, edge_ok)
    # step 5: the weighted line strength per side (right: Keep Right's strength; both: the centre limit's form)
    ws_l = self.strengths[0].update(q_L, dt)
    ws_r = self.strengths[1].update(q_R, dt)
    # --- plausibility (B3)
    bad = False
    for i_line, i_edge, side in ((2, 3, +1), (0, 1, -1)):
      if qf[i_line] > 0.5 and qf[i_edge] > 0.5:
        line_l, edge_l = float(np.interp(iL, X_IDXS, filt[i_line])), float(np.interp(iL, X_IDXS, filt[i_edge]))
        bad |= side * (line_l - edge_l) > PLAUS_TOL
    width_now = float(np.interp(iL, X_IDXS, y_r - y_l))
    both = q_R > 0.5 and q_L > 0.5
    if both and not (WIDTH_RANGE[0] <= width_now <= WIDTH_RANGE[1]):
      bad = True
    f_plaus_t = 0.0 if bad else 1.0
    # --- jumps (C6): per-input thresholds, 2-frame persistence, only on a candidate with weight >= 0.5
    w_line_r = float(np.interp(iL, X_IDXS, sel_r))  # the line's share in the right raw limit at the look-ahead (lane limit: 0 or 1)
    w_at = (w_line_r, 1.0 - w_line_r)
    inno = tuple(float(np.interp(iL, X_IDXS, self.filters[i].innovation)) for i in (2, 3))
    jump_on = self.jumps.update(inno, w_at, (qf[2] > 0.5, qf[3] > 0.5), dt)
    f_jump_t = 0.0 if jump_on else 1.0
    # rev 7.1: the candidate-change skip belonged to the removed endpoint gap
    self.w_prev = w_at
    # --- left limit T_C': the centre between the references (unclipped width with two references, upstream's filtered width with one);
    # the formula changes with confidence hysteresis (S4)
    centre_src = self.centre_src.update(ws_r, ws_l, dt)  # Keep Right lane limit: the weighted line strengths of both sides
    if centre_src == CentreLimitSource.BOTH:
      c_ctr = (y_l + y_r) / 2
    elif centre_src == CentreLimitSource.RIGHT:
      c_ctr = y_r - p.ref_lane_width / 2
    else:
      c_ctr = y_l + p.ref_lane_width / 2
    # --- B7 shape detectors and cues
    use_left = q_L > 0.5
    y_ref = y_l if use_left else np.interp(X_IDXS, plan_x, plan_y)
    _, beta, _, b = bend_score(X_IDXS, y_r, y_ref, max(v, 1.0))
    bend_on = self.bend_active.update(b > 0.5 if not self.bend_active.state else b >= 0.2)
    f_bend_t = 0.0 if bend_on else 1.0
    vv = max(v, 1.0)
    clear_r = q_R > 0.5
    w_line_l = float(np.interp(iL, X_IDXS, sel_l))
    key = ('lines' if w_at[0] >= 0.5 else 'edge', 'lines' if w_line_l >= 0.5 else 'edge')
    width_mid = float(np.interp(0.5 * look, X_IDXS, y_r - y_l))
    self.width_mem.update(width_mid, both and not bad, self.episodes.episode, key, dt)
    c1 = cue_widening_frame(X_IDXS, y_l, y_r, vv) if both else None
    c2 = self.width_mem.excess(width_mid) if both else None
    ed_g, ed_a = (0.0, 0.0)
    ed_ok = qf[3] > 0.5 and (qf[2] > 0.5 or q_L > 0.5)
    if ed_ok:
      ed_g, ed_a = cue_edge_divergence(X_IDXS, filt[2] if qf[2] > 0.5 else None, filt[3], y_l if q_L > 0.5 else None, vv)
    gore_min = None
    if float(probs_raw[2]) > 0.5 and float(probs_raw[3]) > 0.5:
      gore_min = cue_gore(X_IDXS, lines[2], lines[3])
    if gore_min is None and qf[2] > 0.5 and qf[3] > 0.5:
      gore_min = cue_gore(X_IDXS, lines[2], edges[1])
    kink = cue_kink(X_IDXS, filt[2], y_ref, vv) if clear_r else 0.0
    cue_flags = (c1 is not None and c1 > CUE_WIDEN_FRAME, c2 is not None and c2 > CUE_WIDEN_TIME,
                 ed_ok and (ed_g > CUE_EDGE_DIV or ed_a > CUE_EDGE_ANGLE),
                 (gore_min is not None and gore_min < CUE_GORE_SEP) or abs(kink) > CUE_KINK, clear_r and b >= CUE_BEND)
    cue_any = any(cue_flags)
    widening_vals = [c for c in (c1, c2, ed_g if ed_ok else None) if c is not None]
    widening = max(widening_vals) if widening_vals else None
    was_episode = self.episodes.episode
    in_episode = self.episodes.update(cue_any, widening, v, dt)
    if was_episode and not in_episode:  # the episode ended: re-measure the width (T_lim keeps its state; the move limit resets, B5)
      self.width_mem.end_of_episode()
    jn_active = in_episode and not force_regular
    # --- blinker fade (left blinker hands back to upstream; B9)
    lb = self.blink_on.update(p.left_blinker)
    self.f_blink = max(0.0, self.f_blink - dt) if lb else min(1.0, self.f_blink + dt)
    # --- road class (log / reports only; resets no estimator)
    road = self.road.update(v, q_L, q_R, width_now, dt)
    # --- step 2 / 3: references -> raw target -> ground-fixed rate limit (B1, B5, B8)
    g = gap_for_speed(v, p.gap_low, p.gap_high)
    win_ref = (X_IDXS >= 0.5 * look) & (X_IDXS <= 1.5 * look)
    k_ref = 2.0 * float(np.polyfit(X_IDXS[win_ref], y_r[win_ref], 2)[0])
    off_track = L_D ** 2 * max(k_ref, 0.0) / 2
    dc = p.c_set - p.c_applied
    t_r_line = y_r - W_R - g - off_track - dc
    t_raw = np.maximum(t_r_line, c_ctr)
    t_lim = self.ground.update(t_raw, vx0, yaw_rate, dt, scale, reseed_x=RESEED_LOOKAHEADS * look)
    lag_L = float(np.interp(iL, X_IDXS, self.ground.lag))
    # --- radar right-side clearance check (B6a): reads the radar, the references and the centre limit, never the plan.  Rev 8: the line
    # filters read the right reference when it is usable (items 1a / 3), the object bound is floored at the lowest centre limit in the fit
    # window (item 1b: there the bound then acts exactly as before, max(T_obj, T_C'), but its held state never sits left of the centre) and
    # rises at the move speed (items 1c / 5)
    la = approach_length(max(v, 1.0))
    win_fit = (X_IDXS >= FIT_WINDOW[0] * la) & (X_IDXS <= FIT_WINDOW[1] * la)
    rc = self.radar.update(p.radar, v, vx0, yaw_rate, g, dc, W_R, X_IDXS, c_ctr, filt[3] - EDGE_EXTRA, 1.0 - sel_r, dt, l_d=L_D,
                           rise=MOVE_SPEED, y_ref=y_r if q_R > REF_USABLE_Q else None, floor=float(np.min(c_ctr[win_fit])))
    f_radar = 1.0 if rc.healthy else 0.0
    # --- yields (B6, C7, C8): the endpoint-gap trigger on the right reference, else the left one, else the plan alone, the reference
    # instance, and the radar clearance trigger, each with its own side
    if q_R >= 0.3:
      src = 1
    elif q_L >= 0.3:
      src = 2
    else:
      src = 0
    # (the switch part of the change of Y_R is formed with the reference above)
    if src == 1:  # the endpoint gap on the right reference leaves the switch part out as well, so a line -> edge switch is no departure
      self.gap_rebase += float(np.interp(look, X_IDXS, switch_part))
    det_lower, det_upper = detector_levels(v)
    if fading:  # lane change or v < 5 m/s: the detector state and the latches would compare the old lane with the new one (S2)
      self.reset_yields()
      q_y, no_growth, yield_active, caps = 0.0, False, False, {}
      car_trig = False
    else:
      # rev 7.1: the single detector (upstream's swerve test over 1.4-1.6 s with our own estimated move subtracted) replaces the endpoint gap
      win_c = c_ctr[win_ref]
      lane_k = 2.0 * float(np.polyfit(X_IDXS[win_ref], win_c, 2)[0]) if np.all(np.isfinite(win_c)) else 0.0  # review of rev 7.1: no LinAlgError
      q_y = self.detector.update(plan_x, plan_y, c_ctr, v, look, model_curvature, lane_k, p.c_delivered, p.lat_action_t, dt,
                                 yr0=float(y_r[0]), sw0=float(switch_part[0]), lat_active=p.lat_active, hand_over_level=det_upper)
      car_trig = self.detector.going_around
      # rev 8 item 2: the detector is no yield trigger any more (no no-growth phase, no cap ramp, no side); it scales the strength target
      # (f_det below, on Keep Right's share) and its latch is the hand-over.  The radar clearance check is the only trigger of the
      # no-growth / cap rules (kept)
      q_rc = clearance_q(rc.deficit, Q_NO_GROWTH, Q_CAP_START, Q_CAP_FULL)
      no_growth, yield_active, caps = self.yields.update([
        TriggerReport('radar_clearance', bool(rc.yield_active), bool(rc.yield_active), q_rc, SIDE_RIGHT),
      ])
    yield_ended = self.no_growth_prev and not no_growth
    self.no_growth_prev = no_growth
    q_eff = max(caps.values()) if caps else 0.0
    f_yl = 0.0 if (yield_active and SIDE_RIGHT in caps) else 1.0
    f_det = detector_strength(q_y, det_lower, det_upper)  # rev 8 item 2 (1 while fading: q_y = 0)
    # --- authority (B5)
    qa_now = strength_from_confidence(q_R)  # rev 7: replaces the confidence gate's on / off curve
    f_ep = 0.0 if jn_active else 1.0
    f_event = f_bend_t * f_jump_t * f_plaus_t * self.f_blink * f_yl * f_ep * f_radar  # these factors hand back to Regular
    if p.gate_factor != 1.0:  # RoadGate (Keep Right off on marked roads): with the gate open the frame is the car as before, bit for bit
      f_event *= float(np.clip(p.gate_factor, 0.0, 1.0))
    if force_regular or fading:
      f_event = 0.0
    # rev 9b: the confidence part slow both ways; the event part falls at today's speed and rises slowly
    # Keep Right lane limit step 5: the confidence part is the right weighted line strength (it falls with 1 s itself, so an unusable
    # reference is no separate event any more); a_star (log) stays the unfiltered confidence strength x the event factors
    q_s = ws_r
    qa = strength_from_confidence(q_s)
    a_star = qa_now * f_event
    a = qa * self.authority.update(f_event, dt)
    self.a_now = a
    # rev 8 review B1 (owner 13 Nov 09:27 "hand directly to the normal path, not to blendful", 11:23 no fall-back to Regular there): the
    # detector's scale-down goes to the model's own path like the hand-over, not into a (which would hand the share to Regular's centring
    # pull): in Right line Keep Right's share a k_R is multiplied by the detector factor through its own 1 s low-pass (effective strength
    # a g_det); where Keep Right holds the car (a = 1) factor 0 = correction 0 = the hand-over level
    g_det = self.det_gain.update(f_det, dt)
    # --- step 4: limits from the current references, not rate-limited: the left limit, the object bound (B6a), the right safety bounds
    t_left = np.maximum(t_lim, c_ctr)
    t_obj = c_ctr if rc.right_blindspot else np.full(NX, rc.t_obj)  # rightBlindspot: no right-line shift
    t_objb = np.minimum(t_left, np.maximum(t_obj, c_ctr))
    rc.bound_active = bool(np.any(t_objb < t_left - 1e-9))
    t_bound_line = y_r - W_R - LINE_BOUND - off_track - dc
    w_e = float(ss((qf[3] - 0.4) / 0.2))
    t_bound_edge = filt[3] - W_R - EDGE_BOUND - off_track - dc
    t4 = self.safety_bounds(t_objb, t_bound_line, t_bound_edge, w_e)
    bound_active = bool(np.any(t4 < t_objb - 1e-9))
    # --- step 4b: final move-speed limit on the approach to the right reference (rev 6.5), the centre limit as a floor, then the bounds
    w_c = float(np.interp(abs(model_curvature) * v ** 2, [0.18, 0.53], [STRENGTH_RIGHT_ONLY, 1.0])) if self.strength_rising else STRENGTH_RIGHT_ONLY
    s_r = 1.0 - (1.0 - l_q) * (1.0 - w_c * q_s)  # the weighted line strength (rev 9b: the confidence part through its filter)
    present = qa_now > 0.0
    w_rl = a * s_r
    # fix 1 review S1: lateral control back on after more than 1 s off is a creation of the move limiter (start at the car, U = 0, as at
    # start-up), so the kept approach is not applied at once at re-engagement
    if p.lat_active:
      if self.lat_off_t > LAT_OFF_RESTART:
        self.move = MoveSpeedLimit()
      self.lat_off_t = 0.0
    else:
      self.lat_off_t += dt
    # rev 6.15: the limiter's creation (start, lane-tracking restart) and w = 0 are reset frames, each with its own log bit
    # rev 7 (one continuous controller): the only reset left is the limiter's creation (start, lane-tracking restart incl. a lane change);
    # the other bits (a = 0, junction end, yield end, reference regained, mode on, w = 0) are logged only and reset nothing
    reasons = (a <= 0.0, was_episode and not in_episode, yield_ended, present and not self.ref_present_prev, self.mode_on,
               self.move.created, w_rl <= 1e-9)
    self.ref_present_prev, self.mode_on = present, False
    t_rl = self.move.update(y_r, t4, w_rl, switch_part, vx0, dt, self.move.created, c_ctr=c_ctr)
    target = self.safety_bounds(t_rl, t_bound_line, t_bound_edge, w_e)  # T_RL <= T4 already holds the object bound and the bounds
    # --- correction (B4)
    d_rl, k0_rl, k_fit, d_clipped = self._correction(target, plan_x, plan_y, v, s_r)
    # delivered correction (rev 6.10, "Start and floor"): while T_RL lies left of the centre limit (at x = L) and no safety or object bound
    # binds, the right-line share is the larger of Regular's and the right-line correction in the rightward sense, else the right-line one
    # Deviation (round 4 open point): also while the car itself is left of the centre limit, so that the right-line share cannot drop
    # below Regular's when T_RL passes the centre ahead of a car still left of it (kappa_RL(T_C') < kappa_up where s_R < trust: a limit
    # cycle with the follow rule in the resting scene)
    # Rev 6.11 / 6.12: kappa_R = max(kappa_up, kappa_RL) while T_RL(L) is left of T_C'(L) or the car is left of T_C'(0) (+-0.02 m
    # hysteresis, R4-S2), and no bound puts the target left of the centre inside the fit window [0.5, 1.5] L_a (R4-S1); kappa_RL otherwise
    trl_minus_centre = float(np.interp(iL, X_IDXS, t_rl - c_ctr))
    car_offset = float(c_ctr[0])  # > 0: the car is left of the centre limit
    self.car_left = car_offset > -CAR_LEFT_HYST if self.car_left else car_offset > CAR_LEFT_HYST
    bound_left_in_window = bool(np.any((t4 < c_ctr - 1e-6) & win_fit))  # line / edge bound (the object bound never goes left of T_C')
    larger_of = (trl_minus_centre < -1e-6 or self.car_left) and not bound_left_in_window
    k_r = max(k0_up, k0_rl) if larger_of else k0_rl
    delivered = (DELIVER_REGULAR if k0_up > k0_rl else DELIVER_LARGER_RIGHT_LINE) if larger_of else DELIVER_RIGHT_LINE
    regular_right = delivered == DELIVER_REGULAR and trl_minus_centre > 0.0
    self.regular_right_t = self.regular_right_t + dt if regular_right else 0.0
    authority_limited = self.regular_right_t > AUTHORITY_LIMITED_TIME
    wts = junction_policy(in_episode, a, right_line_mode=not force_regular)
    # review S3 (owner 13 Nov 11:23: where Keep Right hands back, Right line behaves like Regular): the detector gain scales Keep Right's share
    # only, so Regular's share (1 - a) k_up stays Regular's (no right line, blinker, radar health, junction, clearance yield); Right line only,
    # the Regular hand-back window stays Regular's (Q10)
    # C2 (owner 18 Dec 01:35): Regular's share fades with the weaker line's confidence; the left blinker's fade brings it back with the same
    # (smoothstepped) fade, the Regular hand-back window keeps it whole; the factor passes SmoothFactor (continuous value and rate)
    f_lines = float(ss((c2_q - REGULAR_SHARE_LINES_Q[0]) / (REGULAR_SHARE_LINES_Q[1] - REGULAR_SHARE_LINES_Q[0])))
    f_up = self.f_up.update(1.0 if force_regular else 1.0 - float(ss(self.f_blink)) * (1.0 - f_lines), dt)
    # B3c (owner 18 Dec 01:35): the driver's torque against Keep Right's correction (k > 0 is right, torque > 0 is left) lets Keep Right's
    # share give way continuously, to the model's own path
    eps_k = 6.0 * DRIVER_YIELD_SIGN_SHIFT / profile_length(max(v, 1.0)) ** 2
    tq_against = max(float(p.driver_torque) * self.k_r_prev / (abs(self.k_r_prev) + eps_k), 0.0)
    u_drv = 1.0 - float(ss((tq_against - DRIVER_YIELD_TORQUE[0]) / (DRIVER_YIELD_TORQUE[1] - DRIVER_YIELD_TORQUE[0])))
    g_drv = self.g_drv.update(u_drv, dt)
    self.k_r_prev = k_r
    k0 = wts.w_rl * k_r * (1.0 if force_regular else g_det * g_drv) + wts.w_up * k0_up * f_up
    if fading:
      k0 = 0.0
    right_only = bool(q_R > 0.5 and l_q < 0.3)
    gap_now = float(np.interp(0.0, X_IDXS, y_r) - W_R)
    em = self.episodes
    cue_bits = sum(int(f) << i for i, f in enumerate(cue_flags))
    wm = self.width_mem
    mv = self.move
    log = {
      'applied': a > 0.0, 'gap': g, 'gap_now': gap_now, 'q_R': q_R, 'q_L': q_L, 'a': a, 'a_star': a_star,
      'f_bend': f_bend_t, 'f_yl': f_yl, 'f_yr': 1.0, 'f_jump': f_jump_t, 'f_plaus': f_plaus_t, 'f_blink': self.f_blink, 'f_radar': f_radar,
      'away_car': q_y, 'det_offset': self.detector.offset, 'det_usual': self.detector.usual or 0.0, 'det_own': self.detector.y_own,
      'det_away': self.detector.away, 'a_star_q': qa, 'q_strength': q_s, 's_r': s_r, 'w_c': w_c, 'right_only': right_only,
      'curve_accel': abs(model_curvature) * v ** 2, 'yield_active': yield_active or car_trig, 'bound_active': bound_active,
      'det_strength': f_det, 'det_levels': (det_lower, det_upper), 'det_gain': g_det, 'f_up': f_up, 'g_drv': g_drv, 'u_drv': u_drv,
      'k_rl': k0_rl, 'weights': (wts.w_rl, wts.w_up), 'l_c': profile_length(max(v, 1.0)), 'd': d_rl, 'd_clipped': d_clipped, 'filter_ms': t_filter,
      'filtered': np.concatenate([[np.interp(xq, X_IDXS, f) for xq in (0.0, 0.5 * look, look, 1.5 * look)] for f in filt]),
      'raw': np.concatenate([[np.interp(xq, X_IDXS, r_) for xq in (0.0, 0.5 * look, look, 1.5 * look)] for r_ in raw]),
      'filter_offset': np.array([float(np.interp(iL, X_IDXS, f - r_)) for f, r_ in zip(filt, raw, strict=True)]),
      'confidence': np.array(qf), 'state': np.array([int(f.coast) | (int(f.reinit) << 1) for f in self.filters]),
      # Keep Right lane limit: a candidate counts (1) or not (0): a line when present, an edge when the model gives road edges; the weight is
      # its share in the raw limit at the look-ahead
      'cand_conf': np.array([float(lim_l.present), float(edge_ok), float(lim_r.present), float(edge_ok)]),
      'cand_weight': np.array([w_line_l, 1.0 - w_line_l, w_at[0], w_at[1]]),
      'reference': np.array([np.interp(iL, X_IDXS, y_l), np.interp(iL, X_IDXS, y_r)]), 'target': target,
      # A8 (a): the target the delivered correction steers to: where Regular's correction is delivered (larger-of, target left of the
      # centre) the car is steered toward the centre, never toward a right-line target left of it
      'drawn_target': np.maximum(target, c_ctr) if delivered == DELIVER_REGULAR else target,
      'line_hold': w_at[0], 'blend_reference': float(np.interp(iL, X_IDXS, lim_r.raw)),
      'q_unified': np.array([q_L, q_R]), 'q_candidates': np.array(qraw), 'q_strength_lr': np.array([ws_l, ws_r]),
      'limit_raw_l': float(np.interp(iL, X_IDXS, lim_l.raw)),
      'episode': in_episode, 'episode_ended': em.ended, 'episode_dist': em.dist if in_episode else 0.0, 'model_alone_time': em.model_alone_time,
      'cues': cue_bits, 'cue_values': np.array([c1 if c1 is not None else 0.0, c2 if c2 is not None else 0.0, ed_g if ed_ok else 0.0, ed_a if ed_ok else 0.0,
                                                 gore_min if gore_min is not None else 0.0, kink, b]),
      'widening': widening if widening is not None else 0.0,
      'width_mem': wm.w if wm.armed else 0.0, 'width_age': wm.age, 'width_state': int(wm.armed) | (int(wm.stale) << 1) | (int(not wm.armed) << 2),
      'road_class': road, 'frame_dt': dt, 'plan_speed': vx0, 'target_lag': lag_L,
      'yield_side': log_side(caps), 'yield_source': src, 'centre_source': centre_src,
      't_raw': t_raw, 't_lim': t_lim, 't4': t4, 'y_edge_r': filt[3], 'c_ctr': c_ctr, 'y_r': y_r, 'y_l': y_l, 'beta': beta,
      'jump_inno': np.array(inno),
      'approach': float(np.interp(iL, X_IDXS, mv.a_lim)), 'gap_reset': float(np.interp(iL, X_IDXS, mv.g0)),
      'authority_limited': authority_limited,
      'car_left': self.car_left, 'bound_left_in_window': bound_left_in_window,
      'delivered': delivered, 'trl_minus_centre': trl_minus_centre,
      'move_reset': sum(int(r_) << i for i, r_ in enumerate(reasons)), 'switch_part': float(np.interp(iL, X_IDXS, switch_part)),
      'move_limiting': mv.limiting, 'centre_cap': float(np.interp(iL, X_IDXS, mv.centre_cap)), 'rotation_scale': ROTATION_SCALES.index(self.rotation_scale), 'radar': rc,
    }
    return RightResult(k0=float(k0), fading=fading, yield_active=yield_active or car_trig, no_growth=no_growth, caps=caps,
                       yield_q=float(q_eff), own_yield=bool(car_trig),
                       yield_side=log_side(caps), episode=in_episode, log=log)

  @staticmethod
  def safety_bounds(t: np.ndarray, t_bound_line: np.ndarray, t_bound_edge: np.ndarray, w_e: float) -> np.ndarray:
    """The right safety bounds (B8): the line bound (0.2 m), then the edge bound (0.3 m) by the edge's clarity; they override the left limit."""
    tb = np.minimum(t, t_bound_line)
    return tb - w_e * np.maximum(0.0, tb - t_bound_edge)



def driver_line_rate(v: float) -> float:
  """r(v) = R tanh(K v / R), m/s: K v (distance-based) at low speed, at most R; one smooth curve over the whole speed range."""
  return DRIVER_LINE_RATE_MAX * float(np.tanh(DRIVER_LINE_RATE_K * max(v, 0.0) / DRIVER_LINE_RATE_MAX))


def _driver_line_fit_gain_continuous() -> float:
  """d / delta of Keep Right's profile fit (B4: D s(x / L_c) fitted over FIT_WINDOW of L_a) for a constant shift delta of the target, in
  the fit's continuous limit: the sums over the model points become integrals with the points' density (X_IDXS ~ i^2, so dx ~ x^(1/2) di,
  density ~ x^(-1/2)).  With u = x / L_c and L_c = LC_FACTOR L_a the window is u in [FIT_WINDOW / LC_FACTOR] at every speed, so the gain
  is one number (1.5157): G = int s u^-1/2 du / int s^2 u^-1/2 du, s = 3u^2 - 2u^3, in closed form.
  Task -0431- (twin / speed-curve audit 23 Dec 2026): the discrete fit over the hard window took model points in or out one by one, so its
  gain saw-toothed 1.37 .. 1.71 (steps up to 0.29) at about 15 speeds between 18 and 73 km/h; this constant is the curve that saw-tooth
  scatters around (its mean 1.521 over 18-130 km/h), C-infinity in speed (owner 22 Dec 19:02: speed-dependent values are one C2 curve)."""
  def f(u: float, n: float) -> float:  # int u^n du
    return u ** (n + 1.0) / (n + 1.0)
  a, b = FIT_WINDOW[0] / LC_FACTOR, FIT_WINDOW[1] / LC_FACTOR
  num = 3.0 * (f(b, 1.5) - f(a, 1.5)) - 2.0 * (f(b, 2.5) - f(a, 2.5))
  den = 9.0 * (f(b, 3.5) - f(a, 3.5)) - 12.0 * (f(b, 4.5) - f(a, 4.5)) + 4.0 * (f(b, 5.5) - f(a, 5.5))
  return num / den


DRIVER_LINE_FIT_GAIN = _driver_line_fit_gain_continuous()


def driver_line_fit_gain(v: float) -> float:
  """d / delta of Keep Right's profile fit for a constant shift delta of the target: the correction this adds equals shifting Keep Right's
  target by delta (the fit is linear), in the fit's continuous limit, which is the same at every speed (see above; v kept for the callers)."""
  return DRIVER_LINE_FIT_GAIN


class DriverLine:
  """The driver's line (DRIVER_LINE block above).  delta: the lateral shift (m, > 0 right) of the line every correction steers to."""
  def __init__(self):
    self.reset()

  def reset(self):
    self.delta = 0.0
    self.rate = 0.0  # second stage = delta's rate, m/s
    self.s1 = 0.0  # first stage of the rate
    self.tq = 0.0  # filtered torque, raw (> 0 left)
    self.tq_seeded = False
    self.onset = 0.0  # m held above DRIVER_LINE_ENGAGE in the direction self.side
    self.side = 0  # +1 the driver holds to the right, -1 to the left, 0 none
    self.engage = 0.0
    self.quiet = DRIVER_LINE_HOLD  # m since the last adoption (starts 'held out': nothing to keep)
    self.lines_gone = 0.0  # m driven with either ego lane line missing (<= 0.5)
    self.w = 0.0  # last adoption weight (log)
    self.room = 1.0  # last room factor (log)

  @staticmethod
  def bounds(mo: dict) -> tuple[float | None, float | None]:
    """Room of the car centre (m) to the left / right bound at x = 0: line - W_R - LINE_BOUND where the line is present (> 0.5), else the
    clear edge - W_R - EDGE_BOUND, else None (no bound known: no adoption toward that side)."""
    lines = mo['lane_lines'][0, :, 0, 0]
    probs = mo['lane_lines_prob'][0, 1::2]
    room = [None, None]
    for i, (line_i, sgn) in enumerate(((1, -1.0), (2, 1.0))):
      if float(probs[line_i]) > 0.5 and np.isfinite(lines[line_i]):
        room[i] = sgn * float(lines[line_i]) - W_R - LINE_BOUND
      elif 'road_edges' in mo and 'road_edges_stds' in mo:
        e, s = float(mo['road_edges'][0, i, 0, 0]), float(mo['road_edges_stds'][0, i, 0, 0])
        if np.isfinite(e) and np.isfinite(s) and s < 0.5:
          room[i] = sgn * e - W_R - EDGE_BOUND
    return room[0], room[1]

  def update(self, mo: dict, v_ego: float, driver_torque: float, dt: float, run: bool, event: bool) -> float:
    """One model frame.  run False (lane change, lateral control off, below MIN_SPEED, mode Off): reset (the delivered correction releases
    through the final limiter).  event: blinker, junction / roundabout episode or line jump (return at the event rate).  Returns delta."""
    if not run:
      self.reset()
      return 0.0
    v = max(float(v_ego), 0.0)
    tq = float(driver_torque) if np.isfinite(driver_torque) else 0.0
    if not self.tq_seeded:
      self.tq, self.tq_seeded = tq, True
    else:
      self.tq += (tq - self.tq) * dt / (dt + DRIVER_LINE_TORQUE_TAU)
    side = -1 if self.tq > 0.0 else 1  # torque > 0 = left = toward y < 0
    ds = v * dt
    # engagement: held above DRIVER_LINE_ENGAGE in one direction over a distance
    if abs(self.tq) >= DRIVER_LINE_OVERRIDE[1]:  # a full override is a manoeuvre: its torque never counts toward a line choice
      self.onset, self.engage = 0.0, 0.0
    elif abs(self.tq) > DRIVER_LINE_ENGAGE:
      if side != self.side:
        self.side, self.onset, self.engage = side, 0.0, 0.0
      self.onset += ds
      (a0, b0), (a1, b1) = DRIVER_LINE_ONSET
      s0, s1 = a0 + b0 * v, a1 + b1 * v
      self.engage = max(self.engage, float(ss((self.onset - s0) / (s1 - s0))))
    else:
      self.onset = 0.0
      self.engage = max(self.engage - ds / DRIVER_LINE_DECAY, 0.0)
      if side != self.side and abs(self.tq) > DRIVER_LINE_TORQUE[0]:  # he pushes the other way: a new line choice needs its own onset
        self.engage = 0.0
    # a line choice lives in a marked lane: without both ego lines (junction, roundabout, unmarked road, lines ending) nothing is adopted
    # and an adopted line returns at the event rate, in both modes (review M1)
    # counted over a distance (review S5): one frame of a worn or interrupted line does not drop an adopted line
    probs = mo['lane_lines_prob'][0, 1::2]
    if float(probs[1]) > 0.5 and float(probs[2]) > 0.5:
      self.lines_gone = 0.0
    else:
      self.lines_gone += ds
    if self.lines_gone > DRIVER_LINE_LINES_GONE:
      event = True
    a = abs(self.tq)
    w_tq = float(ss((a - DRIVER_LINE_TORQUE[0]) / (DRIVER_LINE_TORQUE[1] - DRIVER_LINE_TORQUE[0])))
    w_tq *= 1.0 - float(ss((a - DRIVER_LINE_OVERRIDE[0]) / (DRIVER_LINE_OVERRIDE[1] - DRIVER_LINE_OVERRIDE[0])))
    w = self.engage * w_tq if (side == self.side and not event) else 0.0  # no adoption at a blinker / junction / line jump
    room_l, room_r = self.bounds(mo)
    r = driver_line_rate(v)
    room_side = room_r if side > 0 else room_l
    room = 0.0 if room_side is None else float(ss(room_side / DRIVER_LINE_ROOM))
    room *= float(ss((DRIVER_LINE_MAX - side * self.delta) / DRIVER_LINE_ROOM))
    # second bound, on the line itself: with both bounds known, a car on the lane centre shifted by delta keeps the same room (the car
    # leads the line in his direction while he pushes, so the first bound normally acts first; this one holds if it does not)
    if room_l is not None and room_r is not None:
      cap = (room_l + room_r) / 2  # room of a car on the centre between the two bounds
      room *= float(ss((cap - side * self.delta) / DRIVER_LINE_ROOM))
    target = side * r * w * room
    self.w, self.room = w, room
    # the hold distance restarts while he adopts or still holds toward the adopted side (above DRIVER_LINE_TORQUE[0]); it runs once he
    # has let go there (or pushes back), so a return he resists stops at once
    holding = self.delta != 0.0 and side * self.delta > 0.0 and abs(self.tq) > DRIVER_LINE_TORQUE[0]
    if w > DRIVER_LINE_ACTIVE_W or holding:
      self.quiet = 0.0
    else:
      self.quiet += ds
    if event:
      self.quiet = max(self.quiet, DRIVER_LINE_HOLD)
    if self.delta != 0.0:
      sd = 1.0 if self.delta > 0.0 else -1.0
      if self.quiet >= DRIVER_LINE_HOLD:  # return to the normal line, landing softly
        back = (DRIVER_LINE_EVENT_RATE if event else DRIVER_LINE_BACK) * r
        target -= sd * min(back, abs(self.delta) * v / DRIVER_LINE_LAND)
      room_d = room_r if sd > 0 else room_l  # the car beyond the bound on delta's side: take delta back
      if room_d is not None and room_d < 0.0:
        target -= sd * min(r * float(ss(-room_d / DRIVER_LINE_ROOM)), abs(self.delta) * v / DRIVER_LINE_LAND)
    self.s1 += (target - self.s1) * dt / (dt + DRIVER_LINE_STAGE_TAU)
    self.rate += (self.s1 - self.rate) * dt / (dt + DRIVER_LINE_STAGE_TAU)
    self.delta = float(np.clip(self.delta + self.rate * dt, -DRIVER_LINE_MAX, DRIVER_LINE_MAX))
    return self.delta


# ---------------------------------------------------------------------------------------------------------------------------------
class BlendfulCorrection:
  """Selector, reference instance, the yield cap and the final limiter: turns the per-frame model output into the profile amplitude k0 of
  the plan shift.  mode MODE_OFF (idle) is today's car: the caller does not use this class then."""
  def __init__(self, reference: Blendful | None = None, right: RightLineBlendful | None = None):
    self.reference = reference if reference is not None else Blendful()
    self.right = right if right is not None else RightLineBlendful()
    self.mode = MODE_OFF
    self.c = 0.0  # delivered instantaneous correction after the limiter (1/m); always finite (S3)
    self.c_rate = 0.0  # its rate over the last frame, 1/(m s) (FINAL_SHAPE)
    self.k0 = 0.0
    self.gain = 1.0  # F of the last frame with a finite plan speed
    self.v_limit = 1.0  # the last finite speed, for the limiter on a frame without one (S3)
    self.k_up = 0.0
    self.result = RightResult()
    self.cap_mem: dict[int, float] = {}  # per capped side: the toward-obstacle correction at its no-growth point; lives with the phase (C8)
    self.cap_active = False
    self.release_window = False
    self.hand_over = False  # owner 13 Nov 09:27: the whole correction is handed to the model's path (log)
    self.hand_over_c = 0.0  # delivered correction c (1/m) at the latch of the last hand-over (log)
    self.hand_over_time = 0.0  # s from the latch of the last hand-over until c reached 0 (log)
    self.hand_over_counting = False  # the last hand-over's c has not reached 0 yet
    self.right_idle = True
    self.invalid = False  # this frame's inputs or computed correction were non-finite: released toward 0, instances reset (S3)
    self.update_ms = 0.0  # time of the whole last update (S5); fill_log consumes it
    self.driver = DriverLine()  # the driver's line (DRIVER_LINE): one offset, added once to the final correction target
    self.k_drv = 0.0  # its share of the last frame's target k0 (log / tests)
    self.gate = RoadGate()  # Keep Right off on marked roads: here, so the instance's resets (mode switch, lane change) keep the road's state

  @property
  def releasing(self) -> bool:
    return self.c != 0.0

  def _limit(self, target: float, v: float, release: float, shaped: bool = False) -> float:
    """The final limiter: the correction moves at most BUILD / v^2 away from 0 and release / v^2 toward 0 per second.  shaped (FINAL_SHAPE,
    only while the right-line instance runs and no yield or hand-over holds): the same limits as an S-shaped transition.  Otherwise the
    limiter as before, with the rate it delivered kept for the next shaped frame (no rate step at the change)."""
    vv = max(v, 1.0)
    k = self.c
    if FINAL_SHAPE and shaped:
      j_build, j_rel = BUILD / vv ** 2, release / vv ** 2  # 1/(m s)
      r_up = j_rel if k < 0.0 else j_build
      r_dn = j_rel if k > 0.0 else j_build
      e = float(target) - k
      r = shaped_rate(self.c_rate, e, r_up, r_dn, max(r_up, r_dn) / SHAPE_SNAP_TIME, DT_MDL)
      k_new = k + r * DT_MDL
      if abs(float(target) - k_new) < SHAPE_DONE and abs(r) * DT_MDL < SHAPE_DONE:
        k_new, r = float(target), 0.0
      self.c_rate = r
      return float(k_new)
    build = BUILD / vv ** 2 * DT_MDL
    rel = release / vv ** 2 * DT_MDL
    k_new = float(np.clip(target, max(k - rel, -build) if k > 0 else k - build, min(k + rel, build) if k < 0 else k + build))
    self.c_rate = (k_new - k) / DT_MDL
    return k_new

  def update(self, mo: dict, v_ego: float, active: bool, model_curvature: float, lat_action_t: float, mode: int,
             p: RightInputs | None = None) -> float:
    """Returns k0.  mode MODE_OFF only releases a remaining correction (2.0 m/s^3) and then resets the instances.  The whole update is
    timed (S5)."""
    t0 = time.perf_counter()
    k0 = self._update(mo, v_ego, active, model_curvature, lat_action_t, mode, p or RightInputs())
    self.update_ms = (time.perf_counter() - t0) * 1e3
    return k0

  def _release_invalid(self, v: float) -> float:
    """S3: a non-finite input or result.  Both instances are reset (the reference instance is today's upstream Blendful, which a
    non-finite lane line would also leave non-finite), the cap memory is dropped, and the delivered correction is released toward 0
    through the limiter (2.0 m/s^3).  Nothing non-finite is kept, so the next finite frame (and Off) start clean."""
    self.invalid = True
    self.reference.__init__()
    self.right.reset()
    self.right_idle = True
    self.result = RightResult(fading=True)
    self.cap_mem = {}
    self.cap_active = self.release_window = self.hand_over = self.hand_over_counting = False
    self.k_up = 0.0
    self.driver.reset()
    self.k_drv = 0.0
    self.c = self._limit(0.0, v, RELEASE)
    self.k0 = self.c / self.gain
    return self.k0

  def _update_gate(self, mo: dict, v_ego: float, p: RightInputs) -> None:
    """RoadGate (Keep Right off on marked roads): evidence from this frame's lane geometry, distance from vEgo and the frame interval;
    sets p.gate_factor.  A frame without usable lines holds (evidence 0.5); standing still moves nothing."""
    dt = float(p.frame_dt) if 0.2 * DT_MDL <= p.frame_dt <= 5.0 * DT_MDL else DT_MDL
    ds = max(float(v_ego), 0.0) * dt if np.isfinite(v_ego) else 0.0
    e = 0.5
    try:
      lines = mo['lane_lines'][0, :, :, 0]
      probs = mo['lane_lines_prob'][0, 1::2]
      edges = mo['road_edges'][0, :, :, 0] if 'road_edges' in mo else None
      e = gate_evidence(lines, probs, edges)
    except (KeyError, IndexError, ValueError):
      pass
    if not np.isfinite(e):
      e = 0.5
    p.gate_factor = self.gate.update(e, bool(p.map_marked), ds, enabled=bool(p.road_gate))

  def _gain(self, mo: dict, lat_action_t: float, valid: bool) -> bool:
    """F per frame with the plan's own v_x (C11), kept from the last frame where it is finite; returns whether this frame's F is."""
    gain = instant_gain(self.v_limit, lat_action_t, mo['plan'][0][:, Plan.VELOCITY.start]) if valid else float('nan')
    if np.isfinite(gain) and abs(gain) > 1e-9:
      self.gain = gain
      return True
    return False

  def _update(self, mo: dict, v_ego: float, active: bool, model_curvature: float, lat_action_t: float, mode: int, p: RightInputs) -> float:
    self.invalid = False
    if not np.isfinite(self.c) or not np.isfinite(self.c_rate):
      self.c, self.c_rate = 0.0, 0.0
    if np.isfinite(v_ego):
      self.v_limit = max(float(v_ego), 1.0)
    v_lim = self.v_limit
    self._update_gate(mo, v_ego, p)
    if mode == MODE_OFF:
      self._gain(mo, lat_action_t, finite_model_inputs(mo, lat_action_t, right_line=False))
      f = self.gain
      self.reference.update(mo, v_ego, active, model_curvature, enabled=False)
      self.cap_active = self.release_window = self.hand_over = self.hand_over_counting = False
      self.cap_mem = {}
      self.driver.reset()
      self.k_drv = 0.0
      c = self._limit(0.0, v_lim, RELEASE)
      self.c, self.k0, self.k_up = c, c / f, 0.0
      self.result = RightResult()
      if self.c == 0.0:
        self.right.reset()
        self.right_idle = True
      self.mode = mode
      return self.k0
    if self.mode == MODE_OFF:
      self.right.reset()
    if mode == MODE_REGULAR and self.mode == MODE_RIGHT:
      self.right.episodes.reset()
    from_regular = self.mode == MODE_REGULAR
    self.mode = mode
    # the right-line instance runs in Right line, and in Regular while its share a is still handed back or its yield phase still runs, so
    # the yield cap acts in the hand-back window for as long as the yield lasts (B2); rev 8: also while its hand-over holds (before rev 8
    # the detector's no-growth phase, which lasted at least as long as the latch, kept it running)
    # C2 (push 3, review_finish M1): also until C2's factor has glided back to Regular's whole share, so a Right line -> Regular switch
    # with a weak line and a = 0 does not step Regular's share back to 1 in one frame
    right_runs = mode == MODE_RIGHT or (mode == MODE_REGULAR and (self.right.a > 0.0 or self.right.yields.phase or self.hand_over or
                                                                 self.right.f_up.x < 1.0 - C2_BACK_DONE))
    if right_runs:
      valid = finite_model_inputs(mo, v_ego, model_curvature, lat_action_t, p.gap_low, p.gap_high, p.c_set, p.c_applied, p.frame_dt)
    else:
      valid = finite_model_inputs(mo, v_ego, model_curvature, lat_action_t, right_line=False)
    valid = self._gain(mo, lat_action_t, valid)
    f = self.gain
    if not valid:
      return self._release_invalid(v_lim)
    self.k_up = self.reference.update(mo, v_ego, active, model_curvature, enabled=True)
    k0_up = self.k_up / f
    p.ref_lane_width = float(self.reference.lane_width.x)
    p.ref_line_probs = (float(self.reference.line_probs.x[0]), float(self.reference.line_probs.x[1]))
    p.c_delivered, p.lat_action_t = self.c, float(lat_action_t)
    res = RightResult()
    if right_runs:
      if self.right_idle:  # the instance was not running (Regular with a = 0): its filters are stale
        self.right.reset()
        if from_regular:  # C2 (push 3): Regular's share was whole in Regular; it glides from there to the lines' value, no step
          self.right.f_up.seed(1.0)
      self.right_idle = False
      res = self.right.update(mo, v_ego, active, model_curvature, k0_up, p, force_regular=(mode == MODE_REGULAR))
      k0_target = res.k0
    else:
      self.right_idle = True
      k0_target = k0_up
      res.fading = (not active) or v_ego < MIN_SPEED
    if not (np.isfinite(k0_target) and np.isfinite(self.k_up)):
      return self._release_invalid(v_lim)
    self.result = res
    self.k_drv = 0.0
    if DRIVER_LINE:  # the driver's line: one offset for every share (Keep Right, Regular, the model's path), before the cap and the limiter
      dt_d = float(p.frame_dt) if 0.2 * DT_MDL <= p.frame_dt <= 5.0 * DT_MDL else DT_MDL
      # events: blinker, junction episode, line jump, and a safety yield (radar clearance no-growth, swerve hand-over: review S1), so the
      # adopted line is forgotten, not re-applied when the yield ends
      event = bool(p.left_blinker or p.right_blinker or res.episode or res.no_growth or res.own_yield or
                   (right_runs and res.log.get('f_jump', 1.0) == 0.0))
      # setting KeepRightDriverLine off (task 2026-12-23-04): no adoption, an adopted line returns as at a blinker (event rate, its two
      # stages: no step in the correction or its rate, review R1 S2); within DRIVER_LINE_OFF_DONE of 0 the class is reset (a step below
      # 1e-6 1/m).  From the start of a drive it stays exactly 0: the car before push 18, bit for bit
      off = not p.driver_line
      delta = self.driver.update(mo, v_lim, p.driver_torque, dt_d, run=bool(p.lat_active) and not res.fading, event=event or off)
      if off and delta != 0.0 and abs(delta) < DRIVER_LINE_OFF_DONE and abs(self.driver.rate) < DRIVER_LINE_OFF_DONE:
        self.driver.reset()
        delta = 0.0
      if delta != 0.0:
        self.k_drv = 6.0 * driver_line_fit_gain(v_lim) * delta / profile_length(v_lim) ** 2
        k0_target = k0_target + self.k_drv
    c_target = f * k0_target
    release = FADING_RELEASE if res.fading else RELEASE
    self.cap_active = False
    self.release_window = False
    if right_runs and res.no_growth:
      for s in BOTH_SIDES:  # B6 cap per capped side; a side that is not capped (any more) drops its memory
        if s not in res.caps:
          self.cap_mem.pop(s, None)
          continue
        q = res.caps[s]
        toward, prev = s * c_target, max(s * self.c, 0.0)
        self.cap_mem[s] = min(self.cap_mem.get(s, prev), prev)  # set at the no-growth point, non-increasing: no latched remainder comes back
        capped = False
        if toward > prev:  # no growth toward the obstacle from q = 0.1 m
          toward, capped = prev, True
        x_cap = self.cap_mem[s] * float(np.clip((Q_CAP_FULL - q) / (Q_CAP_FULL - Q_CAP_START), 0.0, 1.0))
        if toward > x_cap:
          toward, capped = x_cap, True
        if q >= Q_CAP_FULL and s * self.c > x_cap + 1e-12:
          release, self.release_window = SWERVE_RELEASE, True
        if capped:
          c_target = s * toward
          self.cap_active = True
    else:
      self.cap_mem = {}
    latched = bool(right_runs and res.own_yield) and not self.hand_over
    self.hand_over = bool(right_runs and res.own_yield)
    if latched:
      self.hand_over_c, self.hand_over_time, self.hand_over_counting = self.c, 0.0, self.c != 0.0
    if self.hand_over:
      # owner 13 Nov 09:27 ("I thought hand directly to the normal path, not to blendful... otherwise it needs yo get detected twice..."):
      # from the latch of Keep Right's own swerve trigger until that yield ends, the target of the WHOLE correction (Keep Right's extra and
      # Regular's part, both directions) is 0 through the one final limiter: the car follows the model's own path, as upstream Blendful does
      # in its own yield, without waiting for upstream's detector or the radar (review of rev 6.15, B6 text)
      c_target = 0.0
      self.cap_active = True
    # FINAL_SHAPE: shaped while the right-line instance runs, outside the radar clearance yield's no-growth phase and the hand-over
    c_new = self._limit(c_target, v_lim, release, shaped=right_runs and not (res.no_growth or self.hand_over))
    self.c = c_new if np.isfinite(c_new) else 0.0
    if not np.isfinite(c_new):
      self.c_rate = 0.0
    if self.hand_over_counting:  # from the latch until c has reached 0 or the hand-over ended, whichever is first (then kept)
      self.hand_over_time += float(p.frame_dt) if 0.2 * DT_MDL <= p.frame_dt <= 5.0 * DT_MDL else DT_MDL  # the instance's clamped dt
      self.hand_over_counting = self.hand_over and self.c != 0.0
    self.k0 = self.c / f
    return self.k0

  def take_update_ms(self) -> float:
    """The last update's time (ms), once: 0 on frames where the class did not run (S5)."""
    ms, self.update_ms = self.update_ms, 0.0
    return ms


def mode_from_params(blendful_on: bool, kind: int) -> int:
  """Blendful (BOOL, upstream's key) and BlendfulMode (INT, 0 Regular / 1 Right line) -> MODE_*. Other toggles (second UI, sunnylink) only
  set Blendful, so they restore the last selected kind; an old backup without BlendfulMode reads the default 1 = Right line
  (since 22 Nov 2026; 0 = Regular before)."""
  if not blendful_on:
    return MODE_OFF
  return MODE_RIGHT if int(kind) == 1 else MODE_REGULAR


def selection_to_params(index: int) -> tuple[bool, int | None]:
  """Settings selector index (0 Off, 1 Regular, 2 Right line) -> (Blendful, BlendfulMode or None = keep the stored kind)."""
  return (index != 0), (None if index == 0 else index - 1)


def apply_correction(mo: dict, k0: float, v_ego: float) -> dict:
  """Copy of the model output with the plan shifted by the profile of amplitude k0 (before planplus; x and velocities untouched)."""
  out = dict(mo)
  out['plan'] = shift_plan(mo['plan'][0], k0, max(v_ego, 1.0))[None]
  return out


def fill_log(builder, ctl: BlendfulCorrection, mode: int, v_ego: float) -> None:
  """The A8 fields of the blendfulInster message (rev 7.1: their own message, published next to modelDataV2SP; DESIGN D logging)."""
  builder.blendfulMode = int(mode)
  builder.blendfulGainF = float(ctl.gain)
  builder.blendfulKappaUp = float(ctl.k_up)
  builder.blendfulKappa0 = float(ctl.k0)
  builder.blendfulCapActive = bool(ctl.cap_active)
  builder.blendfulUpdateTime = float(ctl.take_update_ms())  # the whole update of this frame, ms; 0 when the class did not run (S5)
  builder.blendfulNonFinite = bool(ctl.invalid)
  builder.blendfulHandOver = bool(ctl.hand_over)
  builder.blendfulHandOverCorrection = float(ctl.hand_over_c)
  builder.blendfulHandOverTime = float(ctl.hand_over_time)
  gt = ctl.gate  # Keep Right off on marked roads (RoadGate); every mode, so the road's state is visible before Right line acts
  builder.blendfulRoadGate = float(gt.g)
  builder.blendfulRoadGateState = int(gt.state)
  builder.blendfulRoadGateEvidence = float(gt.z)
  builder.blendfulRoadGateFrame = float(gt.e)
  builder.blendfulRoadGateMap = bool(gt.map)
  lg = ctl.result.log
  if mode == MODE_OFF or not lg:
    return
  builder.blendfulRightApplied = bool(lg['applied'])
  for name, key in (('RightGap', 'gap'), ('RightGapNow', 'gap_now'), ('RightQuality', 'q_R'), ('LeftRefQuality', 'q_L'), ('Authority', 'a'),
                    ('AuthorityTarget', 'a_star'), ('FadeBend', 'f_bend'), ('FadeYieldLeft', 'f_yl'),
                    ('FadeYieldRight', 'f_yr'), ('FadeJump', 'f_jump'), ('FadePlausibility', 'f_plaus'), ('FadeBlinker', 'f_blink'),
                    ('AwayCar', 'away_car'), ('Strength', 's_r'), ('StrengthWeight', 'w_c'),
                    ('CurveAccel', 'curve_accel'), ('KappaRL', 'k_rl'), ('ProfileLength', 'l_c'), ('ProfileShift', 'd'),
                    ('FilterTime', 'filter_ms'), ('JunctionEpisodeDistance', 'episode_dist'), ('JunctionWidening', 'widening'),
                    ('WidthMemory', 'width_mem'), ('WidthMemoryAge', 'width_age'), ('ModelAloneTime', 'model_alone_time'),
                    ('FrameDt', 'frame_dt'), ('PlanSpeed', 'plan_speed'), ('TargetLag', 'target_lag')):
    setattr(builder, 'blendful' + name, float(lg.get(key, 0.0)))
  builder.blendfulCapMemory = float(max(ctl.cap_mem.values(), default=0.0))
  builder.blendfulRightOnly = bool(lg['right_only'])
  builder.blendfulYieldActive = bool(lg['yield_active'])
  builder.blendfulBoundActive = bool(lg['bound_active'])
  builder.blendfulYieldMoving = False  # unused since fix 1 (the endpoint gap's move flag is gone); kept for logs of 1783b86c7 / 5c06f5c6d
  builder.blendfulJunctionEpisode = bool(lg['episode'])
  builder.blendfulDClipped = bool(lg['d_clipped'])
  builder.blendfulJunctionCues = int(lg['cues'])
  builder.blendfulJunctionEnded = int(lg['episode_ended'])
  builder.blendfulWidthMemoryState = int(lg['width_state'])
  builder.blendfulRoadClass = int(lg['road_class'])
  builder.blendfulYieldSide = int(lg['yield_side'])
  builder.blendfulYieldSource = int(lg['yield_source'])
  builder.blendfulCentreSource = int(lg['centre_source'])
  # rev 6.5 final move-speed limit (B5 step 4b)
  builder.blendfulApproach = float(lg['approach'])
  builder.blendfulGapReset = float(lg['gap_reset'])
  builder.blendfulStrengthFromConfidence = float(lg['a_star_q'])
  builder.blendfulDetectorOffset = float(lg['det_offset'])
  builder.blendfulDetectorUsual = float(lg['det_usual'])
  builder.blendfulDetectorOwnMove = float(lg['det_own'])
  builder.blendfulDetectorAway = float(lg['det_away'])
  builder.blendfulDetectorStrength = float(lg['det_strength'])
  builder.blendfulDetectorGain = float(lg['det_gain'])
  builder.blendfulRightLineHold = float(lg['line_hold'])  # Keep Right lane limit: the right line's share in the raw limit at the look-ahead
  builder.blendfulRegularShare = float(lg['f_up'])  # C2: factor on Regular's share in Right line
  builder.blendfulDriverYield = float(lg['g_drv'])  # B3c: factor on Keep Right's share from the driver's torque against it
  builder.blendfulStartCentreCap = float(lg['centre_cap'])  # A8: outward switch part not rebased (the target would sit left of the centre; at L)
  builder.blendfulAuthorityLimited = bool(lg['authority_limited'])
  builder.blendfulDeliveredSource = int(lg['delivered'])
  builder.blendfulTargetMinusCentre = float(lg['trl_minus_centre'])
  builder.blendfulMoveLimiting = bool(lg['move_limiting'])
  builder.blendfulMoveReset = int(lg['move_reset'])
  builder.blendfulSwitchPart = float(lg['switch_part'])
  builder.blendfulRotationScale = int(lg['rotation_scale'])
  # radar right-side clearance check (B6a item 8)
  rc = lg['radar']
  builder.blendfulRadarHealthy = bool(rc.healthy)
  builder.blendfulRadarObjects = int(min(rc.objects, 255))
  builder.blendfulRadarMemory = int(min(rc.memory, 255))
  builder.blendfulRadarMoving = int(min(rc.moving, 255))
  builder.blendfulRadarPopups = int(min(rc.popups, 255))
  builder.blendfulRadarNearest = [float(x) for x in rc.nearest]
  builder.blendfulRadarBoundObjects = int(min(rc.bound_objects, 255))
  builder.blendfulRadarTowardObjects = int(min(rc.toward, 255))
  builder.blendfulRadarClearanceObjects = int(min(rc.clearance_objects, 255))
  builder.blendfulRadarLeadObjects = int(min(rc.lead_objects, 255))
  builder.blendfulRadarNearestTowardSpeed = float(rc.nearest_toward)
  builder.blendfulObjectBound = float(rc.t_obj)
  builder.blendfulObjectBoundHold = float(rc.hold)
  builder.blendfulObjectBoundActive = bool(rc.bound_active)
  builder.blendfulClearanceDeficit = float(rc.deficit)
  builder.blendfulClearanceYield = bool(rc.yield_active)
  builder.blendfulClearanceMargin = float(rc.margin)
  builder.blendfulRightBlindspot = bool(rc.right_blindspot)
  builder.blendfulJunctionCueValues = [float(x) for x in lg['cue_values']]
  builder.blendfulInputFiltered = [float(x) for x in lg['filtered']]
  builder.blendfulInputRaw = [float(x) for x in lg['raw']]
  builder.blendfulFilterOffset = [float(x) for x in lg['filter_offset']]
  builder.blendfulInputConfidence = [float(x) for x in lg['confidence']]
  builder.blendfulInputState = [int(x) for x in lg['state']]
  builder.blendfulCandidateConfidence = [float(x) for x in lg['cand_conf']]
  builder.blendfulCandidateWeight = [float(x) for x in lg['cand_weight']]
  builder.blendfulReference = [float(x) for x in lg['reference']]
  if mode == MODE_RIGHT:
    builder.blendfulTarget = [float(x) for x in lg['target']]
    # A8 (a): what the cyan line shows; the driver line moves the line steered to, so the drawn line moves with it (interface = behaviour)
    d_drv = float(ctl.driver.delta)
    builder.blendfulDrawnTarget = [float(x) + d_drv if d_drv != 0.0 else float(x) for x in lg['drawn_target']]
