"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.cereal import log

import numpy as np

from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL




class AutoLaneChangeMode:
  OFF = -1
  NUDGE = 0  # default
  NUDGELESS = 1
  HALF_SECOND = 2
  ONE_SECOND = 3
  TWO_SECONDS = 4
  THREE_SECONDS = 5


AUTO_LANE_CHANGE_TIMER = {
  AutoLaneChangeMode.OFF: 0.0,            # Off
  AutoLaneChangeMode.NUDGE: 0.0,          # Nudge
  AutoLaneChangeMode.NUDGELESS: 0.05,     # Nudgeless
  AutoLaneChangeMode.HALF_SECOND: 0.5,    # 0.5-second delay
  AutoLaneChangeMode.ONE_SECOND: 1.0,     # 1-second delay
  AutoLaneChangeMode.TWO_SECONDS: 2.0,    # 2-second delay
  AutoLaneChangeMode.THREE_SECONDS: 3.0,  # 3-second delay
}

ONE_SECOND_DELAY = -1
EDGE_DELAY = -2
# Road-edge block (Inster, option A of results/2026-12-17_lateral_a_exit_lane_change): while the block is set, upstream holds the wait
# timer at the set time + EDGE_DELAY (nudgeless: EDGE_DELAY), i.e. the change may start 2 s after the block clears whatever the set
# time. Option A holds it at no less than EDGE_RESTART instead, so after the clear the wait is the set time, never more than upstream's
# 2 s: 0.5 s mode 0.5 s, 1 s mode 1 s, 2 s and 3 s modes 2 s (as upstream), nudgeless 0.05 s.
EDGE_RESTART = 0.0
# Option Av: option A only at speed. At and below EDGE_RESTART_BP[0] the wait after the clear is upstream's (2 s), at and above
# EDGE_RESTART_BP[1] it is option A's (the set time, at most 2 s), linear in between. 80 km/h is the Swiss limit outside towns, so
# country-road junctions driven at up to 80 km/h keep upstream's wait; it does not tell a motorway from a faster country road
# (e.g. 100 km/h in Austria).
EDGE_RESTART_BP = (80. * CV.KPH_TO_MS, 100. * CV.KPH_TO_MS)
# Av plus (owner 18 Dec 2026 00:09, results/2026-12-18_exit_lane_change_av_plus): from EDGE_RESTART_BP[1] the wait after the clear
# also depends on how long the blinker has been on when the block clears (counted from the blinker onset = the start of this
# pre-lane-change phase, restarting with each blinker): held up to EDGE_HELD_BP[0] -> option A's wait (the set time, at most
# upstream's), held EDGE_HELD_BP[1] or longer -> EDGE_HELD_WAIT (never more than option A's), linear in between. The speed blend of
# Av stays on top (upstream's 2 s up to 80 km/h). Without a block nothing changes: the set wait from the blinker.
EDGE_HELD_BP = (1.0, 1.5)  # s of blinker
EDGE_HELD_WAIT = 0.1       # s after the clear

# Blind-spot hold (owner, 21 Nov 2026): a side's blind spot counts as occupied while its lamp (carState.left/rightBlindspot)
# is on and until BSM_HOLD_TIME after the lamp last went off, counting time before the blinker too. Counted in model frames
# (DT_MDL): free from the (BSM_HOLD_FRAMES + 1)-th frame after the last frame with the lamp on, i.e. at least BSM_HOLD_TIME
# after the lamp went off. A dropped model frame makes the hold longer in time, never shorter.
BSM_HOLD_TIME = 1.0  # s
BSM_HOLD_FRAMES = round(BSM_HOLD_TIME / DT_MDL)


class BlindspotHold:
  def __init__(self):
    # model frames since the lamp was last on; BSM_HOLD_FRAMES + 1 = clear (also at start: no lamp seen yet)
    self.left_frames_clear = BSM_HOLD_FRAMES + 1
    self.right_frames_clear = BSM_HOLD_FRAMES + 1

  def update(self, left_blindspot: bool, right_blindspot: bool) -> None:
    """Call once per model frame, in every lane-change state, with the latest carState lamps."""
    self.left_frames_clear = 0 if left_blindspot else min(self.left_frames_clear + 1, BSM_HOLD_FRAMES + 1)
    self.right_frames_clear = 0 if right_blindspot else min(self.right_frames_clear + 1, BSM_HOLD_FRAMES + 1)

  @property
  def left(self) -> bool:
    """Left blind spot occupied: lamp on now or within BSM_HOLD_TIME."""
    return self.left_frames_clear <= BSM_HOLD_FRAMES

  @property
  def right(self) -> bool:
    """Right blind spot occupied: lamp on now or within BSM_HOLD_TIME."""
    return self.right_frames_clear <= BSM_HOLD_FRAMES

  def held(self, direction) -> bool:
    if direction == log.LaneChangeDirection.left:
      return self.left
    if direction == log.LaneChangeDirection.right:
      return self.right
    return False


class AutoLaneChangeController:
  def __init__(self, desire_helper):
    self.DH = desire_helper
    self.params = Params()

    self.lane_change_wait_timer = 0.0
    self.wait_timer_free = 0.0     # the wait timer without the road-edge cap of the current block (Av plus)
    self.blinker_held_time = 0.0   # s since the blinker onset (this pre-lane-change phase; Av plus)
    self.v_ego = 0.0  # set by DesireHelper every frame (m/s)
    self.param_read_counter = 0
    self.lane_change_delay = 0.0

    self.lane_change_set_timer = self.params.get("AutoLaneChangeTimer", return_default=True)
    self.lane_change_bsm_delay = False

    self.prev_brake_pressed = False
    self.auto_lane_change_allowed = False
    self.prev_lane_change = False
    self.lane_change_blocked = False
    self.blindspot_hold = BlindspotHold()

    self.read_params()

  def reset(self) -> None:
    # Auto reset if parent state indicates we should
    if self.DH.lane_change_state == log.LaneChangeState.off and \
       self.DH.lane_change_direction == log.LaneChangeDirection.none:
      self.lane_change_wait_timer = 0.0
      self.wait_timer_free = 0.0
      self.blinker_held_time = 0.0
      self.prev_brake_pressed = False
      self.prev_lane_change = False

  def read_params(self) -> None:
    self.lane_change_bsm_delay = self.params.get_bool("AutoLaneChangeBsmDelay")
    self.lane_change_set_timer = self.params.get("AutoLaneChangeTimer", return_default=True)

  def update_params(self) -> None:
    if self.param_read_counter % 50 == 0:
      self.read_params()
    self.param_read_counter += 1

  def update_lane_change_timers(self, blindspot_detected: bool, edge_detected: bool) -> None:
    self.lane_change_delay = AUTO_LANE_CHANGE_TIMER.get(self.lane_change_set_timer,
                                                        AUTO_LANE_CHANGE_TIMER[AutoLaneChangeMode.NUDGE])

    self.lane_change_wait_timer += DT_MDL
    self.wait_timer_free += DT_MDL
    self.blinker_held_time += DT_MDL

    if self.lane_change_bsm_delay and blindspot_detected and self.lane_change_delay > 0:
      if self.lane_change_delay == AUTO_LANE_CHANGE_TIMER[AutoLaneChangeMode.NUDGELESS]:
        self.lane_change_wait_timer = ONE_SECOND_DELAY
      else:
        self.lane_change_wait_timer = self.lane_change_delay + ONE_SECOND_DELAY
      self.wait_timer_free = self.lane_change_wait_timer

    if edge_detected and self.lane_change_delay > 0:
      # Capped from the timer as it would run without this block (wait_timer_free), not from last frame's capped value: the cap
      # may rise faster than real time (blinker-held blend, falling speed), and the wait after the clear must be the one set at
      # the clear. For a constant cap this gives exactly upstream's min(timer, cap) every frame.
      self.lane_change_wait_timer = min(self.wait_timer_free, self.edge_hold())
    else:
      self.wait_timer_free = self.lane_change_wait_timer

  def edge_upstream_hold(self) -> float:
    """upstream's timer value while the road-edge block is set (2 s wait after the clear)"""
    if self.lane_change_delay == AUTO_LANE_CHANGE_TIMER[AutoLaneChangeMode.NUDGELESS]:
      return EDGE_DELAY
    return self.lane_change_delay + EDGE_DELAY

  def edge_hold(self) -> float:
    """timer value while the road-edge block is set; the wait after the clear is lane_change_delay minus it.
    Option Av: upstream's wait up to EDGE_RESTART_BP[0], the fast wait from EDGE_RESTART_BP[1], linear in between.
    Fast wait (Av plus): option A's (the set time, never longer than upstream's) with the blinker on up to EDGE_HELD_BP[0],
    EDGE_HELD_WAIT (never longer than option A's) from EDGE_HELD_BP[1], linear in between."""
    upstream = self.edge_upstream_hold()
    hold_a = max(upstream, EDGE_RESTART)
    hold_fast = float(np.interp(self.blinker_held_time, EDGE_HELD_BP, (hold_a, max(hold_a, self.lane_change_delay - EDGE_HELD_WAIT))))
    return float(np.interp(self.v_ego, EDGE_RESTART_BP, (upstream, hold_fast)))

  def update_allowed(self) -> bool:
    # Auto lane change allowed if:
    # 1. A valid delay is set (non-zero)
    # 2. Brake wasn't previously pressed
    # 3. We've waited long enough

    if self.lane_change_set_timer in (AutoLaneChangeMode.OFF, AutoLaneChangeMode.NUDGE):
      return False

    if self.prev_brake_pressed:
      return False

    if self.prev_lane_change:
      return False

    return bool(self.lane_change_wait_timer > self.lane_change_delay)

  def update_lane_change(self, blindspot_detected: bool, edge_detected: bool, brake_pressed: bool,
                         torque_applied: bool = False, blindspot_held: bool = False) -> None:
    """blindspot_detected: the signalled side's lamp in this frame; blindspot_held: that side's BlindspotHold
    (lamp on or within BSM_HOLD_TIME after it went off)."""
    if brake_pressed and not self.prev_brake_pressed:
      self.prev_brake_pressed = brake_pressed

    # The wait timers ("Delay with Blind Spot") keep reading the lamp itself, not the hold: the hold only blocks the start
    # and never moves a timer, so it cannot make a timed wait shorter than it is without it.
    self.update_lane_change_timers(blindspot_detected, edge_detected)

    self.auto_lane_change_allowed = self.update_allowed()

    # BSM (lamp or hold) always blocks, nudge included. Edge blocks auto mode but nudge can override.
    if blindspot_detected or blindspot_held:
      self.lane_change_blocked = True
    elif edge_detected:
      self.lane_change_blocked = not torque_applied
    else:
      self.lane_change_blocked = False

  def update_state(self):
    if self.DH.lane_change_state == log.LaneChangeState.laneChangeStarting:
      self.prev_lane_change = True

    self.reset()
