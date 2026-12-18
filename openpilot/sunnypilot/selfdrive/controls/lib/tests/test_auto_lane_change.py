"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LaneChangeState, LaneChangeDirection
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeController, AutoLaneChangeMode, \
  AUTO_LANE_CHANGE_TIMER, ONE_SECOND_DELAY, EDGE_DELAY, EDGE_RESTART_BP
from openpilot.common.test import OpenpilotTestCase

V_MOTORWAY = 110. / 3.6

AUTO_LANE_CHANGE_TIMER_COMBOS = [
  (AutoLaneChangeMode.NUDGELESS, AUTO_LANE_CHANGE_TIMER[AutoLaneChangeMode.NUDGELESS]),
  (AutoLaneChangeMode.HALF_SECOND, AUTO_LANE_CHANGE_TIMER[AutoLaneChangeMode.HALF_SECOND]),
  (AutoLaneChangeMode.ONE_SECOND, AUTO_LANE_CHANGE_TIMER[AutoLaneChangeMode.ONE_SECOND]),
  (AutoLaneChangeMode.TWO_SECONDS, AUTO_LANE_CHANGE_TIMER[AutoLaneChangeMode.TWO_SECONDS]),
  (AutoLaneChangeMode.THREE_SECONDS, AUTO_LANE_CHANGE_TIMER[AutoLaneChangeMode.THREE_SECONDS])
]


class TestAutoLaneChangeController(OpenpilotTestCase):
  def setup_method(self):
    self.DH = DesireHelper()
    self.alc = AutoLaneChangeController(self.DH)

  def _reset_states(self):
    self.alc.lane_change_bsm_delay = False
    self.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    self.alc.v_ego = V_MOTORWAY  # Inster option Av: the edge tests run at motorway speed unless they set another
    self.lane_change_wait_timer = 0.0
    self.prev_brake_pressed = False
    self.prev_lane_change = False

  def test_reset(self):
    """Test that reset correctly sets timers back to default."""
    # Set some non-default values
    self.alc.lane_change_wait_timer = 2.0
    self.alc.prev_brake_pressed = True

    # Set the DesireHelper to trigger a reset
    self.DH.lane_change_state = LaneChangeState.off
    self.DH.lane_change_direction = LaneChangeDirection.none

    # Call reset
    self.alc.reset()

    # Check values were reset
    assert self.alc.lane_change_wait_timer == 0.0
    assert not self.alc.prev_brake_pressed

  @parameterized.expand([(AutoLaneChangeMode.OFF, ), (AutoLaneChangeMode.NUDGE, )])

  def test_off_and_nudge_mode(self, timer_state):
    """Test the default OFF and NUDGE mode behavior."""
    self._reset_states()
    # Setup mode
    self.alc.lane_change_bsm_delay = False  # BSM delay off
    self.alc.lane_change_set_timer = timer_state

    # Update controller
    num_updates = int(5.0 / DT_MDL)
    for _ in range(num_updates):  # Run for 5 seconds
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # Mode should not allow lane change immediately
    assert not self.alc.auto_lane_change_allowed

  def test_nudgeless_mode(self):
    """Test the NUDGELESS mode behavior."""
    self._reset_states()
    # Setup NUDGELESS mode
    self.alc.lane_change_bsm_delay = False  # BSM delay off
    self.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGELESS

    # Update controller once to read params
    self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # Update multiple times to exceed the timer threshold
    for _ in range(1):  # Should exceed 0.1s with multiple DT_MDL updates
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # Now lane change should be allowed
    assert self.alc.lane_change_wait_timer > self.alc.lane_change_delay
    assert self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_timers(self, timer_state, timer_delay):
    self._reset_states()
    self.alc.lane_change_bsm_delay = False  # BSM delay off
    self.alc.lane_change_set_timer = timer_state

    # Update controller once
    self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # The timer should still be below the threshold after one update
    assert not self.alc.auto_lane_change_allowed

    # Update enough times to exceed the threshold (seconds / DT_MDL)
    num_updates = int(timer_delay / DT_MDL) + 1  # Add one extra updates to ensure we exceed the threshold
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # Now lane change should be allowed
    assert self.alc.lane_change_wait_timer > self.alc.lane_change_delay
    assert self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_brake_pressed_disables_auto_lane_change(self, timer_state, timer_delay):
    """Test that pressing the brake disables auto lane change."""
    self._reset_states()
    # Setup auto lane change mode
    self.alc.lane_change_bsm_delay = False
    self.alc.lane_change_set_timer = timer_state
    num_updates = int(timer_delay / DT_MDL) + 1  # Add one extra updates to ensure we exceed the threshold

    # Update with brake pressed for 1 second
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=True)

    # Even though it is an auto lane change mode, lane change should be disallowed due to brake pressed prior initiating lane change
    assert not self.alc.auto_lane_change_allowed

    # Check that prev_brake_pressed is saved
    assert self.alc.prev_brake_pressed

    # Even releasing brake shouldn't allow auto lane change
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    assert not self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_blindspot_detected_with_bsm_delay(self, timer_state, timer_delay):
    """Test behavior when blindspot is detected with BSM delay enabled."""
    # Blindspot detected - should prevent auto lane change
    self._reset_states()
    self.alc.lane_change_bsm_delay = True  # BSM delay on
    self.alc.lane_change_set_timer = timer_state

    # Update with blindspot detected - this should prevent auto lane change
    self.alc.update_lane_change(blindspot_detected=True, edge_detected=False, brake_pressed=False)
    assert not self.alc.auto_lane_change_allowed

    # Keep updating with blindspot detected - should still prevent auto lane change
    num_updates = int(timer_delay / DT_MDL) + 1  # Add one extra updates to ensure we exceed the threshold
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=True, edge_detected=False, brake_pressed=False)
    assert not self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_blindspot_detected_then_undetected_with_bsm_delay(self, timer_state, timer_delay):
    """Test behavior when blindspot is detected then undetected with BSM delay enabled."""
    # Blindspot clears - should allow auto lane change after sufficient time
    self._reset_states()
    self.alc.lane_change_bsm_delay = True
    self.alc.lane_change_set_timer = timer_state

    # First update with blindspot detected to set the negative timer
    self.alc.update_lane_change(blindspot_detected=True, edge_detected=False, brake_pressed=False)
    assert not self.alc.auto_lane_change_allowed

    # Now update with blindspot cleared - should start incrementing timer from negative value
    num_updates = int((timer_delay + abs(ONE_SECOND_DELAY)) / DT_MDL) + 1
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # After sufficient updates with no blindspot, auto lane change should be allowed
    assert self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_disallow_continuous_auto_lane_change(self, timer_state, timer_delay):
    self._reset_states()
    self.alc.lane_change_bsm_delay = False  # BSM delay off
    self.alc.lane_change_set_timer = timer_state
    num_updates = int(timer_delay / DT_MDL) + 1  # Add one extra updates to ensure we exceed the threshold

    # Update enough times to exceed the threshold (seconds / DT_MDL)
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # Now lane change should be allowed
    assert self.alc.lane_change_wait_timer > self.alc.lane_change_delay
    assert self.alc.auto_lane_change_allowed

    # Simulate lane change is initiated
    self.DH.lane_change_state = LaneChangeState.laneChangeStarting
    self.alc.update_state()

    # Simulate lane change is completed, and one_blinker stays on
    self.DH.lane_change_state = LaneChangeState.preLaneChange
    self.alc.update_state()

    # Update enough times to exceed the threshold (seconds / DT_MDL)
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    assert not self.alc.auto_lane_change_allowed

  def test_auto_lane_change_mode_off_disallows_lane_change(self):
    """Test that OFF mode never allows auto lane change."""
    self._reset_states()
    self.alc.lane_change_bsm_delay = False
    self.alc.lane_change_set_timer = AutoLaneChangeMode.OFF

    # Simulate updates for a long period of time (e.g., 10 seconds)
    num_updates = int(10.0 / DT_MDL)
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # Lane change should never be allowed
    assert not self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_detected_delays_auto_lane_change(self, timer_state, timer_delay):
    """Test that road edge detection adds delay to auto lane change."""
    self._reset_states()
    self.alc.lane_change_bsm_delay = False
    self.alc.lane_change_set_timer = timer_state

    # Update with edge detected - should prevent auto lane change
    self.alc.update_lane_change(blindspot_detected=False, edge_detected=True, brake_pressed=False)
    assert not self.alc.auto_lane_change_allowed

    # Keep updating with edge detected - timer keeps resetting, should stay disallowed
    num_updates = int(timer_delay / DT_MDL) + 1
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=True, brake_pressed=False)
    assert not self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_detected_then_cleared_allows_after_delay(self, timer_state, timer_delay):
    """Test that auto lane change is allowed after edge clears plus extra delay."""
    self._reset_states()
    self.alc.lane_change_bsm_delay = False
    self.alc.lane_change_set_timer = timer_state

    # First update with edge detected to set the negative timer
    self.alc.update_lane_change(blindspot_detected=False, edge_detected=True, brake_pressed=False)
    assert not self.alc.auto_lane_change_allowed

    # Now update with edge cleared - should start incrementing timer from negative value
    num_updates = int((timer_delay + abs(EDGE_DELAY)) / DT_MDL) + 1
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    # After sufficient updates with no edge, auto lane change should be allowed
    assert self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_and_bsm_combined_uses_worst_delay(self, timer_state, timer_delay):
    """Test that when both BSM and edge are detected, the worst (longest) delay wins."""
    self._reset_states()
    self.alc.lane_change_bsm_delay = True
    self.alc.lane_change_set_timer = timer_state

    # Update with both blindspot and edge detected
    self.alc.update_lane_change(blindspot_detected=True, edge_detected=True, brake_pressed=False)
    assert not self.alc.auto_lane_change_allowed

    # Clear both - need to wait out the worst delay
    worst_delay = max(abs(ONE_SECOND_DELAY), abs(EDGE_DELAY))
    num_updates = int((timer_delay + worst_delay) / DT_MDL) + 1
    for _ in range(num_updates):
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)

    assert self.alc.auto_lane_change_allowed

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_nudge_overrides_edge_in_lane_change_blocked(self, timer_state, timer_delay):
    """Test that lane_change_blocked is False when nudge applied with edge-only."""
    self._reset_states()
    self.alc.lane_change_set_timer = timer_state

    # Edge detected, no nudge - should be blocked
    self.alc.update_lane_change(blindspot_detected=False, edge_detected=True, brake_pressed=False, torque_applied=False)
    assert self.alc.lane_change_blocked

    # Edge detected, nudge applied - should NOT be blocked
    self.alc.update_lane_change(blindspot_detected=False, edge_detected=True, brake_pressed=False, torque_applied=True)
    assert not self.alc.lane_change_blocked

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_nudge_does_not_override_bsm_in_lane_change_blocked(self, timer_state, timer_delay):
    """Test that lane_change_blocked stays True when BSM detected even with nudge."""
    self._reset_states()
    self.alc.lane_change_set_timer = timer_state

    # BSM detected with nudge - should still be blocked
    self.alc.update_lane_change(blindspot_detected=True, edge_detected=False, brake_pressed=False, torque_applied=True)
    assert self.alc.lane_change_blocked

  def _frames_to_allowed_after_edge(self, timer_state, v_ego=V_MOTORWAY):
    self._reset_states()
    self.alc.lane_change_set_timer = timer_state
    self.alc.v_ego = v_ego
    for _ in range(int(5.0 / DT_MDL)):   # a long edge block: never allowed during it
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=True, brake_pressed=False)
      assert not self.alc.auto_lane_change_allowed
    frames = 0
    while not self.alc.auto_lane_change_allowed:
      self.alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)
      frames += 1
      assert frames < 1000
    return frames

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_cleared_waits_set_time_at_most_upstream(self, timer_state, timer_delay):
    """Inster option A: after the edge block clears, the wait is the set time but never longer than upstream's 2 s
    (0.5 s mode 0.5 s, 1 s mode 1 s, 2 s / 3 s modes 2 s, nudgeless 0.05 s)."""
    frames = self._frames_to_allowed_after_edge(timer_state)
    expected_wait = min(timer_delay, abs(EDGE_DELAY)) if timer_state != AutoLaneChangeMode.NUDGELESS else timer_delay
    expected = int(round(expected_wait / DT_MDL)) + 1   # allowed on the first frame whose timer exceeds the set time
    assert abs(frames - expected) <= 1, (frames, expected)

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_wait_low_speed_as_upstream(self, timer_state, timer_delay):
    """Inster option Av: at and below EDGE_RESTART_BP[0] (80 km/h) the wait after the clear is upstream's: 2 s (nudgeless 2.05 s)."""
    frames = self._frames_to_allowed_after_edge(timer_state, EDGE_RESTART_BP[0] - 0.5)
    expected_wait = abs(EDGE_DELAY) + (timer_delay if timer_state == AutoLaneChangeMode.NUDGELESS else 0.)
    expected = int(round(expected_wait / DT_MDL)) + 1
    assert abs(frames - expected) <= 1, (frames, expected)

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_wait_mid_speed_between(self, timer_state, timer_delay):
    """Inster option Av: half way between the two speed points the wait is half way between upstream's and option A's."""
    frames = self._frames_to_allowed_after_edge(timer_state, sum(EDGE_RESTART_BP) / 2)
    up = abs(EDGE_DELAY) + (timer_delay if timer_state == AutoLaneChangeMode.NUDGELESS else 0.)
    a = min(timer_delay, abs(EDGE_DELAY)) if timer_state != AutoLaneChangeMode.NUDGELESS else timer_delay
    expected = int(round((up + a) / 2 / DT_MDL)) + 1
    assert abs(frames - expected) <= 1, (frames, expected)

  def test_desire_helper_passes_speed(self):
    """Inster option Av: DesireHelper gives the lane-change controller the car's speed every frame."""
    class CS:
      vEgo = 25.0
      leftBlinker = rightBlinker = leftBlindspot = rightBlindspot = brakePressed = steeringPressed = False
      steeringTorque = 0.0
    dh = DesireHelper()
    dh.update(CS(), True, 0.0)
    assert dh.alc.v_ego == 25.0
