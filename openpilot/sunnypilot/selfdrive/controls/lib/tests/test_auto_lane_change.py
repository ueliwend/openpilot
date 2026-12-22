"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LaneChangeState, LaneChangeDirection
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeController, AutoLaneChangeMode, \
  AUTO_LANE_CHANGE_TIMER, ONE_SECOND_DELAY, EDGE_DELAY, EDGE_RESTART_BP, EDGE_CLEAR_WAIT, smootherstep
from openpilot.cereal import messaging
from openpilot.common.test import OpenpilotTestCase
import numpy as np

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
  def test_edge_cleared_early_keeps_earliest_start(self, timer_state, timer_delay):
    """Inster (owner 22 Dec 2026 19:22): at motorway speed the change may start EDGE_CLEAR_WAIT after the block clears, whatever
    the blinker time, but never sooner than the set wait counted from the blinker (the earliest start)."""
    for held in (0.1, 0.3, 0.5, 1.0, 1.5, 2.5):
      frames = self._frames_after_clear(timer_state, V_MOTORWAY, held)
      expected_wait = max(EDGE_CLEAR_WAIT, timer_delay - held)
      expected = int(round(expected_wait / DT_MDL)) + 1   # allowed on the first frame whose timer exceeds the set time
      assert abs(frames - expected) <= 1, (held, frames, expected)
      assert (round(held / DT_MDL) + frames) * DT_MDL > timer_delay - 1e-9, (held, frames)

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_cleared_long_blinker_short_wait(self, timer_state, timer_delay):
    """Inster: after a 5 s block at motorway speed the wait after the clear is EDGE_CLEAR_WAIT = 0.05 s (owner 22 Dec 2026 19:22) in
    every timed mode: allowed on exactly the 2nd frame after the block (the first frame whose timer exceeds the set time)."""
    assert EDGE_CLEAR_WAIT == 0.05
    frames = self._frames_to_allowed_after_edge(timer_state)
    assert frames == 2, frames

  def _frames_after_clear(self, timer_state, v_ego, held_at_clear, edge_from=0.0):
    """fresh controller, blinker on (first update = first frame after the onset), edge block from edge_from s of blinker until
    held_at_clear s (last blocked frame); returns the frames from the first clear frame to the first allowed frame (1 = on it)"""
    alc = AutoLaneChangeController(self.DH)
    alc.lane_change_bsm_delay = False
    alc.lane_change_set_timer = timer_state
    alc.v_ego = v_ego
    k = 0
    while True:
      k += 1
      blocked = edge_from - 1e-9 <= k * DT_MDL <= held_at_clear + 1e-9
      alc.update_lane_change(blindspot_detected=False, edge_detected=blocked, brake_pressed=False)
      if blocked:
        assert not alc.auto_lane_change_allowed
      else:
        break
    frames = 1
    while not alc.auto_lane_change_allowed:
      alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)
      frames += 1
      assert frames < 1000
    return frames

  # rule table (owner 22 Dec 19:22), 0.5 s mode: wait after the clear (s) by blinker time at the clear and speed
  @parameterized.expand([(h, kph) for h in (0.2, 0.45, 0.9, 1.0, 1.25, 1.5, 3.0) for kph in (79., 85., 90., 95., 101.)])
  def test_wait_rule_table(self, held, kph):
    w = smootherstep((kph - 80.) / 20.)
    wait = 2.0 + (EDGE_CLEAR_WAIT - 2.0) * w                         # upstream's 2 s up to 80 km/h, C2 in speed to 0.05 s at 100
    wait = max(wait, 0.5 - held)                                     # the earliest start: the set wait from the blinker
    frames = self._frames_after_clear(AutoLaneChangeMode.HALF_SECOND, kph / 3.6, held)
    expected = int(wait / DT_MDL + 1e-6) + 1                         # first frame whose timer exceeds the set time
    assert abs(frames - expected) <= 1, (held, kph, frames, expected)
    assert (round(held / DT_MDL) + frames) * DT_MDL > 0.5

  @parameterized.expand([(kph,) for kph in (79., 90., 101.)] )
  def test_no_block_unchanged(self, kph):
    """without a block the start is the set wait from the blinker (0.5 s mode: 11th frame), at every speed"""
    for mode, delay in AUTO_LANE_CHANGE_TIMER_COMBOS[1:]:
      alc = AutoLaneChangeController(self.DH)
      alc.lane_change_bsm_delay = False
      alc.lane_change_set_timer = mode
      alc.v_ego = kph / 3.6
      k = 0
      while not alc.auto_lane_change_allowed:
        alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)
        k += 1
        assert k < 1000
      assert abs(k - (int(round(delay / DT_MDL)) + 1)) <= 1, (mode, k)

  def test_cap_faster_than_time(self):
    """2 s mode, block 3 s with the speed rising 80 -> 100 km/h over its last 0.5 s: the cap rises 3.9 s per s; the wait after the
    clear is still EDGE_CLEAR_WAIT (a timer capped from last frame's value would have lagged)"""
    alc = AutoLaneChangeController(self.DH)
    alc.lane_change_bsm_delay = False
    alc.lane_change_set_timer = AutoLaneChangeMode.TWO_SECONDS
    n = int(round(3.0 / DT_MDL))
    for k in range(n):
      alc.v_ego = float(np.interp(k, (n - 10, n - 1), (80., 100.))) / 3.6
      alc.update_lane_change(blindspot_detected=False, edge_detected=True, brake_pressed=False)
      assert not alc.auto_lane_change_allowed
    frames = 0
    while not alc.auto_lane_change_allowed:
      alc.update_lane_change(blindspot_detected=False, edge_detected=False, brake_pressed=False)
      frames += 1
      assert frames < 1000
    assert abs(frames - (int(round(EDGE_CLEAR_WAIT / DT_MDL)) + 1)) <= 1, frames

  def test_speed_blend_c2(self):
    """speed-curve rule (owner 22 Dec 19:02): the timer cap while blocked is one C2 curve in speed: flat at upstream's below
    80 km/h and at the fast value from 100 km/h, value, slope and curvature continuous at both joins, monotonic between"""
    for mode, delay in AUTO_LANE_CHANGE_TIMER_COMBOS:
      alc = AutoLaneChangeController(self.DH)
      alc.lane_change_set_timer = mode
      alc.lane_change_delay = delay

      def hold(kph, alc=alc):
        alc.v_ego = kph / 3.6
        return alc.edge_hold()
      up, fast = alc.edge_upstream_hold(), delay - EDGE_CLEAR_WAIT
      assert hold(60.) == up and hold(80.) == up and abs(hold(100.) - fast) < 1e-12 and abs(hold(130.) - fast) < 1e-12
      h = 1e-3
      for kph in (80., 100.):
        for side in (-1, 1):
          x = kph + side * 2 * h
          d1 = (hold(x + h) - hold(x - h)) / (2 * h)
          d2 = (hold(x + h) - 2 * hold(x) + hold(x - h)) / h ** 2
          assert abs(d1) < 1e-4 and abs(d2) < 0.05, (mode, kph, side, d1, d2)
      v = np.linspace(80., 100., 201)
      hv = np.array([hold(k) for k in v])
      assert np.all(np.diff(hv) >= 0)

  def test_constant_cap_as_upstream(self):
    """below 80 km/h the timer runs exactly as upstream's min(timer, cap) (bit-identical), with blind-spot delay and edge"""
    import random
    rnd = random.Random(7)
    for mode, delay in AUTO_LANE_CHANGE_TIMER_COMBOS:
      alc = AutoLaneChangeController(self.DH)
      alc.lane_change_bsm_delay = True
      alc.lane_change_set_timer = mode
      alc.v_ego = 70. / 3.6
      ref = 0.0
      for _ in range(400):
        bsm, edge = rnd.random() < 0.1, rnd.random() < 0.5
        alc.update_lane_change(blindspot_detected=bsm, edge_detected=edge, brake_pressed=False)
        ref += DT_MDL
        if bsm:
          ref = ONE_SECOND_DELAY if mode == AutoLaneChangeMode.NUDGELESS else delay + ONE_SECOND_DELAY
        if edge:
          ref = min(ref, EDGE_DELAY if mode == AutoLaneChangeMode.NUDGELESS else delay + EDGE_DELAY)
        assert alc.lane_change_wait_timer == ref

  def _dh_start_time(self, block_until, reader=False):
    """DesireHelper, 0.5 s mode, 110 km/h, right blinker; right road-edge block from the onset until block_until s; returns the
    time from the onset frame to laneChangeStarting. reader: carState as modeld's SubMaster gives it (a capnp reader decoded from
    the bytes of a cereal Event; car-message test)"""
    class CS:
      vEgo = V_MOTORWAY
      leftBlinker = leftBlindspot = rightBlindspot = brakePressed = steeringPressed = False
      rightBlinker = True
      steeringTorque = 0.0

    def car_state():
      if not reader:
        return CS()
      msg = messaging.new_message('carState')
      for k in ('vEgo', 'leftBlinker', 'rightBlinker', 'leftBlindspot', 'rightBlindspot', 'brakePressed', 'steeringPressed',
                'steeringTorque'):
        setattr(msg.carState, k, getattr(CS, k))
      return messaging.log_from_bytes(msg.to_bytes()).carState
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.HALF_SECOND
    dh.alc.read_params = lambda: None
    n = 0
    trace = []
    while dh.lane_change_state != LaneChangeState.laneChangeStarting:
      dh.update(car_state(), True, 0.0, False, n * DT_MDL < block_until)
      trace.append((int(dh.lane_change_state), dh.alc.lane_change_wait_timer, dh.alc.wait_timer_free, dh.alc.lane_change_blocked))
      n += 1
      assert n < 400
    return n * DT_MDL, trace

  def test_desire_helper_earliest_start(self):
    """end to end through DesireHelper: a block that clears 0.2 s after the onset -> start at the set wait (0.5 s, the 11th frame
    as without a block); a block until 2.0 s -> start EDGE_CLEAR_WAIT after the clear (Av plus: 0.5 s or 0.1 s)"""
    t_none, _ = self._dh_start_time(0.0)
    t_early, _ = self._dh_start_time(0.2)
    t_late, _ = self._dh_start_time(2.0)
    assert abs(t_early - t_none) < 1e-9, (t_early, t_none)
    assert abs(t_none - 0.55) <= 0.051, t_none
    assert abs(t_late - (2.0 + EDGE_CLEAR_WAIT + DT_MDL)) <= 0.051, t_late

  def test_car_message_reader(self):
    """car-message test: carState decoded from the bytes of a cereal Event (as modeld's SubMaster gives it) gives the same states,
    timers and start frame as the plain-object path, bit for bit, with and without a block"""
    for block_until in (0.0, 0.2, 2.0):
      ta, a = self._dh_start_time(block_until)
      tb, b = self._dh_start_time(block_until, reader=True)
      assert ta == tb and a == b, block_until
      assert all(np.isfinite(x[1]) and np.isfinite(x[2]) for x in b)

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_wait_low_speed_as_upstream(self, timer_state, timer_delay):
    """Inster option Av: at and below EDGE_RESTART_BP[0] (80 km/h) the wait after the clear is upstream's: 2 s (nudgeless 2.05 s)."""
    frames = self._frames_to_allowed_after_edge(timer_state, EDGE_RESTART_BP[0] - 0.5)
    expected_wait = abs(EDGE_DELAY) + (timer_delay if timer_state == AutoLaneChangeMode.NUDGELESS else 0.)
    expected = int(round(expected_wait / DT_MDL)) + 1
    assert abs(frames - expected) <= 1, (frames, expected)

  @parameterized.expand(AUTO_LANE_CHANGE_TIMER_COMBOS)
  def test_edge_wait_mid_speed_between(self, timer_state, timer_delay):
    """Inster option Av: half way between the two speed points (smootherstep 0.5) the wait is half way between upstream's and
    EDGE_CLEAR_WAIT."""
    frames = self._frames_to_allowed_after_edge(timer_state, sum(EDGE_RESTART_BP) / 2)
    up = abs(EDGE_DELAY) + (timer_delay if timer_state == AutoLaneChangeMode.NUDGELESS else 0.)
    expected = int(round((up + EDGE_CLEAR_WAIT) / 2 / DT_MDL)) + 1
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
