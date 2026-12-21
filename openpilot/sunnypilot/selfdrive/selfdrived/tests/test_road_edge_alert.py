"""Inster Av plus: the road-edge lane-change alert plays no sound before a mapped motorway exit on the signalled side; text,
status, size, priority and duration stay as upstream, and everywhere else the sound is upstream's (AudibleAlert.prompt)."""
from openpilot.cereal import log, custom
from opendbc.car.structs import car
from openpilot.sunnypilot.selfdrive.selfdrived import events as ev
from openpilot.sunnypilot.selfdrive.selfdrived.events import EVENTS_SP, MAP_EXIT_MAX_AGE, POST_EXIT_M, RELEASE_GAP, \
  RoadEdgeExitQuiet, lane_change_road_edge_alert
from openpilot.sunnypilot.selfdrive.selfdrived.events_base import ET
from openpilot.common.realtime import DT_CTRL

AudibleAlert = car.CarControl.HUDControl.AudibleAlert
Dir = log.LaneChangeDirection


class O:
  pass


class FakeSM:
  def __init__(self, direction, left=False, right=False, age_s=0.5, valid=True, received=True, with_map=True):
    self.frame = 10_000
    lmd = O()
    lmd.motorwayExitAheadLeft, lmd.motorwayExitAheadRight = left, right
    mv = O()
    mv.meta = O()
    mv.meta.laneChangeDirection = direction
    self.data = {'modelV2': mv}
    if with_map:
      self.data['liveMapDataSP'] = lmd
    self.recv_frame = {'liveMapDataSP': (self.frame - int(round(age_s / DT_CTRL))) if received else 0}
    self.valid = {'liveMapDataSP': valid}

  def __getitem__(self, k):
    return self.data[k]


def sound(sm):
  return lane_change_road_edge_alert(None, None, sm, True, 0, None).audible_alert


def test_event_is_the_callable():
  assert EVENTS_SP[custom.OnroadEventSP.EventName.laneChangeRoadEdge][ET.WARNING] is lane_change_road_edge_alert


def test_quiet_only_on_the_exit_side():
  assert sound(FakeSM(Dir.right, right=True)) == AudibleAlert.none
  assert sound(FakeSM(Dir.left, left=True)) == AudibleAlert.none
  assert sound(FakeSM(Dir.right, left=True)) == AudibleAlert.prompt
  assert sound(FakeSM(Dir.left, right=True)) == AudibleAlert.prompt
  assert sound(FakeSM(Dir.right)) == AudibleAlert.prompt


def test_sound_when_map_stale_invalid_or_absent():
  assert sound(FakeSM(Dir.right, right=True, age_s=MAP_EXIT_MAX_AGE + 0.1)) == AudibleAlert.prompt
  assert sound(FakeSM(Dir.right, right=True, valid=False)) == AudibleAlert.prompt
  assert sound(FakeSM(Dir.right, right=True, received=False)) == AudibleAlert.prompt
  assert sound(FakeSM(Dir.right, right=True, with_map=False)) == AudibleAlert.prompt


def test_rest_of_the_alert_unchanged():
  for sm in (FakeSM(Dir.right, right=True), FakeSM(Dir.right)):
    a = lane_change_road_edge_alert(None, None, sm, True, 0, None)
    assert (a.alert_text_1, a.alert_text_2) == ("Lane Change Unavailable: Road Edge", "")
    assert a.alert_status == log.SelfdriveState.AlertStatus.userPrompt
    assert a.alert_size == log.SelfdriveState.AlertSize.small
    assert a.visual_alert == car.CarControl.HUDControl.VisualAlert.none
    assert a.duration == int(0.1 / DT_CTRL)


# Silent edge after the exit (owner 20 Dec 2026 16:38): once the alert was quiet for a mapped exit, it stays quiet while the same
# blinker stays on, up to POST_EXIT_M past the exit node; released only between alerts.
class Drive:
  """selfdrived's cycle at 100 Hz: map message at 1 Hz (exit flag on the right while the node is ahead), carState, then the latch
  update and the alert's sound when the road-edge event is on"""
  def __init__(self, monkeypatch, node_m=300.0, v=30.0):
    self.q = RoadEdgeExitQuiet()
    monkeypatch.setattr(ev, 'ROAD_EDGE_EXIT_QUIET', self.q)
    self.sm = FakeSM(Dir.right, right=False, age_s=0.0)
    self.sm.updated = {'liveMapDataSP': False}
    self.x, self.node, self.v, self.k = 0.0, node_m, v, 0

  def step(self, blinker=True, edge=False, direction=Dir.right):
    self.sm.frame += 1
    self.k += 1
    self.sm.data['modelV2'].meta.laneChangeDirection = direction
    self.sm.updated['liveMapDataSP'] = self.k % 100 == 1
    if self.sm.updated['liveMapDataSP']:
      lmd = self.sm.data['liveMapDataSP']
      ahead = self.node - self.x
      lmd.motorwayExitAheadLeft = False
      lmd.motorwayExitAheadRight = 0 <= ahead <= 600
      lmd.motorwayExitDistance = ahead if 0 <= ahead <= 600 else 0.0
      self.sm.recv_frame['liveMapDataSP'] = self.sm.frame
    CS = car.CarState(vEgo=self.v, rightBlinker=blinker, leftBlinker=False)
    self.q.update(self.sm, CS, edge)
    self.x += self.v * DT_CTRL
    return sound(self.sm) if edge else None

  def drive_to(self, x, **kw):
    out = set()
    while self.x < x:
      out.add(self.step(**kw))
    return out - {None}


def test_quiet_after_the_node_while_the_blinker_stays_on(monkeypatch):
  d = Drive(monkeypatch)
  d.drive_to(50.0)
  assert d.drive_to(150.0, edge=True) == {AudibleAlert.none}            # first block: exit flag
  d.drive_to(320.0)                                                       # lane change done, node passed, blinker on
  assert d.drive_to(400.0, edge=True) == {AudibleAlert.none}             # exit lane's edge: latched
  d.drive_to(450.0)
  assert d.drive_to(300.0 + POST_EXIT_M - 10.0, edge=True) == {AudibleAlert.none}   # a new block within the distance: quiet
  d.drive_to(300.0 + POST_EXIT_M + 20.0)
  assert d.drive_to(300.0 + POST_EXIT_M + 60.0, edge=True) == {AudibleAlert.prompt}   # past the distance: upstream's sound


def test_blinker_off_ends_it(monkeypatch):
  d = Drive(monkeypatch)
  d.drive_to(150.0, edge=True)
  d.drive_to(320.0)
  d.step(blinker=False)
  assert d.drive_to(360.0, edge=True) == {AudibleAlert.prompt}


def test_other_side_and_no_quiet_alert_no_latch(monkeypatch):
  d = Drive(monkeypatch)
  d.drive_to(150.0, edge=True)
  d.drive_to(320.0)
  assert d.drive_to(340.0, edge=True, direction=Dir.left) == {AudibleAlert.prompt}
  d = Drive(monkeypatch)
  d.drive_to(150.0)                                                       # exit flag but no road-edge alert: nothing latched
  d.drive_to(320.0)
  assert d.drive_to(360.0, edge=True) == {AudibleAlert.prompt}
  d = Drive(monkeypatch, node_m=2000.0)                                   # loud alert (no exit within the window): no latch
  assert d.drive_to(100.0, edge=True) == {AudibleAlert.prompt}
  assert d.q.side is None


def test_never_switched_on_in_a_shown_alert(monkeypatch):
  d = Drive(monkeypatch)
  d.drive_to(150.0, edge=True)
  d.drive_to(320.0)
  assert d.drive_to(300.0 + POST_EXIT_M + 200.0, edge=True) == {AudibleAlert.none}   # one alert across the distance: stays quiet
  for _ in range(5):                                                      # the event drops for less than the alert's display tail
    d.step()
  assert d.q.side is not None
  assert d.step(edge=True) == AudibleAlert.none                           # and comes back: the shown alert stays quiet
  for _ in range(RELEASE_GAP + 1):                                        # alert ended; released between alerts
    d.step()
  assert d.q.side is None
  assert d.step(edge=True) == AudibleAlert.prompt                         # a new alert past the distance: upstream's sound
  d = Drive(monkeypatch)
  d.drive_to(150.0, edge=True)
  d.drive_to(320.0)
  d.step(edge=True)
  assert d.step(blinker=False, edge=True) == AudibleAlert.none            # blinker off while modeld still shows "pre": quiet
