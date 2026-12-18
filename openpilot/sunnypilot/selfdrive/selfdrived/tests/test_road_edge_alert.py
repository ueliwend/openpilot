"""Inster Av plus: the road-edge lane-change alert plays no sound before a mapped motorway exit on the signalled side; text,
status, size, priority and duration stay as upstream, and everywhere else the sound is upstream's (AudibleAlert.prompt)."""
from openpilot.cereal import log, custom
from opendbc.car.structs import car
from openpilot.sunnypilot.selfdrive.selfdrived.events import EVENTS_SP, MAP_EXIT_MAX_AGE, lane_change_road_edge_alert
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
