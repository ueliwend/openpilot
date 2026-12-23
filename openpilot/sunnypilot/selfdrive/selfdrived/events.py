"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log, custom
from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.selfdrived.events_base import EventsBase, Priority, ET, Alert, \
  NoEntryAlert, ImmediateDisableAlert, EngagementAlert, AlertCallbackType, wrong_car_mode_alert
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import PCM_LONG_REQUIRED_MAX_SET_SPEED, CONFIRM_SPEED_THRESHOLD
from openpilot.common.hardware import HARDWARE
from openpilot.common.realtime import DT_CTRL

AlertSize = log.SelfdriveState.AlertSize
AlertStatus = log.SelfdriveState.AlertStatus
VisualAlert = car.CarControl.HUDControl.VisualAlert
AudibleAlert = car.CarControl.HUDControl.AudibleAlert
AudibleAlertSP = custom.SelfdriveStateSP.AudibleAlert
EventNameSP = custom.OnroadEventSP.EventName


# get event name from enum
EVENT_NAME_SP = {v: k for k, v in EventNameSP.schema.enumerants.items()}

IS_MICI = HARDWARE.get_device_type() == 'mici'


# Inster (Av plus, owner 18 Dec 2026 00:09): before a mapped motorway exit on the signalled side the road-edge alert keeps its text,
# status and size but plays no sound; everywhere else it is upstream's. The block itself (modeld) is not touched.
MAP_EXIT_MAX_AGE = 2.5  # s: liveMapDataSP is sent at 1 Hz; an older message (or none) gives the sound as upstream


def motorway_exit_on_side(sm: messaging.SubMaster) -> bool:
  """a fresh liveMapDataSP (valid position) shows a mapped motorway exit ahead on the side of the signalled lane change"""
  if 'liveMapDataSP' not in sm.data or 'modelV2' not in sm.data:
    return False
  if not sm.recv_frame['liveMapDataSP'] or not sm.valid['liveMapDataSP']:
    return False
  if (sm.frame - sm.recv_frame['liveMapDataSP']) * DT_CTRL > MAP_EXIT_MAX_AGE:
    return False
  lmd = sm['liveMapDataSP']
  direction = sm['modelV2'].meta.laneChangeDirection
  return bool((direction == log.LaneChangeDirection.right and lmd.motorwayExitAheadRight) or
              (direction == log.LaneChangeDirection.left and lmd.motorwayExitAheadLeft))


def _lane_change_side(sm: messaging.SubMaster) -> str | None:
  direction = sm['modelV2'].meta.laneChangeDirection
  if direction == log.LaneChangeDirection.left:
    return 'left'
  if direction == log.LaneChangeDirection.right:
    return 'right'
  return None


# Inster (silent edge after the exit, owner 20 Dec 2026 16:38): once the road-edge alert has played without sound for a mapped exit,
# it stays without sound while the same blinker stays on, ending at the latest POST_EXIT_M past the exit node (a distance, owner
# 19 Dec 14:16). Case: the lane change into the exit lane is done, the blinker is still on, desire_helper goes back to "pre" and the
# exit lane's road edge blocks again after the car has passed the exit node (exit flag off). The alert is still shown and the block
# (modeld) is untouched; nothing new sounds. The latch ends only while the alert is not shown (RELEASE_GAP), so a shown alert never
# changes its sound, and one alert that stays on past POST_EXIT_M stays quiet to its end; the next road-edge alert after the end
# sounds as upstream unless the exit flag holds it quiet.
POST_EXIT_M = 400.0  # m past the mapped exit node (inster-dev results/2026-12-20_silent_edge_after_exit)
RELEASE_GAP = 20     # cycles (0.2 s) without the road-edge event before the latch may end: AlertManager keeps an alert shown up to
                     # its duration (0.1 s) after the event drops, and a release inside that tail would switch the sound on


class RoadEdgeExitQuiet:
  """Latch of the silent road-edge alert past a mapped exit; selfdrived calls update() once per cycle (before the alerts)."""
  def __init__(self):
    self.odo = 0.0                                                  # m driven since start (vEgo per cycle)
    self.node_odo: dict[str, float] = {}                            # side -> odometer at that side's exit node (last flagged map message)
    self.side: str | None = None                                    # side of the latched silent alert, None = not latched
    self.gap = 0                                                    # cycles since the road-edge event was last on

  def update(self, sm: messaging.SubMaster, CS: car.CarState, road_edge_alert: bool) -> None:
    self.odo += max(float(CS.vEgo), 0.0) * DT_CTRL
    self.gap = 0 if road_edge_alert else self.gap + 1
    if 'liveMapDataSP' in sm.data and sm.updated['liveMapDataSP'] and sm.valid['liveMapDataSP']:
      lmd = sm['liveMapDataSP']
      # motorwayExitDistance is the nearer flagged exit of either side: with exits on both sides the window may end early, never late
      for side, flagged in (('left', lmd.motorwayExitAheadLeft), ('right', lmd.motorwayExitAheadRight)):
        if flagged:
          self.node_odo[side] = self.odo + float(lmd.motorwayExitDistance)
    if road_edge_alert and motorway_exit_on_side(sm):
      self.side = _lane_change_side(sm)
    if self.side is not None and self.gap > RELEASE_GAP:
      # released only between alerts: a sound switched on in the middle of a shown alert would play (soundd plays on a change)
      blinker = CS.leftBlinker if self.side == 'left' else CS.rightBlinker
      node = self.node_odo.get(self.side)
      if not blinker or node is None or self.odo - node > POST_EXIT_M:
        self.side = None

  def quiet(self, sm: messaging.SubMaster) -> bool:
    return self.side is not None and 'modelV2' in sm.data and _lane_change_side(sm) == self.side


ROAD_EDGE_EXIT_QUIET = RoadEdgeExitQuiet()


def lane_change_road_edge_alert(CP: car.CarParams, CS: car.CarState, sm: messaging.SubMaster, metric: bool, soft_disable_time: int,
                                personality) -> Alert:
  quiet = motorway_exit_on_side(sm) or ROAD_EDGE_EXIT_QUIET.quiet(sm)
  return Alert(
    "Lane Change Unavailable: Road Edge",
    "",
    AlertStatus.userPrompt, AlertSize.small,
    Priority.LOW, VisualAlert.none, AudibleAlert.none if quiet else AudibleAlert.prompt, 0.1)


def speed_limit_adjust_alert(CP: car.CarParams, CS: car.CarState, sm: messaging.SubMaster, metric: bool, soft_disable_time: int, personality) -> Alert:
  speedLimit = sm['longitudinalPlanSP'].speedLimit.resolver.speedLimit
  speed = round(speedLimit * (CV.MS_TO_KPH if metric else CV.MS_TO_MPH))
  message = f'Adjusting to {speed} {"km/h" if metric else "mph"} speed limit'
  return Alert(
    message,
    "",
    AlertStatus.normal, AlertSize.small,
    Priority.LOW, VisualAlert.none, AudibleAlert.none, 4.)


def speed_limit_pre_active_alert(CP: car.CarParams, CS: car.CarState, sm: messaging.SubMaster, metric: bool, soft_disable_time: int, personality) -> Alert:
  speed_conv = CV.MS_TO_KPH if metric else CV.MS_TO_MPH
  v_cruise_cluster = CS.vCruiseCluster
  set_speed = sm['controlsState'].deprecated.vCruise if v_cruise_cluster == 0.0 else v_cruise_cluster
  set_speed_conv = round(set_speed * speed_conv)

  speed_limit_final_last = sm['longitudinalPlanSP'].speedLimit.resolver.speedLimitFinalLast
  speed_limit_final_last_conv = round(speed_limit_final_last * speed_conv)
  alert_1_str = ""
  alert_size = AlertSize.small

  if CP.openpilotLongitudinalControl and CP.pcmCruise:
    # PCM long
    cst_low, cst_high = PCM_LONG_REQUIRED_MAX_SET_SPEED[metric]
    pcm_long_required_max = cst_low if speed_limit_final_last_conv < CONFIRM_SPEED_THRESHOLD[metric] else cst_high
    pcm_long_required_max_set_speed_conv = round(pcm_long_required_max * speed_conv)
    speed_unit = "km/h" if metric else "mph"

    alert_1_str = f"Speed Limit Assist: set to {pcm_long_required_max_set_speed_conv} {speed_unit} to engage"
  else:
    if IS_MICI:
      if set_speed_conv < speed_limit_final_last_conv:
        alert_1_str = "Press + to confirm speed limit"
      elif set_speed_conv > speed_limit_final_last_conv:
        alert_1_str = "Press - to confirm speed limit"
    else:
      alert_size = AlertSize.none

  return Alert(
    alert_1_str,
    "",
    AlertStatus.normal, alert_size,
    Priority.LOW, VisualAlert.none, AudibleAlertSP.promptSingleLow, .1)


class EventsSP(EventsBase):
  def __init__(self):
    super().__init__()
    self.event_counters = dict.fromkeys(EVENTS_SP.keys(), 0)

  def get_events_mapping(self) -> dict[int, dict[str, Alert | AlertCallbackType]]:
    return EVENTS_SP

  def get_event_name(self, event: int):
    return EVENT_NAME_SP[event]

  def get_event_msg_type(self):
    return custom.OnroadEventSP.Event


EVENTS_SP: dict[int, dict[str, Alert | AlertCallbackType]] = {
  # sunnypilot
  EventNameSP.lkasEnable: {
    ET.ENABLE: EngagementAlert(AudibleAlert.engage),
  },

  EventNameSP.lkasDisable: {
    ET.USER_DISABLE: EngagementAlert(AudibleAlert.disengage),
  },

  EventNameSP.manualSteeringRequired: {
    ET.USER_DISABLE: Alert(
      "Automatic Lane Centering is OFF",
      "Manual Steering Required",
      AlertStatus.normal, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlert.disengage, 1.),
  },

  EventNameSP.manualLongitudinalRequired: {
    ET.WARNING: Alert(
      "Smart/Adaptive Cruise Control: OFF",
      "Manual Speed Control Required",
      AlertStatus.normal, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, 1.),
  },

  EventNameSP.silentLkasEnable: {
    ET.ENABLE: EngagementAlert(AudibleAlert.none),
  },

  EventNameSP.silentLkasDisable: {
    ET.USER_DISABLE: EngagementAlert(AudibleAlert.none),
  },

  EventNameSP.silentBrakeHold: {
    ET.WARNING: EngagementAlert(AudibleAlert.none),
    ET.NO_ENTRY: NoEntryAlert("Brake Hold Active"),
  },

  EventNameSP.silentWrongGear: {
    ET.WARNING: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, 0.),
    ET.NO_ENTRY: Alert(
      "Gear not D",
      "openpilot Unavailable",
      AlertStatus.normal, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, 0.),
  },

  EventNameSP.silentReverseGear: {
    ET.PERMANENT: Alert(
      "Reverse\nGear",
      "",
      AlertStatus.normal, AlertSize.full,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, .2, creation_delay=0.5),
    ET.NO_ENTRY: NoEntryAlert("Reverse Gear"),
  },

  EventNameSP.silentDoorOpen: {
    ET.WARNING: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, 0.),
    ET.NO_ENTRY: NoEntryAlert("Door Open"),
  },

  EventNameSP.silentSeatbeltNotLatched: {
    ET.WARNING: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, 0.),
    ET.NO_ENTRY: NoEntryAlert("Seatbelt Unlatched"),
  },

  EventNameSP.silentParkBrake: {
    ET.WARNING: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, 0.),
    ET.NO_ENTRY: NoEntryAlert("Parking Brake Engaged"),
  },

  EventNameSP.controlsMismatchLateral: {
    ET.IMMEDIATE_DISABLE: ImmediateDisableAlert("Controls Mismatch: Lateral"),
    ET.NO_ENTRY: NoEntryAlert("Controls Mismatch: Lateral"),
  },

  EventNameSP.wrongCarModeAlertOnly: {
    ET.WARNING: wrong_car_mode_alert,
  },

  EventNameSP.pedalPressedAlertOnly: {
    ET.WARNING: NoEntryAlert("Pedal Pressed")
  },

  EventNameSP.laneTurnLeft: {
    ET.WARNING: Alert(
      "Turning Left",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, 1.),
  },

  EventNameSP.laneTurnRight: {
    ET.WARNING: Alert(
      "Turning Right",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, 1.),
  },

  EventNameSP.speedLimitActive: {
    ET.WARNING: Alert(
      "Auto adjusting to speed limit",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.promptSingleHigh, 5.),
  },

  EventNameSP.speedLimitChanged: {
    ET.WARNING: Alert(
      "Set speed changed",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.promptSingleHigh, 5.),
  },

  EventNameSP.speedLimitPreActive: {
    ET.WARNING: speed_limit_pre_active_alert,
  },

  EventNameSP.speedLimitPending: {
    ET.WARNING: Alert(
      "Auto adjusting to last speed limit",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.promptSingleHigh, 5.),
  },

  EventNameSP.e2eChime: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlert.prompt, 3.),
  },

  EventNameSP.laneChangeRoadEdge: {
    ET.WARNING: lane_change_road_edge_alert,
  },

  # Inster: roundabout slowdown (option 1A): once per roundabout; the car does not give way by itself. Advisory: shown, no
  # sound (owner 18 Dec 16:09: "no audible warning for this kind of thing please!")
  EventNameSP.roundaboutGiveWay: {
    ET.WARNING: Alert(
      "Roundabout: you give way",
      "Slowing for the roundabout",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.MID, VisualAlert.none, AudibleAlert.none, 4.),
  },

  # Inster: an announced roundabout slowdown ends without the driver (position lost, jump, motorway beside the road). Keeps
  # its sound: the car no longer slows for a roundabout the driver was told it would, so the driver may have to brake at once
  EventNameSP.roundaboutSlowdownEnded: {
    ET.WARNING: Alert(
      "Roundabout slowdown ended",
      "Brake yourself if needed",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.MID, VisualAlert.none, AudibleAlert.prompt, 4.),
  },

  # Inster (task -1295-): an add-on of plannerd / radard had a fault (exception or non-finite value) and is off for this drive
  # (stock behaviour in its place), or the planner had to replace a non-finite value within the last 3 s. Advisory: shown, no
  # sound (owner 18 Dec 16:09): the car keeps driving on the stock path; nothing has to be done at once
  EventNameSP.insterAddOnFault: {
    ET.PERMANENT: Alert(
      "Inster add-on fault: stock behaviour",
      "Drive on normally; report this drive",
      AlertStatus.normal, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, .2),
  },

  # Inster (task 2026-12-23-04): the same alert when Keep Right in modeld (modelDataV2SP.insterAddOnsOff) or the Inster steering
  # controller in controlsd (carControlSP.insterAddOnsOff) is off for the drive after a fault; raised by selfdrived (lateral_addons_off)

  # Inster (task -1295-, review R1): in this cycle the plan could not use a lead or the driving model (non-finite value), or the
  # known-distance rule faulted while it was braking (its braking is released as a ramp). Keeps a sound (owner 18 Dec 16:09: sound
  # only where the driver must act at once): the car may not slow for what is ahead
  EventNameSP.insterPlanBlind: {
    ET.WARNING: Alert(
      "Planner input invalid",
      "Brake yourself if needed",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.MID, VisualAlert.none, AudibleAlert.prompt, .5),
  },

  EventNameSP.bigModelReady: {
    ET.PERMANENT: Alert(
      "Big Model Ready",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlert.prompt, 2.),
  },
}


def lateral_addons_off(sm) -> list[str]:
  """names of the lateral add-ons switched off for this drive after a fault (task 2026-12-23-04): modeld's ("modeld.<name>",
  modelDataV2SP.insterAddOnsOff) and controlsd's ("controlsd.<name>", carControlSP.insterAddOnsOff); empty on a healthy drive"""
  return [f"modeld.{n}" for n in sm['modelDataV2SP'].insterAddOnsOff] + \
         [f"controlsd.{n}" for n in sm['carControlSP'].insterAddOnsOff]
