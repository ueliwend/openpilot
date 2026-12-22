"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from enum import IntEnum

from openpilot.selfdrive.ui.sunnypilot.layouts.settings.cruise_sub_layouts.speed_limit_settings import SpeedLimitSettingsLayout
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.initial_cruise_speed import INITIAL_MAX_SPEED_TITLE, INITIAL_MAX_SPEED_DESC, \
  InitialCruiseSpeedControlSP, initial_cruise_speed_item_sp
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.sunnypilot.widgets.list_view import toggle_item_sp, option_item_sp, simple_button_item_sp
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.scroller_tici import Scroller


class PanelType(IntEnum):
  CRUISE = 0
  SLA = 1


ICBM_DESC = tr_noop("When enabled, sunnypilot will attempt to manage the built-in cruise control buttons " +
                    "by emulating button presses for limited longitudinal control.")
ICMB_UNAVAILABLE = tr_noop("Intelligent Cruise Button Management is currently unavailable on this platform.")
ICMB_UNAVAILABLE_LONG_AVAILABLE = tr_noop("Disable the sunnypilot Longitudinal Control (alpha) toggle to allow Intelligent Cruise Button Management.")
ICMB_UNAVAILABLE_LONG_UNAVAILABLE = tr_noop("sunnypilot Longitudinal Control is the default longitudinal control for this platform.")

ACC_ENABLED_DESCRIPTION = tr_noop("Enable custom Short & Long press increments for cruise speed increase/decrease.")
ACC_NOLONG_DESCRIPTION = tr_noop("This feature can only be used with sunnypilot longitudinal control enabled.")
ACC_PCMCRUISE_DISABLED_DESCRIPTION = tr_noop("This feature is not supported on this platform due to vehicle limitations.")
ONROAD_ONLY_DESCRIPTION = tr_noop("Start the vehicle to check vehicle compatibility.")


class CruiseLayout(Widget):
  def __init__(self):
    super().__init__()
    self._current_panel = PanelType.CRUISE
    self._speed_limit_layout = SpeedLimitSettingsLayout(lambda: self._set_current_panel(PanelType.CRUISE))

    items = self._initialize_items()
    self._scroller = Scroller(items, line_separator=True, spacing=0)

  def _initialize_items(self):

    self.icbm_toggle = toggle_item_sp(
      title=tr("Intelligent Cruise Button Management (ICBM) (Alpha)"),
      description="",
      param="IntelligentCruiseButtonManagement")

    self.scc_v_toggle = toggle_item_sp(
      title=tr("Smart Cruise Control - Vision"),
      description=tr("Slow down for curves the driving model sees ahead: smooth braking that starts at a known distance before the curve, to a comfortable curve speed."),
      param="SmartCruiseControlVision")

    self.scc_m_toggle = toggle_item_sp(
      title=tr("Smart Cruise Control - Map"),
      description=tr("Use map data to estimate the appropriate speed to drive through turns ahead. With sunnypilot longitudinal control it brakes up to 1.2 m/s² (1.5 when late) once the driving model also sees the curve, otherwise gently."),
      param="SmartCruiseControlMap")

    self.roundabout_toggle = toggle_item_sp(
      title=tr("Roundabout Slowdown"),
      description=tr("Slows to about 16 km/h at the give-way line of roundabouts of the built-in map (Switzerland, Austria; OpenStreetMap), then lets the speed rise to about 20 km/h in the ring and holds it there, with the message \"Roundabout: you give way\" (shown, no sound). You must still give way: the car does not look for traffic in the ring. Pressing the gas pauses it; when you let go it carries on for the same roundabout, unless only firmer braking (more than about 1 m/s²) would still reach the line speed, or you pressed while it was braking or about to brake, or within 60 m of the line, and let go within 60 m of the line: then it stays off for that roundabout. In the ring the gas ends it. Needs a good GPS position: without the message nothing is known about the roundabout, so brake yourself."),
      param="RoundaboutSlowdown")

    self.accel_boost_toggle = toggle_item_sp(
      title=tr("Acceleration Boost"),
      description=tr("Adds a small push on top of sunnypilot's own acceleration, stronger in Aggressive and gentler in Relaxed. " +
                     "Eases off in curves and when sunnypilot slows or stops. Never goes past your set speed, and lead-car following still comes first."),
      param="AccelBoostSP")

    self.free_road_pickup_toggle = toggle_item_sp(
      title=tr("Free-Road Pick-Up"),
      description=tr("When the road ahead is free, picks up speed toward your set speed more briskly than the driving model alone: gently when rolling off (0.4 m/s²), rising smoothly to 1.2 m/s² at 35 km/h and above (less above about 100 km/h, where the car cannot give more), easing into the set speed without overshoot. Acts only while no car has been ahead for 5 s, the model does not want to slow or stop, no curve is ahead, and no roundabout or motorway exit of the built-in map (Switzerland, Austria; elsewhere there is no map check) is ahead; needs a good GPS position. Traffic lights, junctions and crossings are not on the map: watch for them yourself. Off: acceleration as before."),
      param="FreeRoadPickup")

    self.custom_acc_toggle = toggle_item_sp(
      title=tr("Custom ACC Speed Increments"),
      description="",
      param="CustomAccIncrementsEnabled",
      callback=self._on_custom_acc_toggle)

    self.custom_acc_short_increment = option_item_sp(
      title=tr("Short Press Increment"),
      param="CustomAccShortPressIncrement",
      min_value=1, max_value=10, value_change_step=1,
      inline=True)

    self.custom_acc_long_increment = option_item_sp(
      title=tr("Long Press Increment"),
      param="CustomAccLongPressIncrement",
      value_map={1: 1, 2: 5, 3: 10},
      min_value=1, max_value=3, value_change_step=1,
      inline=True)

    # Initial Max Speed (fallback): moved here from Toggles, next to Speed Limit (owner, 21 Nov 2026)
    self.initial_cruise_speed = initial_cruise_speed_item_sp(
      title=lambda: tr(INITIAL_MAX_SPEED_TITLE),
      description=lambda: tr(INITIAL_MAX_SPEED_DESC),
      action_item=InitialCruiseSpeedControlSP(),
    )
    self.initial_cruise_speed.set_visible(lambda: ui_state.CP is not None and ui_state.has_longitudinal_control and not ui_state.CP.pcmCruise)

    self.sla_settings_button = simple_button_item_sp(
      button_text=lambda: tr("Speed Limit"),
      button_width=800,
      callback=lambda: self._set_current_panel(PanelType.SLA)
    )

    items = [
      self.icbm_toggle,
      self.scc_v_toggle,
      self.scc_m_toggle,
      self.roundabout_toggle,
      self.accel_boost_toggle,
      self.free_road_pickup_toggle,
      self.custom_acc_toggle,
      self.custom_acc_short_increment,
      self.custom_acc_long_increment,
      self.initial_cruise_speed,
      self.sla_settings_button,
    ]
    return items

  def _render(self, rect):
    if self._current_panel == PanelType.SLA:
      self._speed_limit_layout.render(rect)
    else:
      self._scroller.render(rect)

  def show_event(self):
    self._set_current_panel(PanelType.CRUISE)
    self._scroller.show_event()
    ui_state.update_params()
    self.initial_cruise_speed.action_item.refresh()
    self.icbm_toggle.show_description(True)
    self.custom_acc_toggle.show_description(True)

  def _set_current_panel(self, panel: PanelType):
    self._current_panel = panel
    if panel == PanelType.SLA:
      self._speed_limit_layout.show_event()

  def _update_state(self):
    super()._update_state()

    if ui_state.CP is not None and ui_state.CP_SP is not None:
      has_icbm = ui_state.has_icbm
      has_long = ui_state.has_longitudinal_control

      if ui_state.CP_SP.intelligentCruiseButtonManagementAvailable and not has_long:
        self.icbm_toggle.action_item.set_enabled(ui_state.is_offroad())
        self.icbm_toggle.set_description(tr(ICBM_DESC))
      else:
        if ui_state.car_recognised:  # an unrecognised start keeps the setting
          ui_state.params.remove("IntelligentCruiseButtonManagement")
        self.icbm_toggle.action_item.set_enabled(False)

        long_desc = ICMB_UNAVAILABLE
        if has_long:
          if ui_state.CP.alphaLongitudinalAvailable:
            long_desc += " " + ICMB_UNAVAILABLE_LONG_AVAILABLE
          else:
            long_desc += " " + ICMB_UNAVAILABLE_LONG_UNAVAILABLE

        new_desc = "<b>" + tr(long_desc) + "</b>\n\n" + tr(ICBM_DESC)
        if self.icbm_toggle.description != new_desc:
          self.icbm_toggle.set_description(new_desc)
          self.icbm_toggle.show_description(True)

      self.accel_boost_toggle.action_item.set_enabled(has_long)
      self.free_road_pickup_toggle.action_item.set_enabled(has_long)
      self.roundabout_toggle.action_item.set_enabled(has_long)

      if has_long or has_icbm:
        self.custom_acc_toggle.action_item.set_enabled(((has_long and not ui_state.CP.pcmCruise) or has_icbm) and ui_state.is_offroad())
        self.scc_v_toggle.action_item.set_enabled(True)
        self.scc_m_toggle.action_item.set_enabled(True)
      else:
        if ui_state.car_recognised:  # an unrecognised start keeps the settings
          ui_state.params.remove("CustomAccIncrementsEnabled")
          ui_state.params.remove("SmartCruiseControlVision")
          ui_state.params.remove("SmartCruiseControlMap")
          ui_state.params.remove("RoundaboutSlowdown")
        self.custom_acc_toggle.action_item.set_enabled(False)
        self.scc_v_toggle.action_item.set_enabled(False)
        self.scc_m_toggle.action_item.set_enabled(False)

    else:
      has_icbm = has_long = False
      self.icbm_toggle.action_item.set_enabled(False)
      self.accel_boost_toggle.action_item.set_enabled(False)
      self.free_road_pickup_toggle.action_item.set_enabled(False)
      self.roundabout_toggle.action_item.set_enabled(False)
      self.icbm_toggle.set_description(tr(ONROAD_ONLY_DESCRIPTION))

    show_custom_acc_desc = False

    if ui_state.is_offroad():
      new_custom_acc_desc = tr(ONROAD_ONLY_DESCRIPTION)
      show_custom_acc_desc = True
    else:
      if has_long or has_icbm:
        if has_long and ui_state.CP.pcmCruise:
          new_custom_acc_desc = tr(ACC_PCMCRUISE_DISABLED_DESCRIPTION)
          show_custom_acc_desc = True
        else:
          new_custom_acc_desc = tr(ACC_ENABLED_DESCRIPTION)
      else:
        new_custom_acc_desc = tr(ACC_NOLONG_DESCRIPTION)
        show_custom_acc_desc = True
        self.custom_acc_toggle.action_item.set_state(False)

    if self.custom_acc_toggle.description != new_custom_acc_desc:
      self.custom_acc_toggle.set_description(new_custom_acc_desc)
      if show_custom_acc_desc:
        self.custom_acc_toggle.show_description(True)

    self._on_custom_acc_toggle(self.custom_acc_toggle.action_item.get_state())

  def _on_custom_acc_toggle(self, state):
    self.custom_acc_short_increment.set_visible(state)
    self.custom_acc_long_increment.set_visible(state)
    self.custom_acc_short_increment.action_item.set_enabled(self.custom_acc_toggle.action_item.enabled)
    self.custom_acc_long_increment.action_item.set_enabled(self.custom_acc_toggle.action_item.enabled)
