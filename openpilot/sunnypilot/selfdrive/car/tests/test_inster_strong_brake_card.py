"""
Car-message test of the Predictive strong-brake blend (owner 23 Dec 2026 14:58; opendbc sunnypilot/car/hyundai/longitudinal/controller.py,
strong_brake_weight): the real Hyundai Inster car interface (opendbc's recorded Inster fingerprint and CAN), Custom Longitudinal Tuning
= Predictive set as card sets it (setup_interfaces), carControl / carControlSP built as cereal messages and decoded from their bytes as
card's SubMaster hands them to CarInterface.apply. The SCC12 / SCC14 frames the car receives are decoded with the car's DBC:
- the sent command (SCC12 aReqValue) falls at the stock 5 m/s^3 once the command is at or below -2.5 m/s^2, and SCC14 JerkLowerLimit
  carries 5.0;
- a gentle braking request (down to -1.5 m/s^2) gives the same frames, byte for byte, as without the blend;
- the sent command never changes by more than 5 m/s^3 x 0.05 s per update (the tuning updates at 20 Hz, SCC12 goes at 50 Hz and
  repeats the value in between) and by no more than 5 m/s^3 x 0.1 s over five SCC12 frames.
Offline only; not validated on the car.
"""
import json
import lzma
import os
from unittest import mock

import numpy as np

from opendbc.can import CANParser
from opendbc.car import Bus
from opendbc.car.can_definitions import CanData
import opendbc.car.hyundai as hyundai_pkg
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, DBC
from opendbc.sunnypilot.car.hyundai.longitudinal import controller as long_ctl
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from openpilot.cereal import messaging
from openpilot.selfdrive.car.helpers import convert_carControlSP

SCC12, SCC14 = 0x421, 0x389


def inster_ci(tuning):
  with lzma.open(os.path.join(os.path.dirname(hyundai_pkg.__file__), "tests", "inster_carstate_can.json.xz"), "rt") as f:
    data = json.load(f)
  fingerprint = {bus: {} for bus in range(8)}
  for bus, msgs in data["fingerprint"].items():
    fingerprint[int(bus)] = {int(addr): size for addr, size in msgs.items()}
  cycles = [(t, [CanData(addr, bytes.fromhex(dat), bus) for addr, dat, bus in frames]) for t, frames in data["cycles"]]
  CP = CarInterface.get_params(CAR.HYUNDAI_INSTER, fingerprint, [], True, False, False)
  CP_SP = CarInterface.get_params_sp(CP, CAR.HYUNDAI_INSTER, fingerprint, [], True, False, False)
  setup_interfaces(CarInterface, CP, CP_SP, [{"HyundaiLongitudinalTuning": tuning}])
  assert CP.openpilotLongitudinalControl
  CI = CarInterface(CP, CP_SP)
  return CI, cycles


def run(tuning, commands):
  """One carControl per 10 ms (as controlsd), the recorded CAN cycles fed to update(); returns the SCC12 / SCC14 frames and their
  decoded values."""
  CI, cycles = inster_ci(tuning)
  parser = CANParser(DBC[CAR.HYUNDAI_INSTER][Bus.pt], [("SCC12", 0), ("SCC14", 0)], 0)
  frames, a_req, j_low = [], [], []
  n = len(cycles)
  for i, accel in enumerate(commands):
    t, cyc = cycles[i % n]
    CI.update([(t, cyc)])
    cc = messaging.new_message('carControl')
    cc.carControl.enabled = True
    cc.carControl.longActive = True
    cc.carControl.actuators.accel = float(accel)
    cc.carControl.actuators.longControlState = 'pid'
    cc_sp = messaging.new_message('carControlSP')
    CC = messaging.log_from_bytes(cc.to_bytes()).carControl
    CC_SP = convert_carControlSP(messaging.log_from_bytes(cc_sp.to_bytes()).carControlSP)
    now = int(1e9 + i * 1e7)
    _, can_sends = CI.apply(CC, CC_SP, now)
    sent = [(a, bytes(d), b) for a, d, b in can_sends if a in (SCC12, SCC14) and b == 0]
    frames.append(sent)
    if any(a == SCC12 for a, _, _ in sent):
      parser.update([(now, sent)])
      a_req.append(parser.vl["SCC12"]["aReqValue"])
      j_low.append(parser.vl["SCC14"]["JerkLowerLimit"])
  return frames, np.array(a_req), np.array(j_low)


def without_blend():
  return mock.patch.object(long_ctl, 'strong_brake_weight', lambda a: 0.0)


def hard_brake(n=400):
  return [0.0] * 50 + [max(-3.5, -6.0 * 0.01 * i) for i in range(n - 50)]


def gentle_brake(a_end, n=400):
  return [0.0] * 50 + [max(a_end, -1.0 * 0.01 * i) for i in range(n - 100)] + [a_end / 2] * 50


class TestInsterStrongBrakeCarMessages:
  def test_predictive_strong_brake_frames(self):
    _, a_new, j_new = run(2, hard_brake())
    with without_blend():
      _, a_old, j_old = run(2, hard_brake())
    assert len(a_new) > 50
    # SCC14 carries the stock lower jerk limit once the command is strong braking; before the blend it was the Predictive value
    assert np.max(j_new) == 5.0 and np.max(j_old) < 5.0
    # the sent command reaches -2.4 m/s^2 earlier than with Predictive today, and never brakes less
    assert np.argmax(a_new <= -2.4) < np.argmax(a_old <= -2.4)
    assert np.all(a_new <= a_old + 0.011)
    # no step: per 20 Hz update at most 5 m/s^3 x 0.05 s, over 0.1 s (five 50 Hz SCC12 frames, at most two updates) at most
    # 5 m/s^3 x 0.1 s; one DBC step (0.01) of rounding each
    assert np.max(np.abs(np.diff(a_new))) <= 0.25 + 0.011
    assert np.max(np.abs(a_new[5:] - a_new[:-5])) <= 0.5 + 0.011
    assert np.min(a_new) >= -3.5 - 0.011

  def test_predictive_gentle_brake_frames_identical(self):
    for a_end in (-0.5, -1.0, -1.5):
      f_new, _, _ = run(2, gentle_brake(a_end))
      with without_blend():
        f_old, _, _ = run(2, gentle_brake(a_end))
      assert f_new == f_old, a_end

  def test_dynamic_and_off_frames_identical(self):
    for tuning in (0, 1):
      f_new, _, _ = run(tuning, hard_brake())
      with without_blend():
        f_old, _, _ = run(tuning, hard_brake())
      assert f_new == f_old, tuning
