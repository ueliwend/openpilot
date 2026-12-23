"""
Pair test of push 18 (follow the driver's line, DriverLine) and push 21 (Keep Right off on marked roads, RoadGate), and the setting
KeepRightDriverLine (inster-dev task controller-tuning 2026-12-23-04; hazard log LAT-2 x LAT-4, results/2026-12-23_fable_review/w3-hazard-log).

What the code does, per road class (Blendful Right line, setting KeepRightMarkedRoadsOff on, a steady hand of 80 raw to the left after
the road has been driven for 30 s; this file states it and pins it):
- road with a centre line (both ego lines clear, 3.5 m lane): the gate closes (Keep Right's share fades to 0); the driver's line still
  moves the line Blendful steers to toward the hand. The gate does not gate it (it is added after the gate, one offset for every share).
- motorway (same lines, map hint): as above, the gate closes sooner (map hint); the driver's line acts.
- road without a centre line but with a line on both sides (edge lines / dashed cycle-lane lines, 4.8 m core lane): the gate stays open
  (Keep Right acts) and the driver's line acts too: the model reports both ego lines clearly.
- road with a right line only, or no lines at all: the gate stays open (Keep Right acts); the driver's line adopts nothing (it needs both
  ego lines) and an adopted line returns.
- Regular mode: no Keep Right; the driver's line acts wherever both ego lines are clear (the gate only scales Keep Right's share).
- Blendful Off: nothing (modeld does not consult the class).
- setting KeepRightDriverLine off: nothing is adopted in any class; an adopted line returns as at a blinker (no step in the
  correction or its rate).
Offline only; not validated on the car.
"""
import numpy as np
import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2 import blendful_right as br
from openpilot.sunnypilot.modeld_v2.blendful_right import MODE_REGULAR, MODE_RIGHT, BlendfulCorrection
from openpilot.sunnypilot.modeld_v2.tests.test_blendful_right import LAT_T, RightInputs, Scene

V = 15.0
T_ROAD, T_HOLD = 30.0, 30.0  # s: the road alone (the gate settles), then the hand
TQ = 80.0  # raw, > 0 = the driver steers left

ROADS = {
  # name: (Scene keywords, map hint, expected gate factor at the end, the driver's line adopts)
  'centre_line': (dict(width=3.5, pl=0.9, pr=0.9, edges=True), False, 0.0, True),
  'motorway': (dict(width=3.7, pl=0.9, pr=0.9, edges=True), True, 0.0, True),
  'edge_lines_only': (dict(width=4.8, pl=0.9, pr=0.9, edges=True, edge_half=2.9), False, 1.0, True),
  'right_line_only': (dict(width=3.4, pl=0.1, pr=0.9, edges=True, edge_half=2.0), False, 1.0, False),
  'no_lines': (dict(width=4.5, pl=0.05, pr=0.05, edges=True, edge_half=2.25), False, 1.0, False),
}


def seconds(s):
  return int(round(s / DT_MDL))


def drive(road, mode=MODE_RIGHT, torque=TQ, driver_line=True, driver_line_off_at=None, t_hold=T_HOLD):
  kw, maph, _, _ = ROADS[road]
  ctl = BlendfulCorrection()
  rows = []
  for k in range(seconds(T_ROAD + t_hold)):
    tq = torque if k >= seconds(T_ROAD) else 0.0
    dl = driver_line if driver_line_off_at is None else k < driver_line_off_at
    sc = Scene(v=V, **kw)
    p = RightInputs(driver_torque=tq, lat_active=True, road_gate=True, map_marked=maph, frame_dt=DT_MDL, driver_line=dl)
    ctl.update(sc.model_output(), sc.v, True, 0.0, LAT_T, mode, p)
    rows.append((ctl.c, ctl.k_drv, ctl.driver.delta, p.gate_factor))
  return np.array(rows)


@pytest.mark.parametrize('road', list(ROADS))
def test_what_the_pair_does_per_road_class(road, monkeypatch):
  _, _, gate_end, adopts = ROADS[road]
  on = drive(road)
  assert on[-1, 3] == pytest.approx(gate_end, abs=1e-9)  # the gate's state on this road class (1 = Keep Right acts)
  monkeypatch.setattr(br, 'DRIVER_LINE', False)
  base = drive(road)  # the same hand without the driver's line (Keep Right's own give-way to the hand, B3c, acts in both)
  if adopts:
    assert on[-1, 2] < -0.15 and on[-1, 1] < 0.0  # the line moved toward his hand (left), its share of k0
    assert on[-1, 0] < base[-1, 0]  # the delivered correction is further left than without the driver's line
  else:
    assert np.all(on[:, 2] == 0.0) and np.all(on[:, 1] == 0.0)  # nothing adopted
    assert np.array_equal(on[:, 0], base[:, 0])  # the correction is the one without the driver's line, bit for bit


@pytest.mark.parametrize('road', ['centre_line', 'motorway'])
def test_driver_line_acts_with_the_gate_closed(road):
  """the finding of the hazard log (LAT-2 x LAT-4): with the gate fully closed the driver's line still shifts the steered line"""
  on = drive(road)
  closed = on[:, 3] == 0.0
  assert closed[seconds(T_ROAD) - 1]  # closed before the hand starts
  assert np.all(closed[seconds(T_ROAD):])
  assert on[-1, 2] < -0.15


@pytest.mark.parametrize('road', list(ROADS))
def test_regular_mode_no_gate_dependence(road):
  _, _, _, adopts = ROADS[road]
  on = drive(road, mode=MODE_REGULAR)
  assert (on[-1, 2] < -0.15) == adopts


@pytest.mark.parametrize('road', list(ROADS))
def test_setting_off_adopts_nothing(road, monkeypatch):
  off = drive(road, driver_line=False)
  monkeypatch.setattr(br, 'DRIVER_LINE', False)  # the class not consulted at all: the car before push 18
  ref = drive(road)
  assert np.all(off[:, 2] == 0.0) and np.all(off[:, 1] == 0.0)
  assert np.array_equal(off[:, 0], ref[:, 0])  # the setting off = the car before push 18, bit for bit (Keep Right's own yield included)


def test_setting_off_mid_drive_releases_without_a_step():
  k_off = seconds(T_ROAD + 25.0)
  on = drive('centre_line', mode=MODE_REGULAR, driver_line_off_at=k_off, t_hold=T_HOLD + 60.0)  # he keeps holding: no new adoption
  assert on[k_off - 1, 2] < -0.15  # adopted before the switch
  assert on[-1, 2] == 0.0 and on[-1, 1] == 0.0
  c = on[:, 0]
  step = np.max(np.abs(np.diff(c[k_off - 2:])))
  vv = max(V, 1.0)
  assert step <= br.RELEASE / vv ** 2 * DT_MDL * (1 + 1e-9)  # within the final limiter's release rate: no step in the correction
  dc = np.diff(c) / DT_MDL
  assert np.max(np.abs(np.diff(dc[k_off - 5:]))) < 1e-4  # no step in its rate either (review R1 S2; as test_held_line_shifts...)


def test_default_setting_is_on_and_bit_identical():
  """RightInputs() keeps the driver's line on (the setting's default): the car as on push 21, bit for bit"""
  assert RightInputs().driver_line is True
  a = drive('centre_line')
  ctl = BlendfulCorrection()
  rows = []
  kw, maph, _, _ = ROADS['centre_line']
  for k in range(seconds(T_ROAD + T_HOLD)):
    tq = TQ if k >= seconds(T_ROAD) else 0.0
    sc = Scene(v=V, **kw)
    p = RightInputs(driver_torque=tq, lat_active=True, road_gate=True, map_marked=maph, frame_dt=DT_MDL)
    ctl.update(sc.model_output(), sc.v, True, 0.0, LAT_T, MODE_RIGHT, p)
    rows.append(ctl.c)
  assert np.array_equal(a[:, 0], np.array(rows))
