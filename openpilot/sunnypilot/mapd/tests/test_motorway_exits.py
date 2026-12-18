"""Inster Av plus: motorway exit list and matcher (sunnypilot/mapd/motorway_exits.py)."""
import json
import math
import struct
import zlib

import numpy as np

from openpilot.sunnypilot.mapd import motorway_exits as mx
from openpilot.sunnypilot.mapd.motorway_exits import MotorwayExits, WINDOW_M, MATCH_M, SIDE_LEFT, SIDE_RIGHT

LAT0, LON0 = 47.30, 9.55          # a point in the Rhine valley (synthetic list, not a real exit)
M_LAT = 1.0 / 111_195.0           # deg per m north (R = 6378137 m as in the module, close enough for these tolerances)


def m_lon(lat):
  return M_LAT / math.cos(math.radians(lat))


def write_list(path, exits):
  """exits: [(lat, lon of the exit node, driving bearing deg, side, approach length m)] -> list file in the build tool's format"""
  lat, lon, dist, brg, side = [], [], [], [], []
  for la, lo, b, s, length in exits:
    for k in range(int(length // 20) + 1):
      d = 20.0 * k
      lat.append(round((la - d * math.cos(math.radians(b)) * M_LAT) * 1e6))
      lon.append(round((lo - d * math.sin(math.radians(b)) * m_lon(la)) * 1e6))
      dist.append(int(d))
      brg.append(int(round(b * 10)) % 3600)
      side.append(s)
  h = json.dumps({"format": mx.FORMAT, "counts": {"samples": len(lat)}}).encode()
  raw = (b"IMX1" + struct.pack("<I", len(h)) + h + np.array(lat, "<i4").tobytes() + np.array(lon, "<i4").tobytes() +
         np.array(dist, "<u2").tobytes() + np.array(brg, "<u2").tobytes() + bytes(side))
  with open(path, "wb") as f:
    f.write(zlib.compress(raw))


def at(dist_before, lateral=0.0, bearing=0.0):
  """position dist_before m before the exit node (driving north), lateral m to the right"""
  return LAT0 - dist_before * M_LAT, LON0 + lateral * m_lon(LAT0), bearing


class TestMotorwayExits:
  def setup_method(self, method):
    import tempfile
    import os
    self.dir = tempfile.mkdtemp()
    self.path = os.path.join(self.dir, "x.bin")
    write_list(self.path, [(LAT0, LON0, 0.0, SIDE_RIGHT, 800.0)])
    self.mx = MotorwayExits(self.path)
    assert self.mx.ok

  def test_ahead_on_the_right_within_window(self):
    for d in (5.0, 100.0, 333.0, WINDOW_M - 5.0):
      left, right = self.mx.ahead(*at(d))
      assert left == -1.0
      assert abs(right - d) < 3.0, (d, right)

  def test_not_beyond_window_or_past_the_node(self):
    assert self.mx.ahead(*at(WINDOW_M + 30.0)) == (-1.0, -1.0)
    assert self.mx.ahead(*at(-30.0)) == (-1.0, -1.0)      # past the exit node

  def test_lane_offset_and_far_road(self):
    assert self.mx.ahead(*at(200.0, lateral=10.0))[1] > 0      # left lane of a motorway, ~10 m off the OSM line
    assert self.mx.ahead(*at(200.0, lateral=MATCH_M + 15.0)) == (-1.0, -1.0)   # a road 40 m beside it

  def test_heading(self):
    assert self.mx.ahead(*at(200.0, bearing=25.0))[1] > 0
    assert self.mx.ahead(*at(200.0, bearing=45.0)) == (-1.0, -1.0)
    assert self.mx.ahead(*at(200.0, bearing=180.0)) == (-1.0, -1.0)   # the other carriageway
    assert self.mx.ahead(*at(200.0, bearing=-20.0))[1] > 0              # bearings wrap

  def test_left_exit(self):
    write_list(self.path, [(LAT0, LON0, 0.0, SIDE_LEFT, 800.0)])
    m = MotorwayExits(self.path)
    left, right = m.ahead(*at(150.0))
    assert abs(left - 150.0) < 3.0 and right == -1.0

  def test_nearest_of_two_exits(self):
    write_list(self.path, [(LAT0, LON0, 0.0, SIDE_RIGHT, 800.0), (LAT0 - 300 * M_LAT, LON0, 0.0, SIDE_RIGHT, 800.0)])
    m = MotorwayExits(self.path)
    assert abs(m.ahead(*at(400.0))[1] - 100.0) < 3.0

  def test_missing_or_bad_file_no_exit(self):
    import os
    assert not MotorwayExits(os.path.join(self.dir, "none.bin")).ok
    with open(self.path, "wb") as f:
      f.write(b"garbage")
    m = MotorwayExits(self.path)
    assert not m.ok
    assert m.ahead(*at(100.0)) == (-1.0, -1.0)

  def test_bad_input_no_exit(self):
    assert self.mx.ahead(float("nan"), LON0, 0.0) == (-1.0, -1.0)
    assert self.mx.ahead(*at(100.0)[:2], float("nan")) == (-1.0, -1.0)

  def test_shipped_list(self):
    m = MotorwayExits()
    assert m.ok, "the list file in the tree is missing or unreadable"
    assert m.header["format"] == mx.FORMAT
    assert m.header["counts"]["exits"] > 1000
    assert set(np.unique(m.side)) <= {SIDE_LEFT, SIDE_RIGHT}
    assert m.dist.max() <= 800 and m.brg.max() < 360.0
