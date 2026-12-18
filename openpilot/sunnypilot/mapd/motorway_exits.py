"""
Motorway exits ahead (Inster "Av plus", owner 18 Dec 2026 00:09): from the offline exit list (public OSM data, built by inster-dev
tools/motorway_exits/build_list.py from an osm-roads release; list file motorway_exits/motorway_exits.bin), tell whether the car
drives on a motorway carriageway towards an exit, and on which side the exit leaves, within WINDOW_M of the exit node (the gore
where the motorway_link leaves). Used by mapd_manager (1 Hz) for liveMapDataSP; selfdrived then plays the road-edge lane-change
alert without its sound on that side (the alert stays on the display, the block stays in action).

Match: the nearest list sample within MATCH_M of the car's position whose driving direction is within MATCH_HEAD_DEG of the car's
heading; the distance to the exit = the sample's distance minus how far the car is past the sample along the line. A missing or
unreadable list, or no valid position / heading, gives no exit (the sound is played as today).
"""
import json
import math
import os
import struct
import zlib

import numpy as np

FORMAT = "inster-motorway-exits/1"
LIST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motorway_exits", "motorway_exits.bin")

WINDOW_M = 600.0        # m before the exit node in which the exit counts as "ahead"
MATCH_M = 25.0          # m from the car to the nearest list sample (samples every 20 m; lanes up to ~10 m off the OSM line)
MATCH_HEAD_DEG = 30.0   # deg between the car's heading and the line's driving direction
CELL_DEG = 0.002        # deg: grid of the lookup (~220 m north-south, ~150 m east-west here)
R_EARTH = 6378137.0

SIDE_LEFT = 1
SIDE_RIGHT = 2


class MotorwayExits:
  def __init__(self, path: str = LIST_PATH):
    self.ok = False
    self.header = {}
    try:
      self._load(path)
      self.ok = True
    except Exception:
      self.ok = False

  def _load(self, path: str) -> None:
    with open(path, "rb") as f:
      raw = zlib.decompress(f.read())
    if raw[:4] != b"IMX1":
      raise ValueError("not a motorway exit list")
    hl = struct.unpack("<I", raw[4:8])[0]
    self.header = json.loads(raw[8:8 + hl])
    if self.header.get("format") != FORMAT:
      raise ValueError("format")
    n = self.header["counts"]["samples"]
    o = 8 + hl
    lat = np.frombuffer(raw, "<i4", n, o) / 1e6
    o += 4 * n
    lon = np.frombuffer(raw, "<i4", n, o) / 1e6
    o += 4 * n
    self.dist = np.frombuffer(raw, "<u2", n, o).astype(np.float64)
    o += 2 * n
    self.brg = np.frombuffer(raw, "<u2", n, o).astype(np.float64) / 10.0
    o += 2 * n
    self.side = np.frombuffer(raw, "u1", n, o).copy()
    if o + n != len(raw):
      raise ValueError("length")
    key = self._key(lat, lon)
    order = np.argsort(key, kind="stable")
    self.key = key[order]
    self.lat, self.lon = lat[order], lon[order]
    self.dist, self.brg, self.side = self.dist[order], self.brg[order], self.side[order]

  @staticmethod
  def _key(lat, lon):
    return np.floor(np.asarray(lat) / CELL_DEG).astype(np.int64) * 1_000_000 + np.floor(np.asarray(lon) / CELL_DEG).astype(np.int64)

  def ahead(self, lat: float, lon: float, heading_deg: float) -> tuple[float, float]:
    """(distance to the next exit on the left, on the right) in m along the motorway, within [0, WINDOW_M]; -1 = none"""
    if not self.ok or not all(math.isfinite(x) for x in (lat, lon, heading_deg)):
      return -1.0, -1.0
    ci, cj = math.floor(lat / CELL_DEG), math.floor(lon / CELL_DEG)
    idx = []
    for i in (ci - 1, ci, ci + 1):
      lo_k = i * 1_000_000 + cj - 1
      a = np.searchsorted(self.key, lo_k, "left")
      b = np.searchsorted(self.key, lo_k + 2, "right")
      if b > a:
        idx.append(np.arange(a, b))
    if not idx:
      return -1.0, -1.0
    ix = np.concatenate(idx)
    k = math.cos(math.radians(lat))
    dn = np.radians(self.lat[ix] - lat) * R_EARTH            # sample relative to the car, north / east (m)
    de = np.radians(self.lon[ix] - lon) * R_EARTH * k
    rng = np.hypot(dn, de)
    dh = np.abs((self.brg[ix] - heading_deg + 180.0) % 360.0 - 180.0)
    ok = (rng <= MATCH_M) & (dh <= MATCH_HEAD_DEG)
    out = [-1.0, -1.0]
    if not ok.any():
      return out[0], out[1]
    br = np.radians(self.brg[ix])
    past = -(dn * np.cos(br) + de * np.sin(br))                # how far the car is past the sample along the line (m)
    togo = self.dist[ix] - past
    for s, slot in ((SIDE_LEFT, 0), (SIDE_RIGHT, 1)):
      m = ok & (self.side[ix] == s) & (togo >= 0.0) & (togo <= WINDOW_M)
      if m.any():
        # per exit the nearest sample gives the best distance; over exits the nearest exit counts
        out[slot] = float(np.min(togo[m]))
    return out[0], out[1]
