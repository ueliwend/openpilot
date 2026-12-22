"""
Roundabout slowdown (Inster option 1A): about 16 km/h at the give-way line of roundabouts of the built-in list, then a smooth
rise to about 20 km/h in the ring, held until the car leaves it, with the message "Roundabout: you give way" (shown, no sound).
Owner 18 Dec 16:09: braking starts later (about 2/3 of push 1's distance) and is a bit firmer.

The list (approach lines into every ring of the region, from OpenStreetMap; no motorway approaches; segments beside a
parallel road or motorway flagged) is built offline by inster-dev tools/roundabouts/build_list.py. This module matches
the car to an approach line with position and heading at each GPS fix (1 Hz on the Inster), advances the distance by
wheel speed between fixes, and hands a target to the known-distance braking rule (known_distance_brake.py).
Design: inster-dev results/2026-12-16_long_pkg1_roundabout/DESIGN.md §4-5. Offline only; not validated on the car.
"""
import json
import math
import os
import re
import struct
import sys
import time
import zlib
from array import array

import numpy as np

from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.controls.lib.known_distance_brake import Target, KdSource, required_decel_fade, required_decel, \
  A_COMF, SNAP

LIST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "mapd", "roundabouts", "roundabouts.bin")
LIST_FORMAT = "inster-roundabouts/2"


def encode_list(header: dict, lines: list) -> bytes:
  """the list file (format 2, as inster-dev tools/roundabouts/build_list.py writes it): header with "rings"; lines =
  [(ring, class, [(lat_e6, lon_e6), ...], flags string)]; used by the tests"""
  h = dict(header, format=LIST_FORMAT, entries=[[r, c, len(p), 0] for r, c, p, _ in lines])
  hb = json.dumps(h, separators=(",", ":"), sort_keys=True).encode()
  lat = array("i", (q[0] for _, _, p, _ in lines for q in p))
  lon = array("i", (q[1] for _, _, p, _ in lines for q in p))
  if sys.byteorder != "little":
    lat.byteswap()
    lon.byteswap()
  flags = bytes(int(f[k]) if k < len(f) else 0 for _, _, p, f in lines for k in range(len(p)))
  return zlib.compress(b"IRB2" + struct.pack("<I", len(hb)) + hb + lat.tobytes() + lon.tobytes() + flags)

# --- parameters (reasons: DESIGN.md §4) ---
V_LINE = 16.0 * CV.KPH_TO_MS   # at the give-way line (owner 18 Dec 16:09: "lower the end speed to about 16"; was 20)
V_RING = 20.0 * CV.KPH_TO_MS   # in the ring (owner 18 Dec 16:09: "increase in the roundabout back up to around 20")
V_ROUNDABOUT = V_LINE          # the speed the approach brakes to
L_RISE = 25.0           # m past the line over which the ring target rises V_LINE -> V_RING (smootherstep in distance: C2)
RB_A_PLAN = 0.85        # m/s^2: braking starts when this much is needed (push 1: 0.5; owner 18 Dec 16:09: start at about 2/3 of
                        # push 1's distance, firmer; inster-dev results/2026-12-18_roundabout_tuning)
RB_J_IN = 1.0           # m/s^3: onset (push 1: 0.8)
RB_J_FIN = 0.6          # m/s^3: planned fade to zero at the line (push 1: 0.5)
D_HOLD = 60.0           # m: within this distance of the line a car at or below V_LINE is held there (the later start left a
                        # model that had slowed the car early free to accelerate it into the ring: bench, results/2026-12-18_roundabout_tuning)
VDOP_MAX = 3.0          # fix gate: the modem's VDOP (gpsLocation.verticalAccuracy; qcomgpsd fills no horizontalAccuracy, it is
                        # always 0.0). Above 3: 94 % of the bad fixes with hasFix, ~1 % of the good moving fixes (inster-dev
                        # results/2026-12-17_roundabout_false_slowdowns §5)
POS_AGE_MAX = 1.5       # s: a fix published longer ago than this = position too old
GPS_FIX_LATENCY = 0.635 # s: the fix's position is this much older than its publication (qcomgpsd on the Inster, median of 141
                        # drives, same report §2); the planner's age counts only from the publication, so both are added
V_MIN_HEADING = 3.0     # m/s: below this the GPS bearing is not used
LAT_TOL = 8.0           # m: lateral distance to the approach line for a new match
LAT_HYST = 4.0          # m: extra once matched
HEAD_TOL = 30.0         # deg: heading vs line direction for a new match
HEAD_LOST = 45.0        # deg: heading off by more than this (at speed) = off the line
N_CONFIRM = 2           # consecutive matching fixes before a target is given (1 Hz: about 1 s)
N_LOST = 2              # consecutive fixes off the line = turned off before the ring (also ends a gas override)
AMBIG_LAT = 3.0         # m: lines of two different rings this close in lateral error = ambiguous, no new match
V_MAX_MATCH = 115.0 * CV.KPH_TO_MS   # no new match above this (above the 100 km/h trunk limit + offset; DESIGN §4)
JUMP_TOL = 15.0         # m: a fix this far off the expected position = jump
JUMP_GAP = 60.0         # m: after this much driving without an accepted fix the chord test is not used (bends)
N_JUMP_ACCEPT = 3       # consecutive "jumped" fixes that agree with each other are accepted as the new position
D_STEP = 5.0            # m: largest correction of the along-line distance per fix
K_CORR = 0.5            # share of the fix's distance error corrected per fix
ODO_MAX = 200.0         # m: an active slowdown is carried by wheel speed at most this far without a usable fix
RING_MARGIN = 12.0      # m: inside ring radius + this = still in the ring
RING_EXTRA = 30.0       # m: ring hold ends at the latest after circumference + this (odometry)
T_MSG = 8.0             # s: the message comes at the latest this long before the line (or when braking starts)
# gas = pause, not end (owner 18 Dec, missed roundabout e9 16:32 and f4 608 m: inster-dev results/2026-12-22_roundabout_gas_rearm).
# While the gas is pressed the slowdown pauses (no target; the match and the distance are kept up). At the release it goes on for
# the same roundabout if the line is still ahead and the braking rule, starting now, would not be late: its own late test (the
# constant deceleration to V_LINE over the distance left after the actuator delay and the S-shaped ramp-in to the normal cap from
# the car's acceleration at the release) stays within A_RESUME_MAX, below the late threshold A_COMF; a press begun inside the
# braking phase or within D_HOLD of the line resumes only if released more than D_HOLD before the line (else: the driver decides).
# Bench (inster-dev results/2026-12-22_roundabout_gas_rearm): this test resumes 740 of 1973 presses with one late-cap braking (1.31
# m/s^2); the fade need without delay and ramp at 1.0 resumed 807 with 55 (up to 1.5).
A_RESUME_MAX = 1.0      # m/s^2: largest late-test need at the release for the slowdown to go on (late = above A_COMF)
T_RESUME_DELAY = 0.5    # s: actuator delay counted in that test (the braking rule uses CarParams.longitudinalActuatorDelay)
CELL_DEG = 0.01         # grid of the spatial index
R_EARTH = 6378137.0
# loading the list (owner 18 Dec: it must not stop the planner): in slices inside the planner loop, no thread (plannerd runs
# SCHED_FIFO on one core: a thread it starts inherits that and held the loop for the whole ~6 s load on the car)
LOAD_BUDGET = 0.005     # s of slices per planner cycle (at least one slice)
LOAD_BLOCK_PTS = 1024   # points per slice of the geometry
LOAD_INFLATE_IN = 65536  # compressed bytes per slice of the decompression
LOAD_JSON_ITEMS = 1000  # elements of the header's lists per slice

_JSON = json.JSONDecoder()
_WS = re.compile(r"[ \t\n\r]*")


def _parse_object(s: str, out: dict):
  """generator: the JSON object in s into the dict out, the elements of its top-level lists in slices of LOAD_JSON_ITEMS
  (json's own decoder for every key, value and element: the same result as json.loads, which takes the header in one go)"""
  ws = _WS.match
  i = ws(s, 0).end()
  if s[i:i + 1] != "{":
    raise ValueError("header")
  i = ws(s, i + 1).end()
  if s[i:i + 1] == "}":
    i += 1
  else:
    while True:
      key, i = _JSON.raw_decode(s, i)
      if not isinstance(key, str):
        raise ValueError("header")
      i = ws(s, i).end()
      if s[i:i + 1] != ":":
        raise ValueError("header")
      i = ws(s, i + 1).end()
      if s[i:i + 1] == "[":
        val = []
        i = ws(s, i + 1).end()
        if s[i:i + 1] == "]":
          i += 1
        else:
          while True:
            v, i = _JSON.raw_decode(s, i)
            val.append(v)
            if len(val) % LOAD_JSON_ITEMS == 0:
              yield
            i = ws(s, i).end()
            c = s[i:i + 1]
            if c == ",":
              i = ws(s, i + 1).end()
            elif c == "]":
              i += 1
              break
            else:
              raise ValueError("header")
      else:
        val, i = _JSON.raw_decode(s, i)
      out[key] = val
      i = ws(s, i).end()
      c = s[i:i + 1]
      if c == ",":
        i = ws(s, i + 1).end()
      elif c == "}":
        i += 1
        break
      else:
        raise ValueError("header")
  if ws(s, i).end() != len(s):
    raise ValueError("header")


class RbState:
  off = 0
  idle = 1
  approach = 2
  ring = 3
  overridden = 4
  unavailable = 5
  confirming = 6
  paused = 7         # gas pressed during the approach: no target until the release decides (published only, see state_out)


class RbEnd:
  none = 0
  ringLeft = 1
  turnedOff = 2
  gas = 3
  positionLost = 4
  jump = 5
  fastRoadNear = 6   # not used since review round 2 (flag 2 only blocks new matches)
  disabled = 7
  gasNoResume = 8    # released too near the line or too fast for the normal braking (A_RESUME_MAX, D_HOLD): the driver decides


def fix_usable(gps, gps_age: float) -> bool:
  """a fix is used only with hasFix, VDOP <= VDOP_MAX and published at most POS_AGE_MAX ago"""
  return bool(gps.hasFix) and gps.verticalAccuracy <= VDOP_MAX and gps_age <= POS_AGE_MAX


def position_age(gps_age: float) -> float:
  """how old the fix's position is: the planner's age since publication plus the fix latency before it"""
  return gps_age + GPS_FIX_LATENCY


def _xy(lat0, lon0, lat, lon):
  """metres east / north of (lat0, lon0)"""
  k = math.cos(math.radians(lat0))
  return R_EARTH * math.radians(lon - lon0) * k, R_EARTH * math.radians(lat - lat0)


def _angle_diff(a, b):
  return abs((a - b + 180.0) % 360.0 - 180.0)


class RoundaboutList:
  """Compact storage (flat arrays): points lat / lon, distance to the ring node per point, owning line per point,
  neighbour flag per segment; per line: first point, ring, class; per ring: centre, radius; grid cell -> segment starts.
  The planner loads it in slices (load_step, a few ms per cycle; no thread); load() builds it at once (tests, tools).
  `loaded` becomes True only when everything is built; the result is the same as the former one-piece loop (same arithmetic,
  same order: inster-dev results/2026-12-22_roundabout_gas_rearm, equivalence check on the shipped list)."""
  def __init__(self, path: str = LIST_PATH, load: bool = True):
    self.path = path
    self.loaded = False
    self.failed = False
    self.version = ""
    self.n_entries = 0
    self._steps = None
    if load:
      self.load()

  def load(self) -> None:
    """the whole list at once"""
    while self.load_step(math.inf):
      pass

  def load_step(self, budget_s: float = LOAD_BUDGET) -> bool:
    """slices of the load for about budget_s (at least one slice) -> True while it is not finished (loaded or failed)"""
    if self.loaded or self.failed:
      return False
    if self._steps is None:
      self._steps = self._load_steps()
    t_end = time.monotonic() + budget_s
    for _ in self._steps:
      if time.monotonic() >= t_end:
        return True
    self._steps = None
    return False

  def _load_steps(self):
    """generator: one slice of the load per step. Any error (also memory) leaves the list not loaded and `failed` (the rule
    stays unavailable for this plannerd run); it never reaches the planner loop."""
    try:
      yield from self._build()
    except Exception:
      self.failed = True

  def _build(self):
    with open(self.path, "rb") as f:
      comp = f.read()
    yield
    z = zlib.decompressobj()
    raw = bytearray()
    for o in range(0, len(comp), LOAD_INFLATE_IN):
      raw += z.decompress(comp[o:o + LOAD_INFLATE_IN])
      yield
    raw += z.flush()
    if not z.eof:
      raise ValueError("truncated")
    del comp
    if raw[:4] != b"IRB2":
      raise ValueError("format")
    hlen = struct.unpack("<I", raw[4:8])[0]
    header = {}
    yield from _parse_object(bytes(raw[8:8 + hlen]).decode(), header)
    if header.get("format") != LIST_FORMAT:
      raise ValueError("format")
    entries = header["entries"]
    n = sum(e[2] for e in entries)
    o = 8 + hlen
    flag = raw[o + 8 * n:o + 9 * n]
    if len(flag) != n:
      raise ValueError("length")
    lat_i = np.frombuffer(raw, dtype="<i4", count=n, offset=o)
    lon_i = np.frombuffer(raw, dtype="<i4", count=n, offset=o + 4 * n)
    src = header.get("source", {})
    version = "%s %s" % (src.get("release", "?"), str(src.get("roads_dat_sha256", ""))[:12])
    rings = header["rings"]
    yield
    ring_lat = array("d", (r[0] / 1e6 for r in rings))
    yield
    ring_lon = array("d", (r[1] / 1e6 for r in rings))
    yield
    ring_r = array("f", (r[2] / 10.0 for r in rings))
    yield
    lat, lon, rem, owner = array("d"), array("d"), array("f"), array("i")
    first, ring_of, cls_of = array("i"), array("i"), []
    classes = {}
    grid = {}
    ne = len(entries)
    e0 = i0 = 0
    while e0 < ne:
      # one block of whole lines, about LOAD_BLOCK_PTS points
      e1, p1, starts = e0, i0, []
      while e1 < ne and (e1 == e0 or p1 - i0 < LOAD_BLOCK_PTS):
        ring, cls, npts, _junctions = entries[e1]
        first.append(p1)
        ring_of.append(ring)
        cls_of.append(classes.setdefault(cls, cls))
        starts.append(p1)
        p1 += npts
        e1 += 1
      starts.append(p1)
      la, lo, re, ow = self._block(lat_i, lon_i, grid, e0, starts)
      lat.frombytes(la.tobytes())
      lon.frombytes(lo.tobytes())
      rem.frombytes(re.tobytes())
      owner.frombytes(ow.tobytes())
      e0, i0 = e1, p1
      yield
    first.append(i0)
    if i0 != n:
      raise ValueError("length")
    self.version = version
    self.ring_lat, self.ring_lon, self.ring_r = ring_lat, ring_lon, ring_r
    self.lat, self.lon, self.rem, self.owner, self.flag = lat, lon, rem, owner, bytes(flag)
    self.first, self.ring_of, self.cls_of, self.grid = first, ring_of, cls_of, grid
    self.n_entries = len(ring_of)
    self.loaded = True

  @staticmethod
  def _block(lat_i, lon_i, grid, e0, starts):
    """lines e0.. with first points starts[:-1] (starts[-1] = end) -> the block's lat, lon (degrees), distance to the ring node
    along the line (summed from the line's end, in that order, stored as float32) and owning line per point; adds the grid
    cells each segment touches. Same arithmetic as math.radians / math.cos / math.hypot per point (bit for bit on the shipped
    list, see the class docstring)."""
    p0, p1 = starts[0], starts[-1]
    lat, lon = lat_i[p0:p1] / 1e6, lon_i[p0:p1] / 1e6
    npts = np.diff(np.asarray(starts))
    owner = np.repeat(np.arange(e0, e0 + len(npts), dtype=np.int32), npts)
    rem = np.zeros(p1 - p0, dtype=np.float32)
    # segments g -> g + 1 inside a line (not from a line's last point); g relative to p0
    is_seg = np.ones(p1 - p0, dtype=bool)
    is_seg[np.asarray(starts[1:]) - 1 - p0] = False
    g = np.flatnonzero(is_seg)
    la, lo, la1, lo1 = lat[g], lon[g], lat[g + 1], lon[g + 1]
    k = np.cos(np.radians(la))
    seg = np.hypot(R_EARTH * np.radians(lo1 - lo) * k, R_EARTH * np.radians(la1 - la))
    # distance to the line's end, accumulated from the end backwards (the former loop's order); the last point keeps 0
    pos = 0
    for a, b in zip(starts[:-1], starts[1:], strict=True):
      m = b - a - 1
      if m > 0:
        rem[a - p0:b - 1 - p0] = np.cumsum(seg[pos:pos + m][::-1])[::-1]
      pos += m
    # grid cells: rows / columns of the segment's box (+- 0.0002 deg lat, 0.0003 deg lon); per cell the segment starts in the
    # former loop's order (lines ascending, inside a line from its end backwards)
    lmin, lmax = np.minimum(la, la1), np.maximum(la, la1)
    omin, omax = np.minimum(lo, lo1), np.maximum(lo, lo1)
    ia, ib = np.floor((lmin - 0.0002) / CELL_DEG).astype(np.int64), np.floor((lmax + 0.0002) / CELL_DEG).astype(np.int64)
    ja, jb = np.floor((omin - 0.0003) / CELL_DEG).astype(np.int64), np.floor((omax + 0.0003) / CELL_DEG).astype(np.int64)
    nj = jb - ja + 1
    cnt = (ib - ia + 1) * nj
    rep = np.repeat(np.arange(len(g)), cnt)
    q = np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ci = ia[rep] + q // nj[rep]
    cj = ja[rep] + q % nj[rep]
    gg = g + p0                                       # global segment start
    rank = (owner[g].astype(np.int64) << 32) - gg     # processing rank: its line, then from the line's end backwards
    order = np.lexsort((rank[rep], cj, ci))
    ci, cj, gv = ci[order], cj[order], gg[rep[order]].astype(np.int32)
    cut = np.flatnonzero((np.diff(ci) != 0) | (np.diff(cj) != 0)) + 1
    bounds = np.concatenate(([0], cut, [len(gv)]))
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
      key = (int(ci[a]), int(cj[a]))
      cell = grid.get(key)
      if cell is None:
        cell = grid[key] = array("i")
      cell.frombytes(gv[a:b].tobytes())
    return lat, lon, rem, owner

  def ring(self, ri):
    return self.ring_lat[ri], self.ring_lon[ri], self.ring_r[ri]

  def candidates(self, lat, lon, bearing_deg, lat_tol, head_tol, only=None):
    """approach-line segments near the position (heading checked when bearing_deg is not None):
    -> [(lateral m, heading diff deg, entry, distance to the ring node m, flag of the segment)], best per entry"""
    best = {}
    for g in self.grid.get((math.floor(lat / CELL_DEG), math.floor(lon / CELL_DEG)), ()):
      ei = self.owner[g]
      if only is not None and ei != only:
        continue
      if g + 1 >= self.first[ei + 1]:
        continue
      ax, ay = _xy(lat, lon, self.lat[g], self.lon[g])
      bx, by = _xy(lat, lon, self.lat[g + 1], self.lon[g + 1])
      sx, sy = bx - ax, by - ay
      seg = math.hypot(sx, sy)
      if seg < 0.1:
        continue
      t = max(0.0, min(1.0, -(ax * sx + ay * sy) / (seg * seg)))
      lat_err = math.hypot(ax + t * sx, ay + t * sy)
      if lat_err > lat_tol:
        continue
      hd = 0.0 if bearing_deg is None else _angle_diff(math.degrees(math.atan2(sx, sy)), bearing_deg)
      if hd > head_tol:
        continue
      dist = self.rem[g + 1] + seg * (1.0 - t)
      if ei not in best or lat_err < best[ei][0]:
        best[ei] = (lat_err, hd, ei, dist, self.flag[g])
    return sorted(best.values())


class RoundaboutSlowdown:
  def __init__(self, dt: float, rb_list: RoundaboutList | None = None):
    self.dt = dt
    self.list = rb_list if rb_list is not None else RoundaboutList(load=False)   # loaded by the planner when needed
    self.state = RbState.unavailable
    self.enabled = False
    self.last_fix = None       # (lat, lon, odometer m) of the last accepted fix
    self.jump_ref = None       # (lat, lon, odometer m) of the last rejected fix
    self.odo = 0.0             # odometer (wheel speed), m
    self.jump_n = 0
    self.event = False         # message "Roundabout: you give way" this cycle
    self.event_ended = False   # message "Roundabout slowdown ended" this cycle
    self.end_reason = RbEnd.none
    self.gps_accuracy = 0.0
    self.gps_age = 0.0
    self.jump = False
    self.ambiguous = False
    self.flag = 0
    self.d_fix = 0.0
    self.gas_now = False       # the gas pedal (or openpilot's override) this cycle
    self._reset_match()

  def _reset_match(self):
    self.entry = -1
    self.ring = -1
    self.distance = 0.0
    self.lateral = 0.0
    self.heading_err = 0.0
    self.confirm_n = 0
    self.lost_n = 0
    self.odo_no_fix = 0.0
    self.ring_odo = 0.0
    self.ring_v0 = V_LINE      # where the ring's rise starts: the speed at the line, within V_LINE .. V_RING
    self.announced = False
    self.braking = False
    self.paused = False        # the gas is pressed: the slowdown pauses (published as state paused)
    self.pause_in_braking = False  # the current press began inside the braking phase or within D_HOLD of the line
    self.pauses = 0            # presses that paused this roundabout's slowdown
    self.release_need = 0.0    # m/s^2: the late-test need at the last release (A_RESUME_MAX decides)

  @property
  def state_out(self) -> int:
    """the published state: paused while the gas holds the slowdown, else the state"""
    return RbState.paused if self.paused else self.state

  def _end(self, reason, state=RbState.idle):
    if self.announced and reason in (RbEnd.positionLost, RbEnd.jump):
      self.event_ended = True
    self.end_reason = reason
    self._reset_match()
    self.state = state

  @property
  def line_class(self) -> str:
    return self.list.cls_of[self.entry] if self.entry >= 0 else ""

  @property
  def ring_radius(self) -> float:
    return float(self.list.ring_r[self.ring]) if self.ring >= 0 else 0.0

  def notify_braking(self, braking: bool, v_ego: float) -> None:
    """called by the planner after the braking rule ran. The message is given once per roundabout, when the approach is
    confirmed and the rule starts braking for it, or at the latest T_MSG before the line (DESIGN §5)."""
    if self.state != RbState.approach or self.gas_now:
      return                        # no message while the driver holds the gas (it would not slow the car)
    self.braking = self.braking or braking
    if not self.announced and (braking or self.distance <= max(v_ego, V_ROUNDABOUT) * T_MSG):
      self.announced = True
      self.event = True

  def update(self, enabled: bool, engaged: bool, gps, new_fix: bool, gps_age: float, v_ego: float,
             gas_override: bool, a_ego: float = 0.0) -> Target | None:
    """-> the roundabout target for the braking rule, or None"""
    self.event = self.event_ended = self.jump = self.ambiguous = False
    self.gas_now = bool(gas_override)
    self.enabled = enabled
    self.gps_age = float(gps_age)
    self.gps_accuracy = float(gps.verticalAccuracy)   # logged as gpsAccuracy: the VDOP the gate uses
    step = max(0.0, v_ego) * self.dt
    self.odo += step
    if not self.list.loaded:
      self.state = RbState.unavailable
      return None
    if not (enabled and engaged):
      if self.state not in (RbState.off, RbState.idle, RbState.unavailable):
        self._end(RbEnd.disabled, RbState.off)
      self.state = RbState.off
      self.last_fix = None          # a new chain of fixes starts at the next engagement (no chord over a gap)
      self.jump_ref, self.jump_n = None, 0
      return None
    if self.state in (RbState.off, RbState.unavailable):
      self.state = RbState.idle

    # odometry between fixes
    if self.state in (RbState.confirming, RbState.approach, RbState.ring, RbState.overridden):
      self.distance -= step
      self.odo_no_fix += step

    # gas = pause, not end (A_RESUME_MAX above). While pressed: no target (the planner runs no braking rule then either); the
    # match and the distance are kept up as without the gas. At the release the slowdown goes on for this roundabout, from the
    # speed and acceleration at that moment (the braking rule starts from the plan: no step), unless the line is passed, the
    # braking then needed exceeds A_RESUME_MAX, or the press began inside the braking phase / within D_HOLD of the line and is
    # released within D_HOLD of it: then the driver has decided, ended for this roundabout (no message). In the ring a press ends
    # it for that ring at once (as before). A press held from before the match counts the same (it pauses from the match on).
    if gas_override and self.state == RbState.ring:
      self._override(RbEnd.gas)
    elif gas_override and self.state in (RbState.confirming, RbState.approach) and not self.paused:
      self.paused = True
      self.pauses = min(self.pauses + 1, 255)
      self.pause_in_braking = self.braking or self.distance <= D_HOLD or self._braking_due(v_ego)
    elif not gas_override and self.paused:
      self.paused = False
      self.release_need = self._need(v_ego, a_ego)
      if self.distance <= 0.0 or self.release_need > A_RESUME_MAX or (self.pause_in_braking and self.distance <= D_HOLD):
        self._override(RbEnd.gasNoResume)

    fix = self._accept_fix(gps, new_fix, gps_age, v_ego)
    if fix is not None:
      self.odo_no_fix = 0.0
    elif self.state in (RbState.approach, RbState.ring) and self.odo_no_fix > ODO_MAX:
      self._end(RbEnd.positionLost)
      return None
    elif self.state == RbState.confirming and self.odo_no_fix > ODO_MAX:
      self._reset_match()
      self.state = RbState.idle

    if self.state == RbState.overridden:
      radius = self.ring_radius
      if fix is not None:
        c = self._match(fix, LAT_TOL + LAT_HYST, HEAD_LOST)
        self.lost_n = 0 if c is not None else self.lost_n + 1
        if self.lost_n >= N_LOST or self.distance < -(2 * math.pi * radius + RING_EXTRA):
          self._reset_match()       # off the line on two fixes (turned off, or in / past the ring), or the ring is passed
          self.state = RbState.idle
      elif self.distance < -(2 * math.pi * radius + RING_EXTRA) or self.odo_no_fix > ODO_MAX:
        self._reset_match()
        self.state = RbState.idle
      return None

    if self.state == RbState.ring:
      return self._ring(fix, v_ego)

    if fix is not None:
      if self.state in (RbState.approach, RbState.confirming):
        c = self._match(fix, LAT_TOL + LAT_HYST, HEAD_LOST)
        if c is None:
          self.lost_n += 1
          if self.lost_n >= N_LOST or self.state == RbState.confirming:
            self._end(RbEnd.turnedOff)
            return None
        else:
          self.lost_n = 0
          self._correct(c, gps_age, v_ego)
          if self.state == RbState.confirming:
            self.confirm_n += 1
            if self.confirm_n >= N_CONFIRM:
              self.state = RbState.approach
      else:
        c = self._new_match(fix, v_ego)
        if c is not None:
          self.entry = c[2]
          self.ring = self.list.ring_of[c[2]]
          self.confirm_n = 1
          self.state = RbState.confirming
          self._correct(c, gps_age, v_ego, first=True)
          if self.confirm_n >= N_CONFIRM:
            self.state = RbState.approach

    if self.state != RbState.approach:
      return None
    if self.paused:
      if self.distance <= 0.0:
        self._override(RbEnd.gas)   # at the line with the gas pressed: ended for this ring (as before)
      return None
    if self.distance <= 0.0:
      self.state = RbState.ring
      self.ring_v0 = min(max(v_ego, V_LINE), V_RING)   # a car arriving faster is not braked back to 16 in the ring (review S2)
      return self._ring_target(v_ego)
    return Target(V_LINE, self.distance, KdSource.roundabout, key=("rb", self.entry), a_plan=RB_A_PLAN, j_in=RB_J_IN,
                  j_fin=RB_J_FIN, d_hold=D_HOLD)

  # --- helpers ---
  def _override(self, reason):
    """the driver's gas has ended the slowdown for this roundabout (sticky until the car leaves the line or passes the ring)"""
    self.end_reason = reason
    self.state = RbState.overridden
    self.paused = False
    self.lost_n = 0

  def _need(self, v_ego: float, a_ego: float) -> float:
    """the braking rule's late test if it started now: constant deceleration from v_ego to V_LINE at the line over the distance
    left after the actuator delay and the S-shaped ramp-in to A_COMF from the car's acceleration (known_distance_brake.evaluate)"""
    if self.distance <= 0.0 or v_ego <= V_LINE:
      return 0.0
    ramp = (A_COMF + max(0.0, a_ego)) / RB_J_IN + RB_J_IN / SNAP
    return required_decel(v_ego, V_LINE, self.distance - v_ego * T_RESUME_DELAY - v_ego * ramp / 2.0)

  def _braking_due(self, v_ego: float) -> bool:
    """the slowdown would brake now: RB_A_PLAN (where the rule starts) or more is needed to reach V_LINE at the ring node
    (the rule's S-shaped need, without its delay and ramp-in terms)"""
    if self.distance <= 0.0:
      return True
    return v_ego > V_LINE and required_decel_fade(v_ego, V_LINE, self.distance, RB_J_FIN) >= RB_A_PLAN

  def _is_jump(self, gps, gps_age, v_ego) -> bool:
    if self.state in (RbState.confirming, RbState.approach) and self.entry >= 0:
      # along the matched line: the fix's distance against the one carried by wheel speed
      c = self.list.candidates(gps.latitude, gps.longitude, None, LAT_TOL + LAT_HYST, 360.0, only=self.entry)
      if c:
        return abs(c[0][3] - max(0.0, v_ego) * position_age(gps_age) - self.distance) > JUMP_TOL
    if self.last_fix is None or self.odo - self.last_fix[2] > JUMP_GAP:
      return False                  # no reference, or too much driving since (a bend makes chord and arc differ)
    dx, dy = _xy(self.last_fix[0], self.last_fix[1], gps.latitude, gps.longitude)
    return abs(math.hypot(dx, dy) - (self.odo - self.last_fix[2])) > JUMP_TOL

  def _accept_fix(self, gps, new_fix, gps_age, v_ego):
    """-> (lat, lon, bearing or None) of a new usable fix, else None; single jumps are rejected"""
    if not new_fix:
      return None
    if not fix_usable(gps, gps_age):
      return None
    if self._is_jump(gps, gps_age, v_ego):
      self.jump = True
      consistent = False
      if self.jump_ref is not None and self.odo - self.jump_ref[2] <= JUMP_GAP:
        dx, dy = _xy(self.jump_ref[0], self.jump_ref[1], gps.latitude, gps.longitude)
        consistent = abs(math.hypot(dx, dy) - (self.odo - self.jump_ref[2])) <= JUMP_TOL
      self.jump_n = self.jump_n + 1 if consistent else 1
      self.jump_ref = (gps.latitude, gps.longitude, self.odo)
      if self.jump_n < N_JUMP_ACCEPT:
        return None
      # the new position is consistent over several fixes: accept it and restart the match on it
      if self.state in (RbState.approach, RbState.ring):
        self._end(RbEnd.jump)
      elif self.state != RbState.overridden:
        self._reset_match()
        self.state = RbState.idle
    self.jump_n, self.jump_ref = 0, None
    self.last_fix = (gps.latitude, gps.longitude, self.odo)
    bearing = gps.bearingDeg if v_ego >= V_MIN_HEADING else None
    return gps.latitude, gps.longitude, bearing

  def _match(self, fix, lat_tol, head_tol):
    """the current entry's segment near the fix (lateral and, at speed, heading), or None"""
    cands = self.list.candidates(fix[0], fix[1], fix[2], lat_tol, head_tol, only=self.entry)
    return cands[0] if cands else None

  def _new_match(self, fix, v_ego):
    if fix[2] is None or v_ego > V_MAX_MATCH:
      return None
    cands = self.list.candidates(fix[0], fix[1], fix[2], LAT_TOL, HEAD_TOL)
    if not cands:
      return None
    best = cands[0]
    for c in cands[1:]:
      if self.list.ring_of[c[2]] != self.list.ring_of[best[2]] and c[0] - best[0] < AMBIG_LAT:
        self.ambiguous = True
        return None   # two roundabouts: no new match until the lines part
    self.flag = best[4]
    if best[4] != 0:
      return None     # beside a parallel road (1) or a motorway / trunk (2): no new match here
    return best

  def _correct(self, c, gps_age, v_ego, first=False):
    self.lateral, self.heading_err, self.flag = c[0], c[1], c[4]
    self.d_fix = c[3] - max(0.0, v_ego) * position_age(gps_age)   # the car has moved on since the fix was taken
    if first:
      self.distance = self.d_fix
    else:
      err = self.d_fix - self.distance
      self.distance += max(-D_STEP, min(D_STEP, K_CORR * err))

  def ring_speed(self, s: float, v0: float = V_LINE) -> tuple[float, float]:
    """-> (target speed, its slope per metre) s metres past the line: v0 (the speed at the line, V_LINE .. V_RING), then a
    smootherstep rise to V_RING over L_RISE"""
    x = min(max(s / L_RISE, 0.0), 1.0)
    return v0 + (V_RING - v0) * x * x * x * (10.0 + x * (6.0 * x - 15.0)), \
      (V_RING - v0) / L_RISE * 30.0 * x * x * (1.0 - x) * (1.0 - x)

  def _ring_target(self, v_ego: float) -> Target:
    """the ring: the target speed rises with the distance driven past the line (known only here, in the ring state); its
    feed-forward is that rise at the car's speed, so the speed follows it without lag (a lead or the model's lower request
    still wins: the rule is one candidate of the planner's min())"""
    v_t, dv_ds = self.ring_speed(max(0.0, -self.distance), self.ring_v0)
    return Target(v_t, 0.0, KdSource.roundabout, key=("rb", self.entry), hold=True, a_ff=dv_ds * max(0.0, v_ego))

  def _ring(self, fix, v_ego):
    lat, lon, radius = self.list.ring(self.ring)
    self.ring_odo = -self.distance
    if fix is not None:
      x, y = _xy(lat, lon, fix[0], fix[1])
      if math.hypot(x, y) > radius + RING_MARGIN:
        self._end(RbEnd.ringLeft)
        return None
    if self.ring_odo > 2 * math.pi * radius + RING_EXTRA:
      self._end(RbEnd.ringLeft)
      return None
    return self._ring_target(v_ego)
