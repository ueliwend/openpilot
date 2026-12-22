"""Roundabout slowdown (Inster option 1A): matching with position and heading at 1 Hz fixes, odometry between fixes,
conditions, ring hold, messages; closed loop with the braking rule. Synthetic map near (0, 0); no real positions.
Offline only; not validated on the car."""
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.selfdrive.controls.lib.known_distance_brake import KnownDistanceBrake, J_LATE, J_OUT, A_COMF, SNAP, \
  A_HOLD_MAX
from openpilot.sunnypilot.selfdrive.controls.lib.roundabout import RoundaboutList, RoundaboutSlowdown, RbState, RbEnd, \
  V_ROUNDABOUT, ODO_MAX, GPS_FIX_LATENCY, VDOP_MAX, encode_list, V_LINE, V_RING, L_RISE, RB_J_IN, A_RESUME_MAX

DT = 0.05
FIX_EVERY = 20         # 1 Hz fixes at 20 Hz planner cycles
M = 1.0 / 111319.49    # degrees per metre at the equator (synthetic map)
RADIUS = 12.0
EPS = 1e-6


def make_list(tmp_path, extra_ring=False, flags=None):
  # ring centre (0, 0), approach from the south along lon 0, 800 m long, ending at the ring edge
  south = [[round(-(RADIUS + s) * M * 1e6), 0] for s in range(800, -1, -25)]
  f = flags if flags is not None else "0" * len(south)
  rings = [[0, 0, int(RADIUS * 10)]]
  lines = [(0, "primary", south, f)]
  if extra_ring:   # a second ring whose approach line runs on the same geometry (one road forking towards two rings)
    rings.append([0, round(900 * M * 1e6), int(RADIUS * 10)])
    lines.append((1, "primary", [list(q) for q in south], f))
  p = tmp_path / "rb.bin"
  p.write_bytes(encode_list({"source": {"release": "synthetic", "roads_dat_sha256": "0" * 64}, "rings": rings}, lines))
  return RoundaboutList(str(p))


def fix(north_m, east_m=0.0, bearing=0.0, acc=1.1, has_fix=True):
  # acc = VDOP (verticalAccuracy, the gate's field); horizontalAccuracy is never filled on the device (0.0)
  return SimpleNamespace(latitude=north_m * M, longitude=east_m * M, bearingDeg=bearing, verticalAccuracy=acc,
                         horizontalAccuracy=0.0, hasFix=has_fix)


class Drive:
  """the car drives north on lon 0 (or a given east offset / heading); 1 Hz fixes with a latency; optional braking rule"""
  def __init__(self, rb, north, v, latency=0.3, with_rule=False):
    self.rb, self.n, self.v, self.latency = rb, north, v, latency
    self.k = 0
    self.kd = KnownDistanceBrake(0.5, DT) if with_rule else None
    self.buf = [0.0] * 10
    self.a_prev = 0.0
    self.trace = []
    self.pending = None

  def run(self, seconds, east=0.0, bearing=0.0, gas=False, enabled=True, acc=1.1, has_fix=True, jump=0.0, braking=None):
    start = len(self.trace)
    for _ in range(int(round(seconds / DT))):
      new = self.k % FIX_EVERY == 0
      if new:
        # the fix shows where the car was `latency` (publication) + GPS_FIX_LATENCY (fix to publication) seconds ago
        g = fix(self.n - self.v * (self.latency + GPS_FIX_LATENCY) + jump, east, bearing, acc, has_fix)
        self.last = g
      g = self.last
      tgt = self.rb.update(enabled, True, g, new, self.latency + (self.k % FIX_EVERY) * DT, self.v, gas)
      a = 0.0
      if self.kd is not None:
        self.kd.update([tgt] if tgt else [], self.v, self.a_prev, 0.0, not gas)   # as the planner: no rule while the gas is pressed
        a = min(0.0, self.kd.a_out) if self.kd.has_candidate else 0.0
        self.rb.notify_braking(self.kd.has_candidate and self.kd.a_out < 0.0, self.v)
      else:
        self.rb.notify_braking(bool(braking) and tgt is not None and not tgt.hold, self.v)
      self.buf.append(a)
      self.v = max(0.0, self.v + self.buf.pop(0) * DT)
      self.a_prev = a
      self.n += self.v * DT
      self.trace.append((self.n, self.v, tgt, self.rb.event, self.rb.event_ended, a, self.rb.state, self.rb.ambiguous))
      self.k += 1
    return self.trace[start:]


def test_list_loads(tmp_path):
  lst = make_list(tmp_path)
  assert lst.loaded and lst.n_entries == 1 and lst.version.startswith("synthetic")
  missing = RoundaboutList(str(tmp_path / "missing.bin"))
  assert not missing.loaded and missing.failed
  lazy = RoundaboutList(str(tmp_path / "rb.bin"), load=False)
  assert not lazy.loaded
  lazy.load()
  assert lazy.loaded


def test_match_needs_two_fixes_and_distance_is_age_corrected(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -500.0, 14.0)
  tr = d.run(0.95)
  assert all(x[2] is None for x in tr)
  tr = d.run(1.1)
  n, v, tgt = tr[-1][0], tr[-1][1], tr[-1][2]
  assert tgt is not None and rb.state == RbState.approach
  assert tgt.d == pytest.approx(-n - RADIUS, abs=2.0)        # odometry + age correction keep the distance right
  assert tgt.v == pytest.approx(V_ROUNDABOUT)


def test_heading_and_lateral_reject(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  tr = Drive(rb, -500.0, 14.0).run(4.0, bearing=180.0)       # driving away from the ring on the same road
  assert all(x[2] is None for x in tr)
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  tr = Drive(rb, -500.0, 14.0).run(4.0, east=20.0)           # parallel road 20 m away
  assert all(x[2] is None for x in tr)


def test_parallel_road_and_motorway_flags(tmp_path):
  n = len(range(800, -1, -25))
  # flag 1 (parallel road near) on the far half: no new match there; flag 2 (motorway beside) on the far half: no target
  rb = RoundaboutSlowdown(DT, make_list(tmp_path, flags="1" * (n // 2) + "0" * (n - n // 2)))
  tr = Drive(rb, -790.0, 14.0).run(6.0)
  assert all(x[2] is None for x in tr) and rb.state == RbState.idle
  rb = RoundaboutSlowdown(DT, make_list(tmp_path, flags="2" * n))
  tr = Drive(rb, -500.0, 14.0).run(4.0)
  assert all(x[2] is None for x in tr)


def test_old_or_unsure_position_gives_nothing(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -500.0, 14.0, latency=2.0)
  tr = d.run(4.0)
  assert all(x[2] is None and not x[3] for x in tr)
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  tr = Drive(rb, -500.0, 14.0).run(4.0, acc=VDOP_MAX + 0.5)   # VDOP above the gate
  assert all(x[2] is None and not x[3] for x in tr)


def test_vdop_gate_and_dead_horizontal_accuracy(tmp_path):
  """the gate reads VDOP (verticalAccuracy); horizontalAccuracy (always 0.0 on the device) plays no part"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -500.0, 14.0)
  d.run(2.5, acc=VDOP_MAX)                                     # at the limit: used
  assert rb.state == RbState.approach
  d.run(4.0, acc=500.0)                                        # the modem's clip value: no fix used, carried by wheel speed
  assert rb.state == RbState.approach and rb.odo_no_fix > 50.0
  assert rb.gps_accuracy == 500.0


def test_fix_latency_is_counted_once(tmp_path):
  """the fix's position is GPS_FIX_LATENCY + the publication age old: the distance at a fix is right at speed"""
  for v in (8.0, 14.0, 22.0):
    rb = RoundaboutSlowdown(DT, make_list(tmp_path))
    d = Drive(rb, -600.0, v, latency=0.05)
    tr = d.run(2.05)                                           # the second fix confirms the match
    assert rb.state == RbState.approach
    assert rb.d_fix == pytest.approx(-tr[-1][0] - RADIUS, abs=1.5), v   # line is 25 m polyline: small chord error only


def test_too_fast_gives_nothing(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  tr = Drive(rb, -790.0, 33.0).run(3.0)
  assert all(x[2] is None for x in tr)


def test_message_once_when_braking_starts(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -600.0, 14.0)
  tr = d.run(20.0, braking=False)
  assert not any(x[3] for x in tr if -x[0] - RADIUS > 14.0 * 8.0 + 15)   # not long before
  tr = d.run(20.0, braking=True)
  assert sum(1 for x in d.trace if x[3]) == 1


def test_message_on_slow_approach_without_braking(tmp_path):
  """behind a slow lead (below 20 km/h) no braking is needed: the message still comes, at the latest T_MSG before the line"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -200.0, 4.0)
  d.run(48.0, braking=False)
  ev = [x for x in d.trace if x[3]]
  assert len(ev) == 1 and -ev[0][0] - RADIUS > 0.0


def test_gas_pauses_and_the_release_resumes(tmp_path):
  """gas = pause, not end (owner 18 Dec; missed roundabout e9 16:32, f4 608 m): far out a press pauses the slowdown (no target,
  published state paused) and the release resumes it for the same roundabout"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -600.0, 14.0)
  d.run(2.5)
  assert rb.state == RbState.approach
  tr = d.run(2.0, gas=True)
  assert rb.paused and rb.state_out == RbState.paused and all(x[2] is None for x in tr[1:])
  d_paused = rb.distance
  tr = d.run(0.5, gas=False)
  assert not rb.paused and rb.state_out == RbState.approach and all(x[2] is not None for x in tr)
  assert rb.pauses == 1 and rb.release_need < 0.5 and rb.end_reason == RbEnd.none
  assert tr[-1][2].d == pytest.approx(d_paused - 14.0 * 0.5, abs=2.0)   # the distance was kept up during the pause


def test_gas_pause_keeps_tracking_turn_off(tmp_path):
  """while paused the match is still checked: turning off ends it as without the gas"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -600.0, 14.0)
  d.run(2.5)
  d.run(1.0, gas=True)
  tr = d.run(3.0, gas=True, bearing=90.0)         # turned off: heading off the line on two fixes
  assert rb.state == RbState.idle and rb.end_reason == RbEnd.turnedOff and not rb.paused
  assert all(x[2] is None for x in tr)


def test_missed_roundabout_e9_case_resumes_and_brakes(tmp_path):
  """e9 16:32 (results/2026-12-20_missed_roundabout): pressed 324 m before the ring at 23.8 km/h for 8.6 s, released at 249 m at
  36.5 km/h, then about 50 km/h toward the ring. Before: overridden for good. Now: resumed, braking to 16 km/h at the line"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -(324.0 + RADIUS + 30.0), 23.8 / 3.6, with_rule=True)
  d.run(30.0 / d.v)                                 # matched, 324 m out
  assert rb.state == RbState.approach
  for _ in range(int(8.6 / DT)):                    # the driver accelerates 23.8 -> 36.5 km/h with the gas
    d.v += (36.5 - 23.8) / 3.6 / 8.6 * DT
    d.run(DT, gas=True)
  assert rb.paused
  tr = []
  while -d.n - RADIUS > 0.0:
    if d.v < 50.0 / 3.6 and all(x[5] == 0.0 for x in d.trace[-5:]):
      d.v = min(50.0 / 3.6, d.v + 1.0 * DT)        # after the release the car picks up toward 50 km/h until the rule brakes
    tr += d.run(DT)
  assert rb.pauses == 1 and rb.end_reason == RbEnd.none
  assert d.v * 3.6 == pytest.approx(16.0, abs=2.0)  # at the line
  assert min(x[5] for x in tr) >= -A_COMF - EPS     # within the normal cap


def test_gas_held_from_before_the_match_pauses(tmp_path):
  """replay 17 Dec 2026: the driver held the gas (openpilot engaged) when the roundabout was matched; after the release the
  slowdown must come. A later press pauses again and the release resumes again (no longer sticky)"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -600.0, 14.0, with_rule=True)
  d.run(4.0, gas=True)                            # matched while the gas is held: paused
  assert rb.state == RbState.approach and rb.paused
  tr = d.run(5.0, gas=False)                      # released: the target is there and the rule brakes
  assert rb.state_out == RbState.approach and all(x[2] is not None for x in tr[-20:])
  while not any(x[5] < 0.0 for x in d.trace):    # on until the rule brakes (about 110 m out at 14 m/s)
    d.run(0.5, gas=False)
  tr = d.run(0.2, gas=True)                       # a new press in the braking phase, far from the line: paused
  assert rb.paused and tr[-1][2] is None
  assert -d.n - RADIUS > 60.0
  tr = d.run(1.0, gas=False)                      # released more than D_HOLD before the line, small need: resumes
  assert rb.state_out == RbState.approach and all(x[2] is not None for x in tr) and rb.pauses == 2


def test_gas_held_through_the_braking_point_ends_at_the_release(tmp_path):
  """a press held through the point where braking would begin and released when only firmer braking than A_RESUME_MAX would
  reach the line speed: the driver has decided, ended for this roundabout (no message, no braking after the release)"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -400.0, 14.0, with_rule=True)
  d.run(22.0, gas=True)                           # 308 m driven: about 80 m left at 14 m/s
  assert rb.paused and not any(x[3] for x in d.trace)
  tr = d.run(5.0, gas=False)
  assert rb.state == RbState.overridden and rb.end_reason == RbEnd.gasNoResume and rb.release_need > A_RESUME_MAX
  assert all(x[2] is None and x[5] == 0.0 and not x[3] and not x[4] for x in tr)


def test_press_in_the_braking_phase_released_near_the_line_ends(tmp_path):
  """a press that begins while the rule brakes and is released within D_HOLD of the line ends it even with a small need (the
  driver chose the speed near the line); released farther out it resumes (previous test)"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -150.0, 6.0, with_rule=True)
  d.run((150.0 - 75.0) / 6.0)                      # 75 m before the line, slow approach
  rb.braking = True                                # the rule has been braking for this roundabout (as notify_braking sets it)
  d.run(0.2, gas=True)
  assert rb.paused and rb.pause_in_braking
  d.run((75.0 - 40.0) / 6.0, gas=True)            # released 40 m before the line at 6 m/s: need is small
  tr = d.run(1.0, gas=False)
  assert rb.state == RbState.overridden and rb.end_reason == RbEnd.gasNoResume and rb.release_need <= A_RESUME_MAX
  assert all(x[2] is None for x in tr)


def test_gas_held_into_the_ring_overrides(tmp_path):
  """slow approach (below 20 km/h, braking never due): a press held into the ring ends it there, no braking in the ring"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -150.0, 5.0, with_rule=True)
  tr = d.run(30.0, gas=True)                      # 150 m: into the ring
  assert RbState.ring not in [x[6] for x in tr]   # never in the ring state while the gas is held: overridden at the node
  assert RbState.overridden in [x[6] for x in tr] and rb.end_reason == RbEnd.gas
  tr = d.run(5.0, gas=False)                      # released in the ring: no target, no braking
  assert all(x[2] is None and x[5] == 0.0 for x in tr)
  assert not any(x[3] for x in d.trace)


def test_gas_in_the_ring_ends_it(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -120.0, 5.5)
  d.run(25.0)
  assert rb.state == RbState.ring
  tr = d.run(0.5, gas=True)
  assert rb.state == RbState.overridden and rb.end_reason == RbEnd.gas
  tr = d.run(3.0, gas=False)                      # no target again in this ring (idle once two fixes are off the approach line)
  assert all(x[2] is None for x in tr) and rb.state in (RbState.overridden, RbState.idle)


def test_no_message_while_the_gas_is_held_and_none_repeated(tmp_path):
  """slow approach: the 8 s message waits until the held press is released (then it comes once); a later pause and release
  give no second message"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -150.0, 5.0)
  tr = d.run(20.0, gas=True)                      # 100 m: inside the 8 s message range
  assert rb.state == RbState.approach and not any(x[3] for x in tr)
  tr = d.run(1.0, gas=False)
  assert sum(1 for x in tr if x[3]) == 1
  d.run(0.5, gas=True)
  tr = d.run(1.0, gas=False)
  assert not any(x[3] for x in tr) and sum(1 for x in d.trace if x[3]) == 1


def test_gas_held_from_before_the_engagement_pauses(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -500.0, 14.0)
  d.run(1.0, gas=True, enabled=False)             # driving with the gas, openpilot off
  d.run(3.0, gas=True)                            # engaged with the gas still pressed: matched, paused
  assert rb.state == RbState.approach and rb.paused
  tr = d.run(2.0, gas=False)
  assert rb.state_out == RbState.approach and tr[-1][2] is not None


def test_release_test_counts_delay_and_ramp_from_the_cars_acceleration(tmp_path):
  """the release decides with the braking rule's own late test: the same speed and distance resume when the car is not
  accelerating and end when it still accelerates hard (its ramp-in to braking takes that much more distance)"""
  for a_ego, resumed in ((0.0, True), (2.0, False)):
    rb = RoundaboutSlowdown(DT, make_list(tmp_path))
    d = Drive(rb, -(115.0 + RADIUS + 42.0), 14.0)
    d.run(3.0)                                      # matched, about 115 m left
    d.run(0.1, gas=True)
    assert rb.paused and 105.0 < rb.distance < 125.0
    rb.update(True, True, d.last, False, 0.3, 14.0, False, a_ego)
    assert (rb.state_out == RbState.approach) == resumed, (a_ego, rb.release_need)
    assert resumed or (rb.state == RbState.overridden and rb.end_reason == RbEnd.gasNoResume)


def test_resume_starts_from_the_plan_without_a_step(tmp_path):
  """at the release the braking rule starts from the planner's last output and continues its jerk (C2): no step in the
  acceleration and the jerk changes at most SNAP per second"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -400.0, 14.0, with_rule=True)
  d.run(3.0)
  d.run(13.0, gas=True)                           # 182 m driven: ~200 m left, need ~0.5 (< A_RESUME_MAX)
  tr = d.run(12.0, gas=False)
  assert rb.state_out == RbState.approach and rb.release_need <= A_RESUME_MAX
  a = [0.0] + [x[5] for x in tr]
  j = [(a2 - a1) / DT for a1, a2 in zip(a, a[1:], strict=False)]
  assert any(x < 0.0 for x in a)
  assert max(abs(x) for x in j) <= 1.5 + EPS
  assert max(abs(j2 - j1) for j1, j2 in zip(j, j[1:], strict=False)) <= SNAP * DT + 1e-3


# --- loading the list in slices (no thread) ---
def _reference_load(path):
  """the car base's one-piece loop (roundabout.py of openpilot e15eb5897a, RoundaboutList.load), for the equivalence test"""
  import json
  import math
  import struct
  import zlib
  from array import array
  from openpilot.sunnypilot.selfdrive.controls.lib.roundabout import _xy, CELL_DEG
  raw = zlib.decompress(open(path, "rb").read())
  hlen = struct.unpack("<I", raw[4:8])[0]
  header = json.loads(raw[8:8 + hlen])
  n = sum(e[2] for e in header["entries"])
  o = 8 + hlen
  lat_i, lon_i = array("i"), array("i")
  lat_i.frombytes(raw[o:o + 4 * n])
  lon_i.frombytes(raw[o + 4 * n:o + 8 * n])
  lat = array("d", (x / 1e6 for x in lat_i))
  lon = array("d", (x / 1e6 for x in lon_i))
  rem, owner = array("f", bytes(4 * n)), array("i", bytes(4 * n))
  first, grid, i0 = array("i"), {}, 0
  for ei, (_ring, _cls, npts, _j) in enumerate(header["entries"]):
    first.append(i0)
    acc = 0.0
    owner[i0 + npts - 1] = ei
    for k in range(npts - 2, -1, -1):
      g = i0 + k
      owner[g] = ei
      x, y = _xy(lat[g], lon[g], lat[g + 1], lon[g + 1])
      acc += math.hypot(x, y)
      rem[g] = acc
      la0, la1 = (lat[g], lat[g + 1]) if lat[g] <= lat[g + 1] else (lat[g + 1], lat[g])
      lo0, lo1 = (lon[g], lon[g + 1]) if lon[g] <= lon[g + 1] else (lon[g + 1], lon[g])
      for i in range(math.floor((la0 - 0.0002) / CELL_DEG), math.floor((la1 + 0.0002) / CELL_DEG) + 1):
        for j in range(math.floor((lo0 - 0.0003) / CELL_DEG), math.floor((lo1 + 0.0003) / CELL_DEG) + 1):
          grid.setdefault((i, j), array("i")).append(g)
    i0 += npts
  first.append(i0)
  return lat, lon, rem, owner, first, grid


def _random_list(tmp_path, n_lines=300, seed=1):
  import random
  rnd = random.Random(seed)
  rings, lines = [], []
  for r in range(n_lines // 3):
    lat0, lon0 = rnd.uniform(46.0, 47.5), rnd.uniform(6.0, 10.0)
    rings.append([round(lat0 * 1e6), round(lon0 * 1e6), rnd.randint(80, 400)])
    for _ in range(3):
      pts, la, lo = [], lat0 + rnd.uniform(-0.02, 0.02), lon0 + rnd.uniform(-0.02, 0.02)
      for _k in range(rnd.randint(1, 60)):
        pts.append([round(la * 1e6), round(lo * 1e6)])
        la, lo = la + rnd.uniform(-0.004, 0.004), lo + rnd.uniform(-0.004, 0.004)
      lines.append((r, rnd.choice(["primary", "secondary", "tertiary"]), pts, "".join(rnd.choice("0012") for _ in pts)))
  p = tmp_path / "rand.bin"
  p.write_bytes(encode_list({"source": {"release": "random", "roads_dat_sha256": "1" * 64}, "rings": rings}, lines))
  return str(p)


def test_sliced_load_equals_the_one_piece_loop(tmp_path):
  """same arrays, bit for bit, and the same grid (cells and the order of segments in each) as the former loop"""
  path = _random_list(tmp_path)
  lst = RoundaboutList(path)
  lat, lon, rem, owner, first, grid = _reference_load(path)
  assert lst.loaded and not lst.failed
  for a, b in ((lst.lat, lat), (lst.lon, lon), (lst.rem, rem), (lst.owner, owner), (lst.first, first)):
    assert a.typecode == b.typecode and a.tobytes() == b.tobytes()
  assert set(lst.grid) == set(grid) and all(lst.grid[k].tobytes() == grid[k].tobytes() for k in grid)


def test_load_in_slices_until_done(tmp_path, monkeypatch):
  """load_step with no budget does one slice per call; the list is usable only when all slices are done"""
  import openpilot.sunnypilot.selfdrive.controls.lib.roundabout as rbm
  monkeypatch.setattr(rbm, "LOAD_BLOCK_PTS", 64)
  monkeypatch.setattr(rbm, "LOAD_JSON_ITEMS", 20)
  path = _random_list(tmp_path)
  lst = RoundaboutList(path, load=False)
  calls = 0
  while lst.load_step(0.0):
    calls += 1
    assert not lst.loaded
  assert lst.loaded and calls > 20
  ref = RoundaboutList(path)
  assert lst.rem.tobytes() == ref.rem.tobytes() and set(lst.grid) == set(ref.grid)
  assert not lst.load_step(0.0)                    # nothing more to do


def test_load_failures_leave_it_unavailable_without_raising(tmp_path):
  good = open(_random_list(tmp_path), "rb").read()
  for name, data in (("trunc.bin", good[:len(good) // 2]), ("garbage.bin", b"not a list"),
                     ("header.bin", zlib_bad_header())):
    p = tmp_path / name
    p.write_bytes(data)
    lst = RoundaboutList(str(p), load=False)
    while lst.load_step(0.0):
      pass
    assert lst.failed and not lst.loaded
    rb = RoundaboutSlowdown(DT, lst)
    assert rb.update(True, True, fix(-500.0), True, 0.2, 14.0, False) is None and rb.state == RbState.unavailable


def zlib_bad_header():
  import json
  import struct
  import zlib
  hb = json.dumps({"format": "inster-roundabouts/2", "rings": [], "entries": [[0, "primary", 5, 0]]}).encode()[:-3]
  return zlib.compress(b"IRB2" + struct.pack("<I", len(hb)) + hb + bytes(45))


def test_header_parsed_in_slices_equals_json(tmp_path):
  import json
  from openpilot.sunnypilot.selfdrive.controls.lib.roundabout import _parse_object
  for s in ('{"a": [1, [2, "x"], {"k": [3]}], "b" : {"c": [ ]}, "e": [], "f": "g", "h": 1.5e3, "i": [ true , null ]}',
            '{}', ' { "x" : [ [1,2] , [3,4] ] } '):
    out = {}
    for _ in _parse_object(s, out):
      pass
    assert out == json.loads(s)
  for bad in ('{"a": [1, 2}', '{"a" 1}', '[1]', '{"a": 1} x', '{"a": [1,]}'):
    with pytest.raises(ValueError):
      for _ in _parse_object(bad, {}):
        pass


def test_single_jump_rejected_consistent_jump_ends_with_message(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -500.0, 14.0)
  d.run(20.0, braking=True)
  assert rb.state == RbState.approach and rb.announced
  tr = d.run(1.0, jump=80.0)        # one jumped fix: rejected, the slowdown goes on
  assert rb.state == RbState.approach and all(x[2] is not None for x in tr) and not any(x[4] for x in tr)
  tr = d.run(3.0, jump=80.0)        # the jump persists: accepted, the slowdown ends with "Roundabout slowdown ended"
  assert any(x[4] for x in tr) and rb.end_reason in (RbEnd.jump, RbEnd.none)


def test_odometry_without_fix_then_ended_message(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -700.0, 14.0)
  d.run(20.0, braking=True)
  assert rb.state == RbState.approach and rb.announced
  tr = d.run(5.0, has_fix=False, braking=True)                 # tunnel: carried by wheel speed
  assert all(x[2] is not None for x in tr)
  tr = d.run((ODO_MAX + 20) / 14.0, has_fix=False, braking=True)
  assert tr[-1][2] is None and any(x[4] for x in tr)
  ended = [x for x in tr if x[4]]
  assert len(ended) == 1


def test_ring_hold_and_exit(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -120.0, 5.5)
  d.run(25.0)
  assert rb.state == RbState.ring
  # leave at the first exit: from the ring node drive east, fixes at 1 Hz consistent with the wheel speed
  rb.last_fix = None
  east, held, left = 0.0, [], None
  for k in range(int(12 / DT)):
    new = k % FIX_EVERY == 0
    tgt = rb.update(True, True, fix(-RADIUS + 2.0, east, 90.0), new, 0.1, 6.0, False)
    held.append(tgt is not None and tgt.hold)
    if tgt is None and left is None:
      left = east
    east += 6.0 * DT
  assert held[0] and left is not None and RADIUS < left <= 2 * RADIUS + 12.0 + 6.0 + 1.0
  assert rb.state == RbState.idle and rb.end_reason == RbEnd.ringLeft


def test_turn_off_before_releases_without_message(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -400.0, 12.0)
  d.run(3.0)
  assert rb.state == RbState.approach
  tr = d.run(2.5, bearing=90.0, east=25.0)                   # turned right into a side road
  assert tr[-1][2] is None and rb.state == RbState.idle and rb.end_reason == RbEnd.turnedOff
  assert not any(x[4] for x in tr)


def test_slow_queue_keeps_the_match(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -300.0, 12.0)
  d.run(3.0)
  d.v = 1.0                                                   # queue at the entry: heading not trusted
  tr = d.run(6.0, bearing=170.0)
  assert all(x[2] is not None for x in tr) and rb.state == RbState.approach


def any_ambiguous(rb, tr):
  return any(x[7] for x in tr)


def test_ambiguous_lines_give_nothing(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path, extra_ring=True))
  tr = Drive(rb, -500.0, 14.0).run(4.0)
  assert all(x[2] is None for x in tr) and any_ambiguous(rb, tr)


def test_disabled_setting(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  tr = Drive(rb, -500.0, 14.0).run(4.0, enabled=False)
  assert all(x[2] is None for x in tr) and rb.state == RbState.off


@pytest.mark.parametrize("v_kph,latency", [(50, 0.3), (60, 0.6), (80, 0.3), (40, 1.0)])
def test_closed_loop_1hz_fixes_smooth_and_on_target(tmp_path, v_kph, latency):
  """1 Hz fixes with latency, distance carried by wheel speed: no saw-tooth (jerk within the limits), no late flips,
  about 16 km/h at the line, ring held; C2: the jerk changes at most SNAP per second"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -812.0 + 2.0, v_kph / 3.6, latency=latency, with_rule=True)
  tr = d.run(90.0)
  a = [x[5] for x in tr]
  j = [(b - c) / DT for c, b in zip(a, a[1:])]
  assert min(j) >= -J_LATE - EPS and max(j) <= J_OUT + EPS
  assert min(j) >= -RB_J_IN - EPS                              # never late here
  # no step in jerk (C2) while the rule's braking is applied (the harness's min() with 0 makes a kink where it crosses 0)
  assert max(abs(j[i + 1] - j[i]) for i in range(len(j) - 1) if max(a[i:i + 3]) < 0.0) <= SNAP * DT + 1e-3
  assert min(a) >= -A_COMF - EPS
  v_line = next(x[1] for x in tr if -x[0] - RADIUS <= 0.0) * 3.6
  assert 14.0 <= v_line <= 18.0, v_line
  assert sum(1 for x in tr if x[3]) == 1                      # one message


def test_gas_pause_survives_one_off_line_fix(tmp_path):
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  d = Drive(rb, -500.0, 14.0)
  d.run(2.5)
  d.run(0.2, gas=True)
  assert rb.paused
  d.run(1.0, east=14.0, gas=True)    # one fix 14 m to the side (position noise)
  tr = d.run(3.0, gas=True)
  assert rb.paused and rb.state == RbState.approach and all(x[2] is None for x in tr)
  tr = d.run(1.0)
  assert rb.state_out == RbState.approach and tr[-1][2] is not None


def test_no_false_jump_after_gap_on_a_bend(tmp_path):
  """after a long stretch without fixes the chord differs from the wheel-speed distance: not a jump"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  rb.update(True, True, fix(-5000.0, 0.0, 90.0), True, 0.1, 14.0, False)
  for _ in range(int(15 / DT)):                       # 210 m driven without a fix (bend: chord much shorter)
    rb.update(True, True, fix(-5000.0, 0.0, 90.0, has_fix=False), False, 0.1, 14.0, False)
  rb.update(True, True, fix(-5000.0, 100.0, 90.0), True, 0.1, 14.0, False)
  assert not rb.jump


def test_flag2_blocks_only_new_matches(tmp_path):
  n = len(range(800, -1, -25))
  flags = "0" * (n - 6) + "2" * 6                     # a motorway ramp beside the last ~150 m
  rb = RoundaboutSlowdown(DT, make_list(tmp_path, flags=flags))
  d = Drive(rb, -600.0, 14.0)
  tr = d.run(35.0, braking=True)
  assert rb.state in (RbState.approach, RbState.ring) or any(x[6] == RbState.ring for x in tr)
  assert not any(x[4] for x in tr)                    # no "slowdown ended" before the ring


def test_ring_speed_rises_c2_from_line_to_ring_speed(tmp_path):
  """owner 18 Dec 16:09: about 16 km/h at the line, then back up to about 20 in the ring: a smootherstep in distance (C2)"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  assert rb.ring_speed(0.0) == (pytest.approx(V_LINE), 0.0) and rb.ring_speed(-5.0)[0] == pytest.approx(V_LINE)
  assert rb.ring_speed(L_RISE)[0] == pytest.approx(V_RING) and rb.ring_speed(2 * L_RISE) == (pytest.approx(V_RING), 0.0)
  s = [L_RISE * k / 1000 for k in range(1001)]
  v = [rb.ring_speed(x)[0] for x in s]
  g = [rb.ring_speed(x)[1] for x in s]
  assert all(b >= a for a, b in zip(v, v[1:]))
  assert max(g) == pytest.approx(1.875 * (V_RING - V_LINE) / L_RISE, rel=1e-3)
  assert g[0] == 0.0 and g[-1] == pytest.approx(0.0, abs=1e-9)    # slope 0 at both ends: no step in acceleration


def test_ring_rise_closed_loop_c2_and_a_lower_request_wins(tmp_path):
  """in the ring the rule lets the car rise from 16 to about 20 km/h without a step in acceleration or jerk; the planner's
  other candidates (a lead, the model) still win where they are lower"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  kd = KnownDistanceBrake(0.5, DT)
  rb.ring, rb.entry = 0, 0
  for others in (1.0, 0.1):
    kd.reset()
    v, s, a_prev, buf, out = V_LINE, 0.0, 0.0, [0.0] * 10, []
    for _ in range(int(12.0 / DT)):
      rb.distance = -s
      tgt = rb._ring_target(v)
      kd.update([tgt], v, a_prev, others, True)
      a = min(others, kd.a_out) if kd.has_candidate else others
      out.append((s, v, a))
      buf.append(a)
      v = max(0.0, v + buf.pop(0) * DT)
      s += v * DT
      a_prev = a
    acc = [x[2] for x in out]
    j = [(b - c) / DT for c, b in zip(acc, acc[1:])]
    assert max(acc) <= A_HOLD_MAX + EPS
    if others >= A_HOLD_MAX:
      assert max(abs(k - i) for i, k in zip(j, j[1:])) <= SNAP * DT + 1e-3     # C2 while the rule rules
      v_end = out[-1][1]
      assert abs(v_end - V_RING) <= 0.5 / 3.6, v_end * 3.6                     # about 20 km/h after the rise
      assert out[-1][0] < L_RISE + 50.0
    else:
      assert max(acc) <= others + EPS                                         # the lower request wins


def test_ring_rise_starts_from_a_faster_arrival(tmp_path):
  """review round 1, S2: a car arriving at the line faster than 16 km/h (e.g. 19) is not braked back to 16 in the ring: the rise
  starts from its arrival speed"""
  rb = RoundaboutSlowdown(DT, make_list(tmp_path))
  v0 = 19.0 / 3.6
  assert rb.ring_speed(0.0, v0)[0] == pytest.approx(v0) and rb.ring_speed(L_RISE, v0)[0] == pytest.approx(V_RING)
  assert all(rb.ring_speed(s, v0)[0] >= v0 - 1e-9 for s in range(0, 40))
  kd = KnownDistanceBrake(0.5, DT)
  rb.ring, rb.entry, rb.ring_v0 = 0, 0, v0
  v, s, buf = v0, 0.0, [0.0] * 10
  vs = []
  for _ in range(int(10.0 / DT)):
    rb.distance = -s
    kd.update([rb._ring_target(v)], v, buf[-1], 1.0, True)
    a = min(1.0, kd.a_out) if kd.has_candidate else 1.0
    buf.append(a)
    v = max(0.0, v + buf.pop(0) * DT)
    s += v * DT
    vs.append(v)
  assert min(vs) >= v0 - 0.3 / 3.6 and abs(vs[-1] - V_RING) <= 0.5 / 3.6   # no braking back towards 16, then about 20
