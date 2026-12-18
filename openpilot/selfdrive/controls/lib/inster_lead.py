"""Inster lead source for leadOne (radard): S3radn + the owner's conservative rule with the confidence band (S7c), and the
still-target fix. Design and evaluation: inster-dev results/2026-12-18_long_lead_source (round 1, S3radn), _r2 (round 2, S7c =
module v5, review AGREE); build: results/2026-12-18_lead_s7c_build.

Each 20 Hz radard cycle, after radard's own match of the camera's lead to a radar track (today's choice before the low-speed
override, `lead_one`):
1. Same car (association): today's sane match; or, while today has flipped to the camera's estimate, the radar track last sanely
   matched, if that was at most T_ASSOC ago, the track still exists, its own lateral position is within LANE_Y of the model's path,
   and its distance is within the gross gate max(50 %, 10 m) of the camera's.
2. Base (S3radn): that track while today's own sanity gate would accept it: distance within max(25 %, 5 m) of the camera's AND
   radard's speed plausibility (|radar speed - model lead speed| < 10 m/s or radar speed > 3 m/s); else today's choice.
   Still-target fix: a track that today did not match, reading still (< STILL_V) while the camera sees the car moving
   (> CAM_MOVING_V), is not continued.
3. Conservative rule (owner 18 Dec 09:26-09:44, 12:47): when the camera or the same car's radar reports a time to impact under the
   band (TTC 7 -> 5 s; 4 -> 3 s while the radar track is confident) or a time gap under 1.1 -> 0.9 s, the reading of the sensor
   with the shorter TTC is taken as a whole (distance, speed, acceleration of one sensor), blended in with C2 weights (smootherstep,
   hysteresis as a play band, two 0.1 s lags). Still-target fix: a still radar reading while the camera sees the car moving does
   not take part (the camera's reading is used alone).
4. radard's low-speed override as today, except that the rule's output is not replaced by the same car's own track when within
   FLAG_M of it.
Flag: radar-type (the track id; 3C's confirmed lead) only while the base is that same radar track and the output is not more than
FLAG_M farther than that track; else camera-type, so a camera value never becomes a confirmed radar sample for 3C.
"""
import math
from typing import Any

LANE_Y = 1.2          # m, own lateral offset of the associated track to the model's path
T_ASSOC = 2.0         # s since the last sane match for the track to count as the same car
GROSS_REL, GROSS_ABS = 0.5, 10.0
GATE_REL, GATE_ABS = 0.25, 5.0   # radard's distance sanity gate
VEL_SANE_DV, VEL_SANE_V = 10.0, 3.0  # radard's speed plausibility
STILL_V = 1.0         # m/s, a radar reading this slow counts as still
CAM_MOVING_V = 3.0    # m/s, the camera sees the car moving above this

TTC_HI, TTC_LO, TTC_H = 7.0, 5.0, 0.5
TTC_HI_CONF, TTC_LO_CONF = 4.0, 3.0
TG_HI, TG_LO, TG_H = 1.1, 0.9, 0.15
TG_V_LO, TG_V_HI = 3.0, 6.0
SEL_DTTC = 0.5
SEL_DD = 2.0
LAG_TAU = 0.1
FLAG_M = 0.5
CLOSE_MIN = 0.1
REL_W_MIN = 0.1       # review round 2: release the rule's value after a lost reading only if its weight was at least this
CONF_AGE = 2.0
CONF_MATCH = 1.0
CONF_LANE = 1.0
CONF_TREND = 1.0
V_EGO_STATIONARY = 4.0
FIELDS = ('dRel', 'vLead', 'vLeadK', 'aLeadK')


def smootherstep(x: float) -> float:
  x = min(max(x, 0.0), 1.0)
  return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


class Lag2:
  """two cascaded first-order lags (tau each): a continuous input gives a C2 output"""
  def __init__(self, tau: float):
    self.tau = tau
    self.y1: float | None = None
    self.y2: float | None = None

  def reset(self, x: float | None = None) -> None:
    self.y1 = self.y2 = x

  def update(self, x: float, dt: float) -> float:
    if self.y1 is None or self.y2 is None:
      self.y1 = self.y2 = x
    else:
      a = dt / (self.tau + dt)
      self.y1 += a * (x - self.y1)
      self.y2 += a * (self.y1 - self.y2)
    return self.y2


class Hyst:
  """weight from a level x (lower = more conservative): enters along smootherstep((hi - x) / (hi - lo)), leaves only along the
  same curve shifted up by h (play band: continuous, no switch step)"""
  def __init__(self):
    self.u = 0.0

  def update(self, x: float, hi: float, lo: float, h: float) -> float:
    u_in = smootherstep((hi - x) / (hi - lo))
    u_out = smootherstep((hi + h - x) / (hi - lo))
    self.u = max(u_in, min(self.u, u_out))
    return self.u


def ttc(d: float, v_lead: float, v_ego: float) -> float:
  c = v_ego - v_lead
  return d / c if c > CLOSE_MIN else math.inf


def path_offset(track, path) -> float:
  """own lateral offset of a radar track from the model's path at its distance (radar yRel left positive, model y right positive)"""
  xs, ys = list(path.x), list(path.y)
  path_y = 0.0
  if len(xs) > 1 and len(xs) == len(ys) and all(b > a for a, b in zip(xs, xs[1:])):
    x = track.dRel + 1.52
    if x <= xs[0]:
      path_y = ys[0]
    elif x >= xs[-1]:
      path_y = ys[-1]
    else:
      for i in range(1, len(xs)):
        if x <= xs[i]:
          f = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
          path_y = ys[i - 1] + f * (ys[i] - ys[i - 1])
          break
  return float(track.yRel + path_y)


def still_vs_camera(radar_v_lead: float, cam: dict[str, Any] | None) -> bool:
  """a radar reading that is still while the camera sees the car moving (the camera does not confirm a still object)"""
  return cam is not None and radar_v_lead < STILL_V and cam['vLead'] > CAM_MOVING_V


class Assoc:
  def __init__(self):
    self.last_id: int | None = None
    self.age = 1e9

  def update(self, lead_one, cam, tracks, path, dt):
    if lead_one.get('present', False) and lead_one.get('radar', False):
      self.last_id, self.age = int(lead_one['radarTrackId']), 0.0
      t = tracks.get(self.last_id)
      return t, (path_offset(t, path) if t is not None else math.nan)
    self.age += dt
    if cam is None:
      self.last_id = None
      return None, math.nan
    t = tracks.get(self.last_id) if self.last_id is not None else None
    if t is None or self.age > T_ASSOC:
      return None, math.nan
    off = path_offset(t, path)
    if not (abs(off) <= LANE_Y):
      return None, off
    if abs(t.dRel - cam['dRel']) > max(GROSS_REL * cam['dRel'], GROSS_ABS):
      return None, off
    return t, off


class RadarConf:
  """confidence of the associated track from what radard has (the Inster radar gives only distance / lateral / Doppler per
  track): age, continuous match, in path, range trend over 1 s agreeing with the Doppler relative speed"""
  def __init__(self):
    self.id: int | None = None
    self.t_match = 0.0
    self.hist: list[tuple[float, float, float]] = []

  def update(self, lead_one, assoc, lane, dt) -> bool:
    m_id = int(lead_one['radarTrackId']) if lead_one.get('present') and lead_one.get('radar') else None
    if assoc is None:
      self.id, self.t_match, self.hist = None, 0.0, []
      return False
    if assoc.identifier != self.id:
      self.id, self.t_match, self.hist = assoc.identifier, 0.0, []
    self.t_match = self.t_match + dt if m_id == assoc.identifier else 0.0
    self.hist.append((dt, float(assoc.dRel), float(assoc.vRel)))
    tt, k = 0.0, len(self.hist)
    while k > 1 and tt < 1.0:
      k -= 1
      tt += self.hist[k][0]
    self.hist = self.hist[k - 1:] if k > 0 else self.hist
    trend_ok = False
    if tt >= 0.95 and len(self.hist) >= 2:
      trend = (self.hist[-1][1] - self.hist[0][1]) / tt
      vrel = sum(h[2] for h in self.hist) / len(self.hist)
      trend_ok = abs(trend - vrel) <= CONF_TREND
    return bool(assoc.cnt * 0.05 >= CONF_AGE and self.t_match >= CONF_MATCH and abs(lane) <= CONF_LANE and trend_ok)


class ConsRule:
  """the owner's conservative rule with the confidence band (S7c of round 2, module v5 + the review's two refinements)"""
  def __init__(self, conf_band: bool = True):
    self.conf_band = conf_band
    self.h_ttc, self.h_tg = Hyst(), Hyst()
    self.lw, self.ls = Lag2(LAG_TAU), Lag2(LAG_TAU)
    self.off: dict[str, Lag2] | None = None
    self.last: dict[str, float] | None = None
    self.w = 0.0
    self.s = math.nan

  def reset(self) -> None:
    self.h_ttc.u = self.h_tg.u = 0.0
    self.lw.reset()
    self.ls.reset()

  def update(self, base, camd, radar, conf, v_ego, dt):
    """base: the S3radn lead; camd: the camera's estimate or None; radar: the same car's track state or None"""
    self.w, self.s = 0.0, math.nan
    if not base.get('present', False):
      self.reset()
      self.off = self.last = None
      return base
    if camd is None or radar is None:
      # nothing to blend: the rule's last published value is released towards the base through Lag2 (about 0.3 s), only if
      # its weight was at least REL_W_MIN; distance, speeds and acceleration never above the base (only holds the car back)
      self.reset()
      if self.last is not None:
        self.off = {f: Lag2(LAG_TAU) for f in FIELDS}
        for f, lag in self.off.items():
          lag.reset(self.last[f] - base[f])
        self.last = None
      if self.off is None:
        return base
      out = dict(base)
      done = True
      for f, lag in self.off.items():
        v = lag.update(0.0, dt)
        out[f] = float(min(base[f] + v, base[f]))
        done = done and abs(v) < (0.01 if f == 'dRel' else 0.005)
      out['vRel'] = float(out['vLead'] - v_ego)
      if done:
        self.off = None
      return out
    tc, tr = ttc(camd['dRel'], camd['vLead'], v_ego), ttc(radar['dRel'], radar['vLead'], v_ego)
    vg = max(v_ego, 0.1)
    gc, gr = camd['dRel'] / vg, radar['dRel'] / vg
    hi, lo = (TTC_HI_CONF, TTC_LO_CONF) if (self.conf_band and conf) else (TTC_HI, TTC_LO)
    u_ttc = self.h_ttc.update(min(tc, tr, 1e3), hi, lo, TTC_H)
    u_tg = self.h_tg.update(min(gc, gr), TG_HI, TG_LO, TG_H) * smootherstep((v_ego - TG_V_LO) / (TG_V_HI - TG_V_LO))
    w = min(max(self.lw.update(max(u_ttc, u_tg), dt), 0.0), 1.0)
    if math.isfinite(tc) and math.isfinite(tr):
      s_t = smootherstep((tr - tc) / SEL_DTTC + 0.5)
    elif math.isfinite(tc):
      s_t = 1.0
    elif math.isfinite(tr):
      s_t = 0.0
    else:
      s_t = smootherstep((radar['dRel'] - camd['dRel']) / SEL_DD + 0.5)
    s = min(max(self.ls.update(s_t, dt), 0.0), 1.0)
    self.w, self.s = w, s
    self.off = None
    if w <= 1e-6:
      self.last = None
      return base
    out = dict(base)
    for f in FIELDS:
      cons = s * camd[f] + (1.0 - s) * radar[f]
      out[f] = float((1.0 - w) * base[f] + w * cons)
    self.last = {f: out[f] for f in FIELDS} if w >= REL_W_MIN else None
    out['vRel'] = float(out['vLead'] - v_ego)
    same = base.get('radar', False) and int(base.get('radarTrackId', -1)) == int(radar['radarTrackId'])
    if same and out['dRel'] <= radar['dRel'] + FLAG_M:
      out['radar'], out['radarTrackId'] = True, int(radar['radarTrackId'])
    else:
      out['radar'], out['radarTrackId'] = False, -1
    return out


class InsterLeadSource:
  """leadOne for radard (see the module docstring). vision_fn = radard.get_RadarState_from_vision, yrel_fn = radard.get_custom_yrel"""
  def __init__(self, vision_fn, yrel_fn):
    self.vision_fn, self.yrel_fn = vision_fn, yrel_fn
    self.assoc = Assoc()
    self.rconf = RadarConf()
    self.rule = ConsRule(conf_band=True)
    self.conf = False

  def update(self, lead_one, tracks, lead_msg, v_ego, model_v_ego, lead_prob, ready, path, CP, CP_SP, dt):
    cam = None
    if ready and lead_prob > .5:
      cam = self.vision_fn(lead_msg, v_ego, model_v_ego, lead_prob)
    assoc, lane = self.assoc.update(lead_one, cam, tracks, path, dt)
    radar = self.yrel_fn(CP, CP_SP, assoc.get_RadarState(lead_prob), lead_msg) if assoc is not None else None
    today_match = lead_one.get('present', False) and lead_one.get('radar', False)

    # base (S3radn): the same car's track while today's gate (distance and speed plausibility) would accept it
    base = dict(lead_one) if lead_one.get('present', False) else {'present': False}
    v_ok = True
    if radar is not None and cam is not None:
      d_ok = abs(radar['dRel'] - cam['dRel']) < max(cam['dRel'] * GATE_REL, GATE_ABS)
      v_ok = abs(assoc.vRel + v_ego - float(lead_msg.v[0])) < VEL_SANE_DV or (v_ego + assoc.vRel > VEL_SANE_V)  # as radard
      continued = not (today_match and int(lead_one['radarTrackId']) == int(radar['radarTrackId']))
      if d_ok and v_ok and not (continued and still_vs_camera(radar['vLead'], cam)):
        base = dict(radar)

    # the conservative rule: a still radar reading the camera does not confirm, or one that fails radard's speed plausibility
    # (not the camera's car), takes no part
    radar_rule = radar if (radar is not None and v_ok and not still_vs_camera(radar['vLead'], cam)) else None
    self.conf = self.rconf.update(lead_one, assoc, lane, dt)
    out = self.rule.update(base, cam, radar_rule, self.conf, v_ego, dt)

    # radard's low-speed override, except by the same car's own track within FLAG_M of the rule's output
    low = [c for c in tracks.values() if abs(c.yRel) < 1.0 and v_ego < V_EGO_STATIONARY and 0.75 < c.dRel < 25]
    if low:
      closest = min(low, key=lambda c: c.dRel)
      if not out.get('present', False) or closest.dRel < out['dRel']:
        own = assoc is not None and closest.identifier == assoc.identifier and out['dRel'] <= closest.dRel + FLAG_M
        if not own:
          out = closest.get_RadarState()
    return out
