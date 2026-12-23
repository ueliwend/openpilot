"""Inster following band B5, pull 0.01 (owner 19 Dec 2026 12:06, "Use this"; inster-dev results/2026-12-19_following_deadband_b5,
row "B5 k 0.01"; build results/2026-12-19_band_b5_k001_build).

While the car follows a lead near the target distance d_t = t_follow * v_ego + STOP_DISTANCE, the lead MPC's COST sees a filtered
lead: distance, speed and acceleration (aLeadK) each through the same causal 2nd-order Butterworth low-pass (0.1 Hz), blended with
the band's weight w: x_used = w x_f + (1 - w) x. The constraint / danger zone and FCW keep the real lead (long_mpc.py, band_lead).
Inside the band the lead / model term of the plan, today min(a_mpc, a_e2e), becomes
  a_today + w g_e2e delta,  delta = (a_mpc + a_pull) - a_today,  a positive delta soft-limited to RELIEF (tanh),
  a_pull = PULL_MAX tanh(PULL_K (d - d_f) / PULL_MAX)  (nearer than the filtered distance d_f -> negative = slower),
  g_e2e = 1 while the driving model asks E2E_HI or more, 0 at E2E_LO and below (the model braking is a gate).
The cruise term (set / target speed, SCC, Speed Limit Assist) and the known-distance rule stay unchanged in the final min (the
known-distance rule sees today's min). MPC weights unchanged.

Window: full weight from -LO to +HI of d_t, fading to 0 at -(LO + TLO) and +(HI + THI) (C2 smootherstep). Gates, all on the
measured (unfiltered) lead: time to contact (0 at TTC_LO, 1 from TTC_HI), closing speed (1 up to CLOSE_LO, 0 from CLOSE_HI), lead
braking (aLeadK: 1 from ALEAD_HI, 0 at ALEAD_LO), own speed (0 at 15 km/h, 1 from 20 km/h), lead age (0 for 1 s after a new /
jumped / re-acquired lead, 1 after 3 s). Weight = gap factor x safety factor, each low-passed: both rise with TW_UP; the gap factor
falls with TW_DOWN_GAP, the safety factor with TW_DOWN; a lost lead lets the safety factor fall with TW_DOWN (no step); a new /
jumped / re-acquired lead restarts the three filters at the measured values (never a stale lead in the cost).

FOLLOW_BAND = False switches the band off: the planner and the MPC then run exactly as before this change.
Offline only; not validated on the car.
"""
import math

from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.inster_c2 import smin

FOLLOW_BAND = True   # the one switch: False = off (planner and MPC unchanged)

LO, HI = 0.10, 0.20        # core of the window, fraction of d_t below / above
TLO, THI = 0.20, 0.40      # fade widths below / above the core
TTC_LO, TTC_HI = 5.0, 7.0          # s
CLOSE_LO, CLOSE_HI = 0.7, 1.5      # m/s closing speed
ALEAD_LO, ALEAD_HI = -0.8, -0.3    # m/s^2 lead acceleration (aLeadK)
V_LO, V_WIDTH = 15.0 * CV.KPH_TO_MS, 5.0 * CV.KPH_TO_MS
AGE_DELAY, AGE_WIDTH = 1.0, 2.0    # s
TW_UP, TW_DOWN, TW_DOWN_GAP = 1.0, 0.25, 1.0   # s, exit / entry filters of the weight
E2E_LO, E2E_HI = -1.0, -0.5        # m/s^2, model-braking gate
RELIEF = 0.5                       # m/s^2, most braking the band takes off today's term (soft)
FC, ORDER = 0.1, 2                 # Hz, Butterworth of the lead's distance, speed and acceleration
PULL_K = 0.01                      # s^-2, pull toward the filtered distance
PULL_MAX = 0.15                    # m/s^2
W_OFF = 0.02                       # weight below which the band's state is cleared (lead lost)
JUMP_MIN, JUMP_FRAC = 2.5, 0.1     # m, fraction of d: a distance jump beyond max(JUMP_MIN, JUMP_FRAC d) = a new lead


def s5(x: float) -> float:
  """C2 smootherstep 0 -> 1 on [0, 1]"""
  x = min(max(x, 0.0), 1.0)
  return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


class Butter:
  """causal Butterworth low-pass, order 1 or 2, cutoff fc (Hz), sample time dt; bilinear transform with prewarping (exact -3 dB at
  fc), direct form II transposed; unity DC gain; reset(x) = steady state at x (no step); y None = restart at the next input"""
  def __init__(self, fc: float, dt: float, order: int):
    if order not in (1, 2):
      raise ValueError("order must be 1 or 2")
    k = math.tan(math.pi * fc * dt)
    if order == 1:
      n = 1.0 / (1.0 + k)
      self.b = (k * n, k * n, 0.0)
      self.a = ((k - 1.0) * n, 0.0)
    else:
      q = math.sqrt(2.0)
      n = 1.0 / (1.0 + q * k + k * k)
      b0 = k * k * n
      self.b = (b0, 2.0 * b0, b0)
      self.a = (2.0 * (k * k - 1.0) * n, (1.0 - q * k + k * k) * n)
    self.y = None

  def reset(self, x: float):
    b0, b1, b2 = self.b
    a1, a2 = self.a
    self.z2 = (b2 - a2) * x
    self.z1 = (b1 - a1) * x + self.z2
    self.y = x

  def update(self, x: float) -> float:
    if self.y is None:
      self.reset(x)
      return x
    b0, b1, b2 = self.b
    a1, a2 = self.a
    y = b0 * x + self.z1
    self.z1 = b1 * x - a1 * y + self.z2
    self.z2 = b2 * x - a2 * y
    self.y = y
    return y


class FollowBand:
  def __init__(self, dt: float, on: bool = FOLLOW_BAND):
    self.on = on
    self.dt = dt
    self.d_filt = Butter(FC, dt, ORDER)
    self.v_filt = Butter(FC, dt, ORDER)
    self.a_filt = Butter(FC, dt, ORDER)
    self.d_f = self.v_f = self.a_f = math.nan
    self.reset()
    self.dbg = (0.0, math.nan, math.nan, math.nan, math.nan, 0.0)   # (w g_e2e, a_today, a_pull, a_e2e, a_mpc, change): logs / tests

  def reset(self):
    self.w = 0.0
    self.wg = 0.0   # gap factor, low-passed
    self.ws = 0.0   # safety gates, low-passed
    self.age = 0.0
    self.d_prev = None
    self.d_filt.y = None   # the filters restart at the next lead

  def _decay(self) -> float:
    """no lead: the safety factor (and with it w) falls with TW_DOWN; below W_OFF the state is cleared"""
    self.ws *= math.exp(-self.dt / TW_DOWN)
    self.w = self.wg * self.ws
    self.d_prev = None
    self.d_filt.y = None   # a re-acquired lead restarts the filters (no carry-over from the lost one)
    self.age = 0.0
    if not (self.w >= W_OFF):   # also clears a non-finite weight
      self.reset()
    return self.w

  def weight(self, lead, v_ego: float, t_follow: float, stop_distance: float, reset: bool) -> float:
    """gates -> low-passed weight; call once per cycle before the MPC (returns the weight of this cycle)"""
    if reset:
      self.reset()
      self.dbg = (0.0, math.nan, math.nan, math.nan, math.nan, 0.0)
      return 0.0
    if not lead.present:
      return self._decay()
    d, vl, al = float(lead.dRel), float(lead.vLead), float(lead.aLeadK)
    if not (math.isfinite(d) and math.isfinite(vl) and math.isfinite(al)):
      return self._decay()   # a non-finite lead value counts as no lead (never into the filters or the cost)
    # a new lead or a jump of the lead (cut-in, track change): the age restarts and the filters restart at the new lead at once
    if self.d_prev is not None and abs(d - self.d_prev - (vl - v_ego) * self.dt) > max(JUMP_MIN, JUMP_FRAC * d):
      self.age = 0.0
      self.d_filt.y = None
    self.d_prev = d
    if self.d_filt.y is None:
      # restart at steady state at the measured values (the cost sees the real lead at once)
      self.d_filt.reset(d)
      self.d_f = self.d_filt.y
      self.v_filt.reset(vl)
      self.a_filt.reset(al)
      self.v_f, self.a_f = vl, al
    else:
      self.d_f = self.d_filt.update(d)
      self.v_f = self.v_filt.update(vl)
      self.a_f = self.a_filt.update(al)
    self.age += self.dt
    d_t = t_follow * v_ego + stop_distance
    r = d / max(d_t, 1.0)
    lo, hi = 1.0 - LO, 1.0 + HI
    w_gap = s5((r - (lo - TLO)) / TLO) * (1.0 - s5((r - hi) / THI))
    vc = v_ego - vl
    ttc = d / vc if vc > 1e-3 else 1e3
    w_ttc = s5((ttc - TTC_LO) / (TTC_HI - TTC_LO))
    w_close = 1.0 - s5((vc - CLOSE_LO) / (CLOSE_HI - CLOSE_LO))
    w_al = s5((al - ALEAD_LO) / (ALEAD_HI - ALEAD_LO))
    w_v = s5((v_ego - V_LO) / V_WIDTH)
    w_age = s5((self.age - AGE_DELAY) / AGE_WIDTH)
    w_s_in = w_ttc * w_close * w_al * w_v * w_age
    tg = TW_UP if w_gap > self.wg else TW_DOWN_GAP
    self.wg += (w_gap - self.wg) * (1.0 - math.exp(-self.dt / tg))
    ts = TW_UP if w_s_in > self.ws else TW_DOWN
    self.ws += (w_s_in - self.ws) * (1.0 - math.exp(-self.dt / ts))
    self.w = self.wg * self.ws
    self._d, self._vl, self._al = d, vl, al
    return self.w

  def mpc_lead(self):
    """(dRel, vLead, aLeadK) of the lead the MPC's cost works with = w filtered + (1 - w) measured; None = the real lead (no lead
    this cycle, w = 0)"""
    if self.w <= 0.0 or self.d_prev is None:
      return None
    w = self.w
    return (w * self.d_f + (1.0 - w) * self._d, w * self.v_f + (1.0 - w) * self._vl, w * self.a_f + (1.0 - w) * self._al)

  def pull(self) -> float:
    """a_pull = PULL_MAX tanh(PULL_K (d - d_f) / PULL_MAX); nearer than d_f -> negative (slower). 0 without a lead this cycle"""
    if PULL_K <= 0.0 or self.d_prev is None:
      return 0.0
    return PULL_MAX * math.tanh(PULL_K * (self._d - self.d_f) / PULL_MAX)

  def blend(self, a_mpc: float, a_e2e: float) -> float:
    """the new lead / model term (replaces min(a_mpc, a_e2e) in the candidates)"""
    a_terms = smin(a_mpc, a_e2e)   # C2 hand-over between the two (task -40-); exactly the min when they are K_SMIN apart
    a_pull = self.pull()
    delta = a_mpc + a_pull - a_terms
    if delta > 0.0:
      delta = RELIEF * math.tanh(delta / RELIEF)
    g_e2e = s5((a_e2e - E2E_LO) / (E2E_HI - E2E_LO))
    a_new = a_terms + self.w * g_e2e * delta
    self.dbg = (self.w * g_e2e, a_terms, a_pull, a_e2e, a_mpc, a_new - a_terms)
    return a_new
