"""Inster following band B5, pull 0.01 (inster_follow_band.py): filters, weight window, restarts, pull, blend, and the long MPC's
cost lead (the long_mpc part needs the compiled acados solver and is skipped without it, as test_following_distance.py).
Design: inster-dev results/2026-12-19_following_deadband_b5; build results/2026-12-19_band_b5_k001_build.
Offline only; not validated on the car."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib import inster_follow_band as fb

DT = 0.05
V = 20.0
T_FOLLOW, STOP = 1.25, 6.0
D_T = T_FOLLOW * V + STOP


def lead(d, vl, al=0.0, present=True):
  return SimpleNamespace(present=present, dRel=d, vLead=vl, aLeadK=al, aLeadTau=1.5, modelProb=1.0)


def settled(r=1.05, n=400):
  band = fb.FollowBand(DT, on=True)
  for _ in range(n):
    band.weight(lead(D_T * r, V), V, T_FOLLOW, STOP, False)
  return band


def test_constants():
  assert fb.FollowBand(DT).on is fb.FOLLOW_BAND   # the one switch is the default
  assert fb.PULL_K == 0.01 and fb.PULL_MAX == 0.15
  assert (fb.LO, fb.HI, fb.TLO, fb.THI) == (0.10, 0.20, 0.10, 0.40)
  assert (fb.FC, fb.ORDER, fb.TW_DOWN_GAP) == (0.1, 2, 1.0)


def test_butterworth_dc_gain_and_restart():
  for order in (1, 2):
    f = fb.Butter(0.1, DT, order)
    assert f.update(3.0) == 3.0          # restart at steady state
    for _ in range(2000):
      y = f.update(5.0)
    assert abs(y - 5.0) < 1e-9          # unity DC gain


def test_filters_independent_on_each_input():
  band = fb.FollowBand(DT, on=True)
  ref = [fb.Butter(0.1, DT, 2) for _ in range(3)]
  for i in range(400):   # 20 s inside the core: gap +-1.5 m, lead speed +-0.5 m/s, accel +-0.16 m/s^2
    ph = 2 * math.pi * i * DT / 20
    x = (D_T * 1.05 + 1.5 * math.sin(ph), V + 0.5 * math.sin(ph), 0.16 * math.cos(ph))
    band.weight(lead(*x), V, T_FOLLOW, STOP, False)
    for f, xi in zip(ref, x, strict=True):
      f.update(xi)
  assert (band.d_f, band.v_f, band.a_f) == tuple(f.y for f in ref)
  w = band.w
  assert w > 0.9
  assert band.mpc_lead() == (w * band.d_f + (1 - w) * x[0], w * band.v_f + (1 - w) * x[1], w * band.a_f + (1 - w) * x[2])


@pytest.mark.parametrize("r, w_gap", [(0.75, 0.0), (0.80, 0.0), (0.85, 0.5), (0.90, 1.0), (1.0, 1.0), (1.20, 1.0), (1.40, 0.5),
                                      (1.60, 0.0), (1.70, 0.0)])
def test_window(r, w_gap):
  band = settled(r, n=2000)   # 100 s: the low-passed weight has settled
  assert abs(band.w - w_gap) < 1e-6


@pytest.mark.parametrize("gate", ["ttc", "close", "alead", "speed"])
def test_safety_gates_close_the_band(gate):
  band = settled()
  assert band.w > 0.99
  v, d, vl, al = V, D_T * 1.05, V, 0.0
  if gate == "ttc":
    vl = V - d / 4.0            # TTC 4 s (< 5 s)
  elif gate == "close":
    vl = V - 1.6                # closing 1.6 m/s (> 1.5)
  elif gate == "alead":
    al = -0.9                   # lead braking harder than -0.8 m/s^2
  else:
    v = vl = 14.0 / 3.6         # below 15 km/h; same distance, no closing: no jump, no other gate
  for _ in range(60):           # 3 s: the safety factor falls with 0.25 s
    band.weight(lead(d, vl, al), v, T_FOLLOW, STOP, False)
  assert band.ws < 1e-4 and band.w < 1e-4


@pytest.mark.parametrize("bad", ["dRel", "vLead", "aLeadK"])
def test_non_finite_lead_counts_as_no_lead(bad):
  band = settled()
  x = lead(D_T * 1.05, V)
  setattr(x, bad, math.nan)
  w0 = band.w
  w = band.weight(x, V, T_FOLLOW, STOP, False)
  assert w == pytest.approx(w0 * math.exp(-DT / fb.TW_DOWN), rel=1e-12)
  assert band.mpc_lead() is None and band.pull() == 0.0
  assert all(math.isfinite(y) for y in (band.w, band.wg, band.ws))


def test_cut_in_and_reacquired_lead_restart_all_three():
  band = settled()
  band.weight(lead(15.0, V - 2.0, -0.4), V, T_FOLLOW, STOP, False)   # jump: new lead
  assert (band.d_f, band.v_f, band.a_f) == (15.0, V - 2.0, -0.4)
  ml = band.mpc_lead()
  assert ml is None or ml == pytest.approx((15.0, V - 2.0, -0.4), abs=1e-12)   # the cost sees the real lead at once
  assert band.pull() == 0.0
  band.weight(lead(0, 0, 0, present=False), V, T_FOLLOW, STOP, False)
  assert band.mpc_lead() is None and band.pull() == 0.0
  band.weight(lead(40.0, V + 1, 0.2), V, T_FOLLOW, STOP, False)
  assert (band.d_f, band.v_f, band.a_f) == (40.0, V + 1, 0.2)


def test_lost_lead_fades_without_step():
  band = settled()
  w = [band.w]
  for _ in range(40):
    w.append(band.weight(lead(0, 0, 0, present=False), V, T_FOLLOW, STOP, False))
  assert all(b < a for a, b in zip(w, w[1:], strict=False) if b > 0)
  assert abs(w[1] - w[0] * math.exp(-DT / fb.TW_DOWN)) < 1e-12
  assert w[-1] == 0.0 and band.d_prev is None


def test_pull():
  band = settled()
  band._d, band.d_f = 30.0, 40.0
  assert band.pull() < 0                                   # nearer than d_f -> slower
  band._d, band.d_f = 1000.0, 0.0
  assert 0.15 - 1e-12 < band.pull() <= 0.15                # bound
  band._d, band.d_f = 40.001, 40.0
  assert abs(band.pull() / 0.001 - 0.01) < 1e-6           # slope PULL_K at 0


def test_blend():
  band = settled()
  band.d_f = band._d   # pull 0
  w = band.w
  # the model brakes gently below the MPC (gate open): today's min + w relief(MPC - min)
  assert abs(band.blend(0.2, -0.3) - (-0.3 + w * 0.5 * math.tanh(0.5 / 0.5))) < 1e-12
  assert band.blend(0.2, -1.2) == -1.2     # the model brakes at -1.0 or harder: today's min exactly
  assert band.blend(-0.4, 0.1) == -0.4     # the MPC rules, no pull: today's value exactly
  band._d, band.d_f = 30.0, 40.0
  pl = band.pull()
  assert abs(band.blend(-0.4, 0.1) - (-0.4 + w * pl)) < 1e-12   # pull toward braking: not limited


def test_reset_and_switch_off():
  band = settled()
  assert band.weight(lead(D_T, V), V, T_FOLLOW, STOP, True) == 0.0
  assert band.mpc_lead() is None
  assert fb.FollowBand(DT, on=False).on is False


def _mpc_params(band_lead):
  lm = pytest.importorskip("openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc")
  from openpilot.cereal import log
  r = log.RadarState.new_message()
  for L, p in ((r.leadOne, True), (r.leadTwo, False)):
    L.present = p
    L.dRel, L.vLead, L.aLeadK, L.aLeadTau, L.modelProb = 35.0, 19.5, -0.125, 1.5, 1.0   # exact in float32
  m = lm.LongitudinalMpc()
  m.set_cur_state(20.0, 0.0)
  m.band_lead = band_lead
  m.update(r)
  return m.params.copy()


def test_long_mpc_cost_lead():
  p0 = _mpc_params(None)
  assert np.array_equal(p0, _mpc_params((35.0, 19.5, -0.125)))   # the real lead -> bit-identical parameters
  p5 = _mpc_params((40.0, 19.5, -0.125))
  assert np.allclose(p5[:, 6] - p0[:, 6], 5.0, atol=1e-9, rtol=0)   # cost obstacle + 5 m at every stage
  assert np.array_equal(np.delete(p5, 6, 1), np.delete(p0, 6, 1))   # constraint (min of the real leads) and the rest unchanged
  pv = _mpc_params((35.0, 19.0, 0.0))   # slower, not braking: the cost's obstacle and per-stage lead speed move, nothing else
  assert not np.array_equal(pv[:, 6], p0[:, 6]) and not np.array_equal(pv[:, 7], p0[:, 7])
  assert np.array_equal(np.delete(pv, [6, 7], 1), np.delete(p0, [6, 7], 1))
