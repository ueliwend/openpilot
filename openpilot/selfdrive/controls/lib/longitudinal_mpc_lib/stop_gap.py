"""Inster option 3C, first step: a smaller standstill gap behind a radar-confirmed vehicle.

The long MPC wants STOP_DISTANCE (6 m) plus the speed terms to every lead. Below STOP_GAP_V_HI (20 km/h) this module moves the
lead's obstacle farther away by a shift that grows to STOP_DISTANCE - STOP_GAP_LOW (3 m) at standstill, so the wanted standstill gap
becomes 3 m while the wanted distance at 20 km/h and above stays today's (the solver is not changed: the offset is added to the
obstacle parameters, the cost and the danger-zone constraint both see it). Per lead slot:
- the shift's target is (6 - 3 m) * (1 - v / 20 km/h) for v below 20 km/h, v = the MPC's start speed; 0 above;
- only for a confirmed lead: a radar track matched to the driving model's lead (radar and modelProb > 0.5). radard's low-speed
  radar-only pick (modelProb 0: not known to be a vehicle) and the camera's own estimate get no shift; for them the shift falls at
  STOP_GAP_RATE_DOWN_UNCONFIRMED;
- radar hold for a near, nearly still lead (vLead < STOP_GAP_HOLD_V_LEAD and dRel < STOP_GAP_HOLD_D at its last confirmed sample,
  car below STOP_GAP_V_HI): while it is not confirmed, the lead is taken as standing at that radar distance (minus the car's own
  travel since): a camera reading farther than that comes off the returned offset, which may go below 0. The camera reads up to
  ~5 m too far at 0-20 m, more in its tail, and a radar track lost near the car must not let the car roll on towards such a reading.
  The hold ends only on radar evidence or when there is no lead: a confirmed sample of the same vehicle (within
  STOP_GAP_HOLD_RELEASE_RADAR beyond the held distance), a radar sample farther than that which moves away (vLead >=
  STOP_GAP_HOLD_MOVING_V; a still one farther is another vehicle of a queue and is not taken: review round 7), the lead
  disappearing, the car passing STOP_GAP_V_HI, or the car reaching the held position (the driver drove on with the gas). A nearer
  radar sample tightens the hold. No camera reading or camera speed releases it (review round 6: at 3 m the
  camera's ordinary distance and speed errors released camera-based rules and every release ended in contact). While held, long_mpc
  takes the lead as standing (constant obstacle, no extrapolation of the camera's speed). After the release the reading is used as
  today;
- a lead held this way for longer than STOP_GAP_NEAR_LOSS_S (a radar losing it near the car, not a flip) gets no shift any more,
  until the lead changes or the car passes STOP_GAP_V_HI (else the car would close in, lose the radar, stop, and repeat);
- it grows at most STOP_GAP_RATE_UP (m/s), only while the car moves (v >= STOP_GAP_V_STILL) and only while the car is not more than
  STOP_GAP_GROW_TOL inside its shifted wanted distance (a stop that comes in too fast keeps the shift it had); it falls at most
  STOP_GAP_RATE_DOWN (confirmed lead, speed rising);
- stopped (the MPC's start speed or the measured speed carState.vEgo below STOP_GAP_V_STOPPED, or carState.standstill; S3a:
  the start speed is the planner's filtered speed, which stays above it while the plan asks to roll on) behind a lead that stands, the shift is taken back (at STOP_GAP_RATE_DOWN) to what keeps today's
  wanted distance minus the shift within STOP_GAP_STAND_MARGIN of the gap: after a stop farther than the shift allows (the model's
  own stop) the MPC does not ask to roll on; the stop is final until the lead moves;
- S3a (inster-dev results/2026-12-22_standstill_hold_s3a; warning W1 of results/2026-12-18_standstill_gap_2m), below STOP_GAP_V_HI
  and only for a vehicle expected nearer than STOP_GAP_NEAR_D (W1 lives at the radar's near-range loss, 2.5-4.5 m), also while the
  car rolls: (1) while held, a still radar sample counts as the held vehicle (and releases the hold) only within STOP_GAP_SAME_D of
  where it is expected: the held position (own travel from the measured speed when given) moved on at the vehicle's last confirmed
  speed by at most STOP_GAP_HOLD_DRIFT (so a crawling lead seen again within 2 m is released as before); radard's distance sliding
  from a second still vehicle back towards the first (the bench's release at 1.74 m while rolling) no longer releases it; after
  the release that position stays the reference (moved on by the vehicle's radar speed, pulled nearer by its samples) until the
  vehicle has been confirmed within STOP_GAP_SAME_D of it for STOP_GAP_ANCHOR_KEEP_S while its radar speed shows it crawling
  (>= STOP_GAP_ANCHOR_V_CRAWL), or the lead changes, moves off or is far, so a slide after the release is caught too;
  (2) not held, a still radar sample more than STOP_GAP_SAME_D beyond the nearest expected position of this vehicle in the last
  STOP_GAP_NEAR_MEM_S (confirmed samples, moved on by their radar speed) is another vehicle: a jump to the next vehicle of a queue
  starts the hold at that nearest position instead of walking the remembered distance away. Slower slides without a radar loss are
  not told apart from radar range noise (logged stops: range and range rate disagree by up to ~0.7 m/s at 1-3 m/s; review
  round 2), as before S3a;
- it restarts at 0 when the lead disappears, or when a confirmed sample is more than STOP_GAP_NEW_LEAD_STEP nearer than the last
  radar distance (minus own travel; cut-in, another vehicle).
The model's own stop, should_stop, LongControl and the car side are unchanged. Design: inster-dev
results/2026-12-18_long_standstill_gap/DESIGN.md. Offline only; not validated on the car.
"""
import numpy as np

STOP_GAP_LOW = 3.0             # m, wanted standstill gap behind a confirmed lead (STOP_DISTANCE = 6 m above STOP_GAP_V_HI)
STOP_GAP_V_HI = 20. / 3.6      # m/s, the shift starts below this speed and is full at standstill (linear)
STOP_GAP_V_STILL = 0.3         # m/s, below this the car (or the lead) counts as standing (planner's should_stop speed)
STOP_GAP_V_STOPPED = 0.05      # m/s, the car has stopped (the shift is taken back only then, not in the last decimetres)
STOP_GAP_MODEL_PROB = 0.5      # a radar lead counts as a vehicle only when matched to the model's lead (radard's own threshold)
STOP_GAP_GROW_TOL = 4.0        # m, the shift grows only while (obstacle - shifted wanted distance) >= -this (in closed loop
                               # normal stops run 2-7 m behind today's wanted distance below 20 km/h, firm ones much more)
STOP_GAP_STAND_MARGIN = 0.3    # m, standing: shift <= wanted distance today + this - gap (no ask to roll on)
STOP_GAP_RATE_UP = 1.0         # m/s, largest growth of the shift per second
STOP_GAP_RATE_DOWN = 1.0       # m/s, largest fall per second for a confirmed lead
STOP_GAP_RATE_DOWN_UNCONFIRMED = 2.0  # m/s, fall per second while the lead is not confirmed
STOP_GAP_NEW_LEAD_STEP = 1.5   # m, a confirmed sample this much nearer than expected is a new lead (shift restarts at 0)
STOP_GAP_HOLD_D = 10.0         # m, radar hold only for a lead this near at its last confirmed sample ...
STOP_GAP_HOLD_V_LEAD = 1.0     # m/s, ... and this slow
STOP_GAP_HOLD_RELEASE_RADAR = 2.0  # m, a radar-only sample this far beyond the held distance releases the hold (radar noise ~0.03 m)
STOP_GAP_HOLD_PASSED_D = 0.5   # m, the held distance (minus own travel) below this: the car is there, the hold ends
STOP_GAP_HOLD_MOVING_V = 0.5   # m/s, a farther radar sample releases the hold only when moving away (radar speed noise ~0.02 m/s)
STOP_GAP_NEAR_LOSS_S = 1.0     # s, held longer than this (flips last ~0.6 s): no shift for this lead until it changes / 20 km/h
STOP_GAP_SAME_D = 1.0          # m, S3a: a still radar sample farther than this beyond the vehicle's expected position is another
                               # vehicle (radar distance noise ~0.03 m, speed ~0.02 m/s)
STOP_GAP_HOLD_DRIFT = 1.0      # m, S3a: while held, the expected position moves on at the last confirmed speed by at most this
STOP_GAP_NEAR_D = 6.0          # m, S3a: the tests act only while the vehicle is expected nearer than this
STOP_GAP_ANCHOR_KEEP_S = 2.0   # s, S3a: after a release the held position stays the reference until the vehicle has been confirmed
                               # within STOP_GAP_SAME_D of it this long while moving (radar speed >= STOP_GAP_ANCHOR_V_CRAWL)
STOP_GAP_ANCHOR_V_CRAWL = 0.1  # m/s, S3a: a crawling lead (a slide between still vehicles reads ~0; radar speed noise ~0.02 m/s)
STOP_GAP_NEAR_MEM_S = 0.5      # s, S3a: not held, a jump is measured against the nearest expected position of this long (bench
                               # slides: 0.6-0.85 m per 50 ms; logged range / range-rate mismatch <= ~0.7 m/s, i.e. 0.35 m in this)


def stop_gap_shift_target(v_ego, stop_distance):
  """Full shift (m) at speed v_ego for a confirmed lead: stop_distance - STOP_GAP_LOW at 0, linear to 0 at STOP_GAP_V_HI."""
  return float((stop_distance - STOP_GAP_LOW) * np.interp(v_ego, [0., STOP_GAP_V_HI], [1., 0.]))


def lead_confirmed(lead):
  return bool(getattr(lead, 'radar', False)) and float(getattr(lead, 'modelProb', 0.0)) > STOP_GAP_MODEL_PROB


class StopGapShift:
  """State of the shift of one lead slot (leadOne or leadTwo of radarState)."""
  def __init__(self, dt):
    self.dt = dt
    self.reset()

  def reset(self):
    self.shift = 0.0          # m, the shift's state
    self.offset = 0.0         # m, what was applied in the last update (shift minus the held excess)
    self.d_radar = None       # m, last confirmed radar distance minus the car's travel since
    self.v_radar = 0.0        # m/s, the lead's speed at that sample
    self.t_held = 0.0         # s the lead has been held (unconfirmed while the hold applies)
    self.held = False         # the radar hold is active (long_mpc then takes this lead as standing: constant obstacle)
    self.near_loss = False    # held longer than a flip: no shift for this lead any more
    self.travel = 0.0         # m, own travel since the reset (S3a)
    self.p_hold = None        # m, S3a: expected position (own travel + distance) of the vehicle held (and released); None = none
    self.hold_drift = 0.0     # m, S3a: how far p_hold moved on during the current hold
    self.t_anchor_ok = 0.0    # s, S3a: after a release, time the vehicle has been confirmed within STOP_GAP_SAME_D of p_hold
    self.recent = []          # S3a: [age s, expected position] of confirmed near, slow samples of the last STOP_GAP_NEAR_MEM_S

  def d_recent(self):
    """S3a: nearest expected distance of this vehicle in the last STOP_GAP_NEAR_MEM_S; None if none."""
    return min(p for _, p in self.recent) - self.travel if self.recent else None

  def d_hold(self):
    """S3a: expected distance of the vehicle held (and released since); None if none."""
    return None if self.p_hold is None else self.p_hold - self.travel

  def update(self, lead, v_ego, x_obstacle_now, desired_now, stop_distance, v_meas=None, standstill=False):
    """lead: radarState lead (present, radar, modelProb, dRel, vLead); v_ego: the MPC's start speed; x_obstacle_now: today's
    obstacle of this lead at the first stage (dRel + stopping distance of the lead); desired_now: today's wanted distance at v_ego;
    v_meas, standstill: carState.vEgo and carState.standstill (S3a stand rule; None / False = not given).
    Returns the offset (m) to add to this lead's obstacle."""
    if lead is None or not lead.present:
      self.reset()
      return self.offset
    d = float(lead.dRel)
    v_lead = float(getattr(lead, 'vLead', 0.0))
    if self.d_radar is not None:
      self.d_radar -= max(v_ego, 0.0) * self.dt
    self.travel += max(v_ego if v_meas is None else float(v_meas), 0.0) * self.dt
    step = max(self.v_radar, 0.0) * self.dt    # S3a: the vehicle moves on at its last confirmed radar speed
    self.recent = [[a + self.dt, p + step] for a, p in self.recent if a + self.dt <= STOP_GAP_NEAR_MEM_S + 1e-9]
    if self.p_hold is not None:
      if self.held:
        step = min(step, max(0.0, STOP_GAP_HOLD_DRIFT - self.hold_drift))
        self.hold_drift += step
      self.p_hold += step
    radar_sample = bool(getattr(lead, 'radar', False))
    # review round 7 (R7-1): while a near, still lead is remembered, a radar sample more than STOP_GAP_HOLD_RELEASE_RADAR beyond it
    # that is itself still is another vehicle (radard matches the camera's lead to the next car of a queue when the first one's
    # track is lost): it neither confirms nor releases; the remembered vehicle is held. Only a farther sample moving away does.
    # S3a (W1): the same test with STOP_GAP_SAME_D against where this vehicle is expected (held: the held position moved on;
    # not held: the nearest of the last STOP_GAP_NEAR_MEM_S), also while the car rolls: radard's distance sliding from a second
    # still vehicle back towards the first no longer releases the hold, and a jump to it no longer walks the distance away
    d_exp = self.d_hold() if self.held else min((x for x in (self.d_hold(), self.d_recent()) if x is not None), default=None)
    other_still = (radar_sample and self.d_radar is not None and self.v_radar < STOP_GAP_HOLD_V_LEAD and
                   self.d_radar < STOP_GAP_HOLD_D and v_lead < STOP_GAP_HOLD_MOVING_V and
                   (d - self.d_radar > STOP_GAP_HOLD_RELEASE_RADAR or
                    (v_ego < STOP_GAP_V_HI and d_exp is not None and d_exp < STOP_GAP_NEAR_D and d - d_exp > STOP_GAP_SAME_D)))
    confirmed = lead_confirmed(lead) and not other_still
    new_lead = confirmed and self.d_radar is not None and self.d_radar - d > STOP_GAP_NEW_LEAD_STEP
    if new_lead:
      self.reset()            # cut-in / another vehicle nearer (also after a hold): it starts from 0
    if v_ego >= STOP_GAP_V_HI:
      self.near_loss = False
    excess = 0.0
    if confirmed:
      self.d_radar, self.v_radar = d, v_lead
      self.held, self.t_held, self.hold_drift = False, 0.0, 0.0
      if v_lead < STOP_GAP_HOLD_MOVING_V and d < STOP_GAP_HOLD_D:   # S3a: a sample of this near, slow vehicle
        d_r = self.d_recent()
        # (a single sample more than STOP_GAP_SAME_D nearer, or the one that reset the slot as a new lead, is not remembered:
        # review round 3, should-fix 2)
        if not new_lead and (d_r is None or d >= d_r - STOP_GAP_SAME_D):
          self.recent.append([0.0, self.travel + d])
        if self.p_hold is not None and abs(d - self.d_hold()) <= STOP_GAP_SAME_D:
          self.p_hold = min(self.p_hold, self.travel + d)
          if v_lead >= STOP_GAP_ANCHOR_V_CRAWL:   # it moves by its own radar speed (a slide between still vehicles does not)
            self.t_anchor_ok += self.dt
          if self.t_anchor_ok >= STOP_GAP_ANCHOR_KEEP_S:
            self.p_hold = None        # seen as the same vehicle long enough after the release: the 0.5 s window takes over
        else:                         # (review round 3, should-fix 1: a small speed bias no longer adds up into a lasting hold)
          self.t_anchor_ok = 0.0
      else:
        self.recent, self.p_hold = [], None    # a moving or far lead: nothing to remember
    else:
      if not self.held and self.d_radar is not None and self.v_radar < STOP_GAP_HOLD_V_LEAD and self.d_radar < STOP_GAP_HOLD_D \
         and v_ego < STOP_GAP_V_HI:
        self.held, self.t_held, self.hold_drift, self.t_anchor_ok = True, 0.0, 0.0, 0.0
        if other_still and d_exp is not None:
          self.d_radar = min(self.d_radar, d_exp)    # S3a: the queue's farther vehicle started it: hold the nearest expected position
        self.p_hold = self.travel + self.d_radar
      if self.held:
        self.t_held += self.dt
        radar_only = radar_sample      # radard's low-speed radar-only pick (or a still farther radar vehicle): a radar distance
        if radar_only and d - self.d_radar <= STOP_GAP_HOLD_RELEASE_RADAR:
          self.d_radar = min(self.d_radar, d)              # a nearer radar distance tightens the hold
        e = d - self.d_radar
        # the car has reached the held position (the driver drove on with the gas): nothing stands there; release, so that no
        # obstacle is placed at or behind the car
        moving_away = radar_only and e > STOP_GAP_HOLD_RELEASE_RADAR and v_lead >= STOP_GAP_HOLD_MOVING_V
        if v_ego >= STOP_GAP_V_HI or moving_away or self.d_radar < STOP_GAP_HOLD_PASSED_D:
          self.held, self.d_radar = False, None    # released: the reading is used as today
        else:
          excess = max(0.0, e)
          if self.t_held > STOP_GAP_NEAR_LOSS_S:
            self.near_loss = True
      if self.d_radar is None:
        self.p_hold, self.recent = None, []
    car_stopped = (v_ego < STOP_GAP_V_STOPPED or bool(standstill) or
                   (v_meas is not None and float(v_meas) < STOP_GAP_V_STOPPED))   # S3a: measured speed / standstill as well
    stopped = car_stopped and v_lead < STOP_GAP_V_STILL
    if confirmed:
      target = 0.0 if self.near_loss else stop_gap_shift_target(v_ego, stop_distance)
      if v_ego < STOP_GAP_V_STILL or (x_obstacle_now - (desired_now - self.shift)) < -STOP_GAP_GROW_TOL:
        target = min(target, self.shift)   # standstill, or behind its plan: no growth
      if stopped:
        target = min(target, max(0.0, desired_now + STOP_GAP_STAND_MARGIN - x_obstacle_now))
      down = STOP_GAP_RATE_DOWN
    else:
      target = 0.0
      down = STOP_GAP_RATE_DOWN_UNCONFIRMED
    self.shift = float(np.clip(target, self.shift - down * self.dt, self.shift + STOP_GAP_RATE_UP * self.dt))
    self.offset = self.shift - excess
    return self.offset
