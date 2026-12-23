"""
Inster: the PMV2 lead output through the whole car path, decoded from bytes (inster-dev results/2026-12-23_lead_parser_fix).

PMV2 (Pop Model v2, the bundle the car runs) has a 144-value `lead` slice (driving_vision.onnx output_slices: lead 917:1061,
lead_prob 1061:1064) = 72 means (3 leads x 6 t x [x, y, v, a]) then 72 log-stds. Before sunnypilot 8c35e9a54 the parser split it as
3 x [24 | 24], so leadsV3[0].xStd / vStd held exp(lead 1's x / v means), clipped at e^11, and leadsV3[1] held the +4 s lead
(inster-dev results/2026-12-18_leadsv3_std). These tests feed a PMV2-sized vision and policy output through Parser and
fill_model_msg, serialise modelV2 to bytes, decode it and check every leadsV3 field, then radard's matcher on the decoded message.
"""
import numpy as np

from openpilot.cereal import log, messaging
from openpilot.selfdrive.controls.radard import KalmanParams, Track, match_vision_to_track, RADAR_TO_CAMERA
from openpilot.sunnypilot.modeld_v2.constants import Meta, ModelConstants
from openpilot.sunnypilot.modeld_v2.fill_model_msg import PublishState, fill_model_msg
from openpilot.sunnypilot.modeld_v2.parse_model_outputs import Parser, sigmoid

# PMV2 output slices (onnx metadata of driving_vision.onnx / driving_policy.onnx, bundle PMV2)
VISION_SLICES = {'meta': (0, 55), 'desire_pred': (55, 87), 'pose': (87, 99), 'wide_from_device_euler': (99, 105),
                 'road_transform': (105, 117), 'lane_lines': (117, 645), 'lane_lines_prob': (645, 653), 'road_edges': (653, 917),
                 'lead': (917, 1061), 'lead_prob': (1061, 1064), 'hidden_state': (1064, 1576)}
POLICY_SLICES = {'plan': (0, 990), 'desire_state': (990, 998)}

N_LEAD, N_T, W = ModelConstants.LEAD_MHP_SELECTION, ModelConstants.LEAD_TRAJ_LEN, ModelConstants.LEAD_WIDTH


def truth():
  """Means far above the old clip (x 30-70 m, v 15-27 m/s) and distinct log-stds per lead, t and field."""
  mu = np.zeros((N_LEAD, N_T, W), np.float32)
  ls = np.zeros((N_LEAD, N_T, W), np.float32)
  for i in range(N_LEAD):
    for k in range(N_T):
      mu[i, k] = [30.0 + 10.0 * i + 2.0 * k, 0.4 - 0.1 * i, 15.0 + 4.0 * i + 0.5 * k, 0.3 - 0.2 * i]
      ls[i, k] = [0.1 * (i + 1) + 0.01 * k, -1.0 - 0.1 * i, -0.5 - 0.1 * i, -1.5 + 0.05 * k]
  logits = np.array([2.0, 1.0, -0.5], np.float32)
  return mu, ls, logits


def model_msg_from_bytes(mu, ls, logits):
  vision = np.zeros(1576, np.float32)
  vision[917:1061] = np.concatenate([mu.ravel(), ls.ravel()])
  vision[1061:1064] = logits
  policy = np.zeros(998, np.float32)
  parser = Parser()
  outs = parser.parse_vision_outputs({k: vision[np.newaxis, a:b] for k, (a, b) in VISION_SLICES.items()})
  outs.update(parser.parse_policy_outputs({k: policy[np.newaxis, a:b] for k, (a, b) in POLICY_SLICES.items()}))
  base, ext = messaging.new_message('drivingModelData'), messaging.new_message('modelV2')
  action = log.ModelDataV2.Action.new_message()
  fill_model_msg(base, ext, outs, action, PublishState(), 1, 1, 1, 0.0, 0, 0.0, True, Meta)
  return messaging.log_from_bytes(ext.to_bytes()).modelV2


def test_pmv2_lead_fields_from_bytes():
  mu, ls, logits = truth()
  md = model_msg_from_bytes(mu, ls, logits)
  assert len(md.leadsV3) == 3
  for i, lead in enumerate(md.leadsV3):
    for j, f in enumerate(('x', 'y', 'v', 'a')):
      np.testing.assert_array_equal(np.array(getattr(lead, f), np.float32), mu[i, :, j])
      np.testing.assert_allclose(np.array(getattr(lead, f + 'Std'), np.float32), np.exp(ls[i, :, j]), rtol=1e-6)
    assert lead.prob == float(sigmoid(logits[i]))
    assert lead.probTime == ModelConstants.LEAD_T_OFFSETS[i]
    assert list(lead.t) == ModelConstants.LEAD_T_IDXS
  # nothing at the old clip e^11, and lead 1 (+2 s) is lead 1, not the +4 s lead
  assert max(max(lead.xStd) for lead in md.leadsV3) < 5.0
  assert md.leadsV3[1].x[0] == 40.0 and md.leadsV3[2].x[0] == 50.0


def test_radard_match_uses_distance_with_pmv2_stds():
  # two radar tracks at the lead's lateral position: A at the camera's distance and speed, but 0.6 m off laterally; B exactly on
  # the camera's lateral position but 8 m farther. With real stds (xStd ~1.1 m, yStd ~0.37 m) A wins on distance; with the old
  # parse (xStd = e^11 = 59874 m, vStd = e^11) only the lateral term counted: B was picked, failed radard's distance sanity gate,
  # and the lead fell back to the camera alone (match None).
  mu, ls, logits = truth()
  lead = model_msg_from_bytes(mu, ls, logits).leadsV3[0]
  v_ego = 12.0
  kp = KalmanParams(0.05)
  d0, y0, v_rel = float(lead.x[0]) - RADAR_TO_CAMERA, -float(lead.y[0]), float(lead.v[0]) - v_ego
  tracks = {1: Track(1, v_ego + v_rel, kp), 2: Track(2, v_ego + v_rel, kp)}
  tracks[1].update(d0, y0 + 0.6, v_rel, v_ego + v_rel)
  tracks[2].update(d0 + 8.0, y0, v_rel, v_ego + v_rel)
  assert match_vision_to_track(v_ego, lead, tracks) is tracks[1]


def test_old_mhp_lead_size_unchanged():
  # 102 values = 2 hypotheses x (48 + 3 selection weights): still parsed as MHP (older models)
  outs = Parser().parse_outputs({'lead': np.zeros((1, 102), np.float32)})
  assert outs['lead'].shape == (1, N_LEAD, N_T, W)
  assert outs['lead_stds'].shape == (1, N_LEAD, N_T, W)
