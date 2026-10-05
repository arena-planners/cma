from __future__ import annotations

import collections

import numpy as np
import pytest
import torch

from model_cma import CMAPolicy
from planner import _VOCAB as VOCAB
from planner import _WEIGHTS as WEIGHTS
from planner import Cma, Vocab, load_policy

_PREFIX_KEYS = {
    "net._scale": 1,
    "net.instruction_encoder": 9,
    "net.depth_encoder": 163,
    "net.rgb_encoder": 319,
    "net.prev_action_embedding": 1,
    "net.rgb_linear": 2,
    "net.depth_linear": 2,
    "net.state_encoder": 4,
    "net.rgb_kv": 2,
    "net.depth_kv": 2,
    "net.state_q": 2,
    "net.text_k": 2,
    "net.text_q": 2,
    "net.second_state_compress": 2,
    "net.second_state_encoder": 4,
    "net.progress_monitor": 2,
    "action_distribution.linear": 2,
}

_SHAPES = {
    "net.instruction_encoder.embedding_layer.weight": (2504, 50),
    "net.instruction_encoder.encoder_rnn.weight_ih_l0": (512, 50),
    "net.instruction_encoder.encoder_rnn.weight_hh_l0_reverse": (512, 128),
    "net.depth_encoder.visual_encoder.backbone.conv1.0.weight": (32, 1, 7, 7),
    "net.depth_encoder.visual_encoder.backbone.layer4.2.convs.6.weight": (1024, 256, 1, 1),
    "net.depth_encoder.visual_encoder.compression.0.weight": (128, 1024, 3, 3),
    "net.depth_encoder.spatial_embeddings.weight": (16, 64),
    "net.rgb_encoder.cnn.0.weight": (64, 3, 7, 7),
    "net.rgb_encoder.cnn.7.2.bn3.running_var": (2048,),
    "net.rgb_encoder.cnn.7.2.bn3.num_batches_tracked": (),
    "net.rgb_encoder.spatial_embeddings.weight": (16, 64),
    "net.prev_action_embedding.weight": (5, 32),
    "net.rgb_linear.2.weight": (256, 2112),
    "net.depth_linear.1.weight": (128, 3072),
    "net.state_encoder.rnn.weight_ih_l0": (1536, 416),
    "net.rgb_kv.weight": (512, 2112, 1),
    "net.depth_kv.weight": (384, 192, 1),
    "net.state_q.weight": (256, 512),
    "net.text_k.weight": (256, 256, 1),
    "net.text_q.weight": (256, 256),
    "net._scale": (),
    "net.second_state_compress.0.weight": (512, 1184),
    "net.second_state_encoder.rnn.weight_hh_l0": (1536, 512),
    "net.progress_monitor.weight": (1, 512),
    "action_distribution.linear.weight": (4, 512),
    "action_distribution.linear.bias": (4,),
}


def _observations(rgb: np.ndarray, depth_m: np.ndarray) -> dict[str, torch.Tensor]:
    tokens = torch.zeros(1, 200, dtype=torch.long)
    tokens[0, :12] = torch.arange(100, 112)
    depth = np.clip(depth_m, 0.0, 10.0)[..., None] / 10.0
    return {
        "instruction": tokens,
        "rgb": torch.from_numpy(rgb).unsqueeze(0),
        "depth": torch.from_numpy(depth.astype(np.float32)).unsqueeze(0),
    }


def test_state_dict_matches_vlnce_cma_policy(policy: CMAPolicy):
    state = policy.state_dict()
    counts = collections.Counter(next(p for p in _PREFIX_KEYS if k == p or k.startswith(p + ".")) for k in state)
    assert dict(counts) == _PREFIX_KEYS
    assert {k: tuple(state[k].shape) for k in _SHAPES} == _SHAPES
    assert sum(v.numel() for v in state.values()) == 36_909_195
    assert state["net._scale"].item() == pytest.approx(1.0 / 16.0)


def test_state_dict_round_trips_strictly_through_weights_only_load(policy: CMAPolicy, tmp_path):
    path = tmp_path / "cma.pt"
    torch.save(policy.state_dict(), path)
    reloaded = CMAPolicy()
    reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    for key, value in policy.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key


def test_forward_yields_four_logits_and_two_gru_states(policy: CMAPolicy, rgb: np.ndarray, depth_m: np.ndarray):
    obs = _observations(rgb, depth_m)
    rnn = torch.zeros(1, policy.net.num_recurrent_layers, 512)
    prev = torch.zeros(1, 1, dtype=torch.long)
    mask = torch.zeros(1, 1, dtype=torch.bool)
    with torch.inference_mode():
        features, rnn_out = policy.net(obs, rnn, prev, mask)
        logits = policy.action_distribution(features).logits
        action, rnn_act = policy.act(obs, rnn, prev, mask, deterministic=True)
    assert policy.net.num_recurrent_layers == 2
    assert features.shape == (1, 512)
    assert logits.shape == (1, 4)
    assert rnn_out.shape == (1, 2, 512)
    assert torch.isfinite(logits).all()
    assert rnn_out.abs().sum() > 0
    assert action.item() == logits.argmax().item()
    assert torch.equal(rnn_act, rnn_out)


def test_masked_step_ignores_incoming_recurrent_state(policy: CMAPolicy, rgb: np.ndarray, depth_m: np.ndarray):
    obs = _observations(rgb, depth_m)
    prev = torch.zeros(1, 1, dtype=torch.long)
    mask = torch.zeros(1, 1, dtype=torch.bool)
    with torch.inference_mode():
        fresh, _ = policy.net(obs, torch.zeros(1, 2, 512), prev, mask)
        stale, _ = policy.net(obs, torch.randn(1, 2, 512), prev, mask)
    torch.testing.assert_close(fresh, stale)


@pytest.mark.skipif(not WEIGHTS.is_file(), reason=f"no checkpoint at {WEIGHTS}, fetch the cma weights")
def test_released_checkpoint_loads_strictly_and_acts(rgb: np.ndarray, depth_m: np.ndarray):
    planner = Cma(load_policy(WEIGHTS, torch.device("cpu")), Vocab.load(VOCAB), torch.device("cpu"))
    instruction = "Exit the bedroom and turn left. Walk straight passing the gray couch and stop near the rug."
    planner.reset({"instruction": instruction, "signal": "arrived"})
    steps = [planner.step({"rgb": rgb, "depth": depth_m}) for _ in range(3)]
    assert all(step.command in {"forward", "left", "right"} or step.signal == "arrived" for step in steps)
