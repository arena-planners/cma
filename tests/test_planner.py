from __future__ import annotations

import numpy as np
import pytest
import torch

import planner
from model_cma import CMAPolicy

_CPU = torch.device("cpu")
_VOCAB = planner.Vocab(["<pad>", "<unk>", "go", "to", "the", "door"], pad_index=0, unk_index=1, max_length=200)


def _choose(policy: CMAPolicy, action: int) -> None:
    with torch.no_grad():
        policy.action_distribution.linear.weight.zero_()
        policy.action_distribution.linear.bias.copy_(torch.nn.functional.one_hot(torch.tensor(action), 4) * 10.0)


@pytest.fixture
def cma(policy: CMAPolicy) -> planner.Cma:
    original = {k: v.clone() for k, v in policy.action_distribution.state_dict().items()}
    yield planner.Cma(policy, _VOCAB, _CPU)
    policy.action_distribution.load_state_dict(original)


@pytest.fixture
def features(rgb: np.ndarray, depth_m: np.ndarray) -> dict:
    return {"rgb": rgb, "depth": depth_m, "robot_pose": np.zeros(3)}


def test_depth_normalizes_like_habitat():
    depth = np.array([[-1.0, 0.0, 5.0, 10.0, 20.0, np.nan, np.inf, -np.inf]], dtype=np.float32)
    out = planner.normalize_depth(depth)
    assert out.shape == (1, 8, 1)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[..., 0], [[0.0, 0.0, 0.5, 1.0, 1.0, 0.0, 1.0, 0.0]])


def test_depth_millimeters_scale_to_meters():
    out = planner.normalize_depth(np.array([[0, 2500, 10000, 65535]], dtype=np.uint16))
    np.testing.assert_allclose(out[..., 0], [[0.0, 0.25, 1.0, 1.0]])


def test_depth_with_channel_axis_keeps_shape():
    assert planner.normalize_depth(np.full((256, 256, 1), 3.0, dtype=np.float32)).shape == (256, 256, 1)


def test_reset_without_goal_stands_still_without_running_the_model(cma: planner.Cma, features: dict):
    cma.reset(None)
    assert cma.step(features) == planner.Step()
    assert not cma.rnn_states.any()
    assert not cma.masks.any()


def test_empty_instruction_stands_still(cma: planner.Cma, features: dict):
    cma.reset({"instruction": " , ? "})
    assert cma.tokens is None
    assert cma.step(features) == planner.Step()


@pytest.mark.parametrize("missing", ["rgb", "depth"])
def test_missing_sensor_stands_still(cma: planner.Cma, features: dict, missing: str):
    cma.reset({"instruction": "go to the door"})
    assert cma.step({**features, missing: None}) == planner.Step()
    assert not cma.masks.any()


@pytest.mark.parametrize(("action", "command"), [(1, "forward"), (2, "left"), (3, "right")])
def test_actions_map_to_commands(cma: planner.Cma, features: dict, action: int, command: str):
    _choose(cma.policy, action)
    cma.reset({"instruction": "go to the door", "signal": "arrived"})
    assert cma.step(features) == planner.Step(command=command)
    assert cma.prev_actions.item() == action
    assert cma.masks.all()
    assert cma.rnn_states.any()


def test_rgba_frames_drop_alpha(cma: planner.Cma, features: dict):
    _choose(cma.policy, 1)
    cma.reset({"instruction": "go to the door"})
    rgba = np.concatenate([features["rgb"], np.full((224, 224, 1), 255, dtype=np.uint8)], axis=-1)
    assert cma.step({**features, "rgb": rgba}) == planner.Step(command="forward")


def test_wrong_image_size_is_an_error(cma: planner.Cma, features: dict):
    cma.reset({"instruction": "go to the door"})
    with pytest.raises(ValueError, match="rgb shape"):
        cma.step({**features, "rgb": np.zeros((96, 96, 3), dtype=np.uint8)})


@pytest.mark.parametrize(("state", "expected"), [({"signal": "arrived"}, "arrived"), ({}, "")])
def test_stop_latches_and_signals_only_when_asked(cma: planner.Cma, features: dict, state: dict, expected: str):
    _choose(cma.policy, planner.STOP)
    cma.reset({"instruction": "go to the door", **state})
    assert cma.step(features) == planner.Step(signal=expected)
    rnn, prev = cma.rnn_states.clone(), cma.prev_actions.clone()
    _choose(cma.policy, 1)
    for _ in range(3):
        assert cma.step(features) == planner.Step(signal=expected)
    assert torch.equal(cma.rnn_states, rnn)
    assert torch.equal(cma.prev_actions, prev)


def test_reset_clears_latch_and_recurrent_state(cma: planner.Cma, features: dict):
    _choose(cma.policy, planner.STOP)
    cma.reset({"instruction": "go to the door", "signal": "arrived"})
    cma.step(features)
    cma.reset({"instruction": "go to the door"})
    assert not cma.stopped
    assert cma.signal == ""
    assert not cma.rnn_states.any()
    assert cma.prev_actions.item() == 0
    assert not cma.masks.any()
    _choose(cma.policy, 2)
    assert cma.step(features) == planner.Step(command="left")


def test_steps_are_deterministic(cma: planner.Cma, features: dict):
    runs = []
    for _ in range(2):
        cma.reset({"instruction": "go to the door"})
        runs.append([cma.forward(features["rgb"], planner.normalize_depth(features["depth"])) for _ in range(3)])
    for a, b in zip(*runs, strict=True):
        torch.testing.assert_close(a, b)


def test_missing_weights_name_the_fetch_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="arena feature planners add cma"):
        planner.load_policy(tmp_path / "cma_pm_da_aug.pt", _CPU)
