"""VLN-CE CMA (CMA_PM_DA_Aug) wrapper for the arena_planners bridge."""

from __future__ import annotations

import json
import logging
import pathlib
import re

import numpy as np
import torch
from arena_planners.sdk import Step, load_manifest, main_loop

from model_cma import DEPTH_SHAPE, RGB_SHAPE, CMAPolicy

_DIR = pathlib.Path(__file__).parent
_WEIGHTS = _DIR / "model" / "cma_pm_da_aug.pt"
_VOCAB = _DIR / "model" / "r2r_vocab.json"
_FETCH_HINT = "run `arena feature planners add cma` (or `python -m arena_planners fetch cma`)"

_SENTENCE_SPLIT = re.compile(r"([^\w-]+)")
_KEEP = ("'s",)
_REMOVE = (",", "?")

_MAX_DEPTH_M = 10.0
_DEPTH_MM_PER_M = 1000.0

STOP = 0
COMMANDS: dict[int, str] = {1: "forward", 2: "left", 3: "right"}

_log = logging.getLogger("cma")


class Vocab:
    """R2R instruction vocabulary as exported from VLN-CE's dataset `instruction_vocab`."""

    def __init__(self, itos: list[str], pad_index: int, unk_index: int, max_length: int) -> None:
        self.itos = itos
        self.stoi = {word: index for index, word in enumerate(itos)}
        self.pad_index = pad_index
        self.unk_index = unk_index
        self.max_length = max_length

    @classmethod
    def load(cls, path: pathlib.Path) -> Vocab:
        with open(path) as fh:
            data = json.load(fh)
        return cls(data["itos"], int(data["pad_index"]), int(data["unk_index"]), int(data["max_length"]))

    def words(self, text: str) -> list[str]:
        """Habitat's `VocabDict.tokenize`: lowercased words and punctuation runs."""
        sentence = text.lower()
        for token in _KEEP:
            sentence = sentence.replace(token, " " + token)
        for token in _REMOVE:
            sentence = sentence.replace(token, "")
        return [w.strip() for w in _SENTENCE_SPLIT.split(sentence) if w.strip()]

    def tokenize(self, text: str) -> list[int]:
        """Habitat's `VocabDict.tokenize_and_index`, padded or truncated to `max_length`."""
        ids = [self.stoi.get(w, self.unk_index) for w in self.words(text)][: self.max_length]
        return ids + [self.pad_index] * (self.max_length - len(ids))

    def unknown(self, text: str) -> list[str]:
        """Words of `text` the vocabulary lacks, each once, in order."""
        return list(dict.fromkeys(w for w in self.words(text) if w not in self.stoi))


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    """Habitat's normalized depth `(H, W, 1)` in [0, 1] from meters (float) or millimeters (uint16)."""
    arr = np.asarray(depth)
    meters = arr.astype(np.float32) / _DEPTH_MM_PER_M if arr.dtype == np.uint16 else arr.astype(np.float32)
    meters = np.nan_to_num(meters, nan=0.0, posinf=_MAX_DEPTH_M, neginf=0.0)
    out = np.clip(meters, 0.0, _MAX_DEPTH_M) / _MAX_DEPTH_M
    return out.reshape(*out.shape[:2], 1)


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_policy(path: pathlib.Path, device: torch.device) -> CMAPolicy:
    if not path.is_file():
        raise FileNotFoundError(f"cma weights missing at {path}, {_FETCH_HINT}")
    policy = CMAPolicy()
    counters = {key: value for key, value in policy.state_dict().items() if key.endswith("num_batches_tracked")}
    state = counters | torch.load(path, map_location=device, weights_only=True)
    policy.load_state_dict(state, strict=True)
    return policy.to(device).eval()


class Cma:
    def __init__(self, policy: CMAPolicy, vocab: Vocab, device: torch.device) -> None:
        self.policy = policy.to(device).eval()
        self.vocab = vocab
        self.device = device
        self._num_layers = policy.net.num_recurrent_layers
        self._hidden_size = policy.net.output_size
        self._warned: set[str] = set()
        self.reset(None)

    def reset(self, initial_state: dict | None) -> None:
        self.tokens: torch.Tensor | None = None
        self.signal = ""
        self.stopped = False
        self.rnn_states = torch.zeros(1, self._num_layers, self._hidden_size, device=self.device)
        self.prev_actions = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.masks = torch.zeros(1, 1, dtype=torch.bool, device=self.device)
        if initial_state is None:
            return
        self.signal = str(initial_state.get("signal", ""))
        instruction = str(initial_state.get("instruction", ""))
        unknown = self.vocab.unknown(instruction)
        if unknown:
            self._warn_once(
                f"unknown {unknown}",
                f"cma: instruction words outside the R2R vocabulary read as <unk>: {', '.join(unknown)}",
            )
        ids = self.vocab.tokenize(instruction)
        if any(i != self.vocab.pad_index for i in ids):
            self.tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        else:
            self._warn_once("empty", "cma: no instruction tokens for this episode, standing still")

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            _log.warning(msg)

    def _stopped_step(self) -> Step:
        return Step(signal=self.signal) if self.signal else Step()

    @torch.inference_mode()
    def forward(self, rgb: np.ndarray, depth: np.ndarray) -> torch.Tensor:
        """Action logits `(1, 4)` for one tick, advancing the recurrent state."""
        assert self.tokens is not None
        observations = {
            "instruction": self.tokens,
            "rgb": torch.from_numpy(np.ascontiguousarray(rgb)).unsqueeze(0).to(self.device),
            "depth": torch.from_numpy(depth).unsqueeze(0).to(self.device),
        }
        features, self.rnn_states = self.policy.net(observations, self.rnn_states, self.prev_actions, self.masks)
        logits = self.policy.action_distribution(features).logits
        self.prev_actions = logits.argmax(dim=-1, keepdim=True)
        self.masks = torch.ones_like(self.masks)
        return logits

    def step(self, features: dict) -> Step:
        if self.stopped:
            return self._stopped_step()
        if self.tokens is None:
            return Step()
        rgb, depth = features.get("rgb"), features.get("depth")
        if rgb is None or depth is None or np.asarray(rgb).size == 0 or np.asarray(depth).size == 0:
            self._warn_once("sensors", "cma: rgb or depth missing, standing still")
            return Step()
        rgb = np.asarray(rgb)[..., :3]
        if rgb.shape != RGB_SHAPE:
            raise ValueError(f"cma: rgb shape {rgb.shape}, expected {RGB_SHAPE}")
        depth = normalize_depth(depth)
        if depth.shape != DEPTH_SHAPE:
            raise ValueError(f"cma: depth shape {depth.shape}, expected {DEPTH_SHAPE}")
        action = int(self.forward(rgb.astype(np.uint8, copy=False), depth).argmax())
        if action == STOP:
            self.stopped = True
            return self._stopped_step()
        return Step(command=COMMANDS[action])


_planner: Cma | None = None


def on_init(config: dict) -> None:
    global _planner
    device = select_device(str(config.get("device", "auto")))
    if not _VOCAB.is_file():
        raise FileNotFoundError(f"cma vocabulary missing at {_VOCAB}, {_FETCH_HINT}")
    _planner = Cma(load_policy(_WEIGHTS, device), Vocab.load(_VOCAB), device)
    _log.warning("cma: loaded on %s", device)


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    assert _planner is not None
    _planner.reset(initial_state)


def step(features: dict) -> Step:
    assert _planner is not None
    return _planner.step(features)


if __name__ == "__main__":
    logging.basicConfig()
    manifest = load_manifest(_DIR / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset, on_init=on_init)
