from __future__ import annotations

import gzip
import json
import pathlib

import pytest

import planner

_VAL_UNSEEN = pathlib.Path("/home/arena/tmp/vla/cma-src/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz")


@pytest.fixture(scope="module")
def vocab() -> planner.Vocab:
    if not planner._VOCAB.is_file():
        pytest.skip(f"vocabulary missing at {planner._VOCAB}, run `arena feature planners add cma`")
    return planner.Vocab.load(planner._VOCAB)


def test_vocab_matches_r2r_conventions(vocab: planner.Vocab):
    assert len(vocab.itos) == 2504
    assert (vocab.itos[vocab.pad_index], vocab.itos[vocab.unk_index]) == ("<pad>", "<unk>")
    assert vocab.max_length == 200


def test_tokens_reproduce_every_val_unseen_episode(vocab: planner.Vocab):
    if not _VAL_UNSEEN.is_file():
        pytest.skip(f"R2R_VLNCE_v1-3_preprocessed val_unseen split missing at {_VAL_UNSEEN}")
    with gzip.open(_VAL_UNSEEN, "rt") as fh:
        episodes = json.load(fh)["episodes"]
    assert len(episodes) == 1839
    mismatched = [
        e["episode_id"]
        for e in episodes
        if vocab.tokenize(e["instruction"]["instruction_text"]) != e["instruction"]["instruction_tokens"]
    ]
    assert mismatched == []


def test_possessive_splits_and_punctuation_drops(vocab: planner.Vocab):
    ids = vocab.tokenize("Walk to the Kitchen's door, then stop?")
    words = [vocab.itos[i] for i in ids if i != vocab.pad_index]
    assert words == ["walk", "to", "the", "kitchen", "'", "s", "door", "then", "stop"]


def test_unknown_words_map_to_unk_and_long_text_truncates(vocab: planner.Vocab):
    assert vocab.tokenize("zzqx")[:2] == [vocab.unk_index, vocab.pad_index]
    ids = vocab.tokenize("go " * 250)
    assert len(ids) == 200
    assert vocab.pad_index not in ids


def test_unknown_lists_each_missing_word_once_in_order(vocab: planner.Vocab):
    assert vocab.unknown("Walk to the zzqx, then the pharmacy and the zzqx.") == ["zzqx", "pharmacy"]
    assert vocab.unknown("Walk through the hallway, then take the first door on your left.") == []
