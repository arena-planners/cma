# Attribution

## Code

`model_cma.py` is adapted from two MIT-licensed repositories.

- VLN-CE, commit 729d141 (2025-01-07), https://github.com/jacobkrantz/VLN-CE:
  `vlnce_baselines/models/cma_policy.py` (`CMANet`, `CMAPolicy`), `vlnce_baselines/models/policy.py` (`ILPolicy`),
  `vlnce_baselines/models/encoders/instruction_encoder.py`, `vlnce_baselines/models/encoders/resnet_encoders.py`.
- habitat-lab v0.1.7 (commit d6ed1c0), https://github.com/facebookresearch/habitat-lab:
  `habitat_baselines/rl/models/rnn_state_encoder.py`, `habitat_baselines/rl/ddppo/policy/resnet.py`,
  `habitat_baselines/rl/ddppo/policy/resnet_policy.py` (`ResNetEncoder`), `habitat_baselines/utils/common.py`
  (`CategoricalNet`, `CustomFixedCategorical`).

The module tree, parameter and buffer names and shapes are those of VLN-CE's `CMAPolicy` for the CMA_PM_DA_Aug config,
so its `state_dict()` loads strictly. Changes against upstream:

- The yacs `MODEL` config is a `SimpleNamespace` holding the CMA_PM_DA_Aug values (`default.py` merged with
  `r2r_baselines/cma_pm_da_aug_tune.yaml`), and the gym observation space is the fixed 256x256x1 depth shape.
- No pretrained weights are loaded at construction: the RGB ResNet50 is built with torchvision `weights=None` instead
  of `pretrained=True`, the word embedding is a frozen `nn.Embedding` instead of `nn.Embedding.from_pretrained` on the
  GloVe file, and the DD-PPO depth checkpoint load is gone. The checkpoint carries all of these tensors.
- Inference-only paths: the RNN encoders keep the single-step forward (no packed rollout sequences), the progress
  monitor's training loss, the precomputed `rgb_features`/`depth_features` inputs, the RxR instruction input,
  `ILPolicy.build_distribution` with its training stubs, and the unused ResNet variants are dropped. The
  progress-monitor layer stays for `state_dict` parity.
- RNN masks are `torch.bool`, current torch rejects the `uint8` condition of upstream's inference loop in `torch.where`.

`planner.py` ports habitat's `VocabDict.tokenize_and_index` (`habitat/datasets/utils.py`) with `keep=("'s",)`, which
reproduces the `instruction_tokens` of every R2R-VLNCE v1-3 val_unseen episode, and the per-step state handling of
`BaseVLNCETrainer.inference` (`vlnce_baselines/common/base_il_trainer.py`).

## Weights and vocabulary

`model/cma_pm_da_aug.pt` is VLN-CE's released CMA_PM_DA_Aug checkpoint, re-saved as a tensor-only `state_dict`.
`model/r2r_vocab.json` is the `instruction_vocab` of the R2R_VLNCE_v1-3_preprocessed dataset. Both derive from
Matterport3D and are distributed under CC BY-NC-SA 3.0 US and the Matterport3D Terms of Use
(http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf), for non-commercial academic use only.

Cite:

```bibtex
@inproceedings{krantz_vlnce_2020,
  title={Beyond the Nav-Graph: Vision and Language Navigation in Continuous Environments},
  author={Jacob Krantz and Erik Wijmans and Arjun Majundar and Dhruv Batra and Stefan Lee},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2020}
}
```

## VLN-CE license

```
MIT License

Copyright (c) 2020 Jacob Krantz, Erik Wijmans, Arjun Majumdar, Dhruv Batra,
Stefan Lee

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## habitat-lab license

```
MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
