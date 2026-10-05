# cma

The Cross-Modal Attention baseline of VLN-CE (CMA_PM_DA_Aug, Krantz et al., ECCV 2020, "Beyond the Nav-Graph") behind
the arena_planners bridge. It follows a natural-language instruction from egocentric RGB and depth alone, without a goal
pose, and picks one discrete action per tick: `STOP`, `MOVE_FORWARD`, `TURN_LEFT` or `TURN_RIGHT`. The policy is
recurrent and deterministic (argmax), as in VLN-CE's inference.

```sh
arena feature planners add cma
arena launch sim:=gazebo robot:=jackal[camera=vln_rgbd] robot.planner:=cma robot.mobile.goal:=instruction
```

`robot.planner:=cma` selects `robot.mobile:=vla`. The planner accepts the instruction only (`goal_inputs:
[instruction]`), so `robot.mobile.goal:=instruction` is also the default.

## Inputs

| Datasource | Topic (jackal `camera=vln_rgbd`) | Model input |
|---|---|---|
| `rgb` (`image` sensor) | `vln_camera/image` | 224x224 RGB, uint8, not ImageNet-normalized (`normalize_rgb: False` upstream) |
| `depth` (`depth` sensor) | `vln_camera/depth_image` | 256x256, `clip(depth_m, 0, 10) / 10`, NaN as 0, +inf as 1 |
| instruction | from the goal | habitat's R2R tokenizer, 2504-word vocabulary, padded to 200 |

The bridge resizes both images. Depth arrives in meters (`32FC1`) or millimeters (`16UC1`). VLN-CE trained in
Matterport3D scenes with both cameras at 90 degrees HFOV, 1.25 m above the floor.

## Primitives

The planner returns discrete commands (`action_type: discrete`) and the bridge executes each as a motion primitive:

| Model action | Command | Primitive |
|---|---|---|
| `MOVE_FORWARD` | `forward` | 0.25 m straight ahead |
| `TURN_LEFT` | `left` | 15 degrees counterclockwise |
| `TURN_RIGHT` | `right` | 15 degrees clockwise |
| `STOP` | none | ends the episode for the planner |

The primitive sizes are VLN-CE's `FORWARD_STEP_SIZE` and `TURN_ANGLE`.

On `STOP` the planner latches: it stops calling the model and, for a goto phase with `signal: arrived`, keeps sending
`arrived` until the next reset. Without an expected signal it stands still. Before an instruction arrives (a reset
without a goal) or with an instruction that tokenizes to nothing, the planner stands still without running the model.

Instructions come from the scenario, per goto phase:

```yaml
robots:
  - start: [1.0, 1.0, 0.0]
    phases:
      - goto: [8.0, 8.0, 0.0]
        instruction: walk past the sofa and stop at the door to the kitchen
        signal: arrived
```

The goal pose decides success but never reaches the planner.

## Config

Set in `planner.yaml > config`, override per launch with `robot.mobile.config.<key>:=<value>`.

| Key | Default | Effect |
|---|---|---|
| `device` | `auto` | Torch device, `auto` picks CUDA when available. |

## Weights and license

`arena feature planners add cma` fetches `model/cma_pm_da_aug.pt` (VLN-CE's released checkpoint as a tensor-only
`state_dict`) and `model/r2r_vocab.json`. Both are derived from Matterport3D and distributed under CC BY-NC-SA 3.0 US
and the [Matterport3D Terms of Use](http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf), for non-commercial academic use
only. The code is MIT, see LICENSE and ATTRIBUTION.md. Cite Krantz et al. 2020 when using this planner:

```bibtex
@inproceedings{krantz_vlnce_2020,
  title={Beyond the Nav-Graph: Vision and Language Navigation in Continuous Environments},
  author={Jacob Krantz and Erik Wijmans and Arjun Majundar and Dhruv Batra and Stefan Lee},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2020}
}
```
