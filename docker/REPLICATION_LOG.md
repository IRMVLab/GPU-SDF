---
venue: ICRA
year: 2026
repo: IRMVLab__GPU-SDF
url: https://github.com/IRMVLab/GPU-SDF
commit: 0b5c428
paper: Leveraging Geometric Prior Uncertainty and Complementary Constraints for High-Fidelity Neural Indoor Surface Reconstruction
languages: Python (PyTorch), CUDA, C++
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/model_check.py, docker/score_meshes.py, docker/fetch_data.py, docker/sha256.json
base_image: nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04
gpu_required: "yes"
data: "downloaded: 8 released Replica meshes (Google Drive, 0.23 GB) and the MonoSDF Replica ground truth, cameras and trajectories (0.27 GB of a 2.9 GB archive, by HTTP ranges)"
demo: scores the authors' released Replica meshes with the unchanged evals/replica_eval scripts and compares the mean of 8 scenes with Table I; also imports the code, tests the CUDA hash encoder and runs one forward pass of the untrained model
run_command: docker build -t osrr/irmvlab__gpu-sdf:demo . && docker run --rm --gpus all -v <data>:/data:ro osrr/irmvlab__gpu-sdf:demo
result: partial
result_detail: "8 released Replica meshes scored with the repository's scripts, 2 runs: mean Acc 2.57/2.58 cm (paper 2.6), Comp 2.45/2.45 (2.5), Chamfer 2.51/2.51 (2.5), F-score 92.35/92.35 % (92.4), PASS; code imports except models.grid (helixsurf missing), CUDA hash encoder builds, untrained model runs one forward pass; training not run, no checkpoint published"
fixes: "environment written from the imports (no requirements file): torch 1.13.1+cu116, nerfacc 0.3.5 (has the nerfacc.cuda and ContractionType that the code imports), tiny-cuda-nn v1.6; released meshes linked into the folder layout that evaluate.py expects; no upstream file changed"
image_size: 14.8 GB
build_minutes: 19
work_minutes: 172
date: "2026-12-26"
---

## Summary

GPU-SDF trains one neural signed distance field per indoor scene from images and monocular depth and normal priors. The
training is out of scope here and was not run, not even for a few steps. No trained checkpoint is published, but the
authors publish their final meshes. I scored the eight Replica meshes with the repository's own scripts, unchanged,
against the public MonoSDF Replica ground truth. **The mean over the eight scenes agrees with Table I of the paper in all
four metrics, in both runs.** The rest of the code imports, its CUDA hash encoder compiles and has correct first-order gradients, and
the model built from `confs/replica.yaml` runs a forward pass with random initial weights.

Result **partial**: the paper's Replica numbers are confirmed for the published meshes, but the method that made the
meshes was not run. Training cannot be started from public data either, because the prior-uncertainty and edge maps
that the data loader needs are not published and the repository has no script for them.

## Repository

- `exp_runner.py`, `models/`, `dataset/`, `confs/`, `utils/`: training code of one neural SDF per scene, derived from ND-SDF.
- `evals/replica_eval`, `evals/scannet_eval`, `evals/scannetpp_eval`: mesh scoring (from NICE-SLAM, MonoSDF and others).
- The code was uploaded on 26 Dec 2026 (commit 0b5c428), after upstream issue #1 asked for it (closed, no written
  answer; no other issue, one branch). The README has a link to the trained meshes and no instructions.
- No licence and no requirements file.
- **No trained checkpoint**: the Drive folder has only meshes (`replica/scan1..scan8 new.ply`, `scannet/scan1..scan4.ply`).

Missing or hard-coded things found in the code:

| Where | What |
| --- | --- |
| `models/grid.py:8`, `:171` | imports `helixsurf`, not in the repository. No other file imports `models.grid`, so nothing else breaks |
| `dataset/base_dataset.py:100-105`, `:134-137` | needs `depth_uncer/`, `normal_x_uncer/`, `normal_y_uncer/` and `TEED_field/` for each scene. No file is published and no script makes them (Sec. III-B and III-C of the paper), so training cannot start from the public data |
| `confs/replica.yaml:25`, `confs/scannet.yaml:25` | `data_dir: /home/data0/fqy/dataset_for_occsdf/...` (`--data_dir` overrides it) |
| `exp_runner.py:44` | default `--conf` is `/home/dawn/projects/ND-SDF/confs/scannet.yaml` |
| `evals/replica_eval/evaluate_single_scene.py:37` | reads `/data/monosdf/Replica/cull_GTmesh/<scan>.ply` whatever `--data_dir` says |
| `evals/scannet_eval/evaluate.py:198` | `"{data_dir}/GTmesh_lowres"` lacks the `f` prefix: the path is the literal text `{data_dir}` (read, not run) |
| `evals/scannet_eval/cull_mesh.py:21`, `evals/scannetpp_eval/evaluate_single_mesh.py:124`, `scripts/*.py` | other `/data/...` and `/home/...` defaults |
| `models/system.py:3`, `:10` | `import nerfacc.cuda`, `ContractionType`: an old nerfacc API, no version is stated; 0.3.5 works (others not tried) |
| `models/hash_encoder` | the own CUDA hash encoder is not used: its import is commented out (`models/fields.py:15`); the model uses tiny-cuda-nn |

`confs/replica.yaml` also differs from the paper's text (Sec. III-D): normal and depth weights 0.04 (paper 0.025 and
0.05, which `confs/scannet.yaml` has), `init_active_level` 4 (paper 8), `base_resolution` 16 (paper 2^5), AdamW (paper
Adam). Which settings gave the released meshes is not known.

## Steps

1. Read the paper (arXiv 2602.23926v1, text and page image of Table I). It gives Replica values only as a mean over
   eight scenes: Acc 2.6 cm, Comp 2.5 cm, Chamfer 2.5 cm, F-score 92.4 %.
2. Wrote the criterion before the first scoring run and did not change it: the mean over 8 scenes within 0.2 cm for Acc,
   Comp and Chamfer, and within 1.0 point for the F-score.
3. Downloaded the 12 released meshes. MonoSDF's `Replica.tar` is still online (2.9 GB). I read its index and took only
   `cull_GTmesh/*.ply`, `cameras.npz`, `traj.txt` and `meta_data.json` with HTTP ranges. This is the authors' ground-truth
   layout, so no stand-in was needed.
4. Checked the frame before scoring, from bounding boxes only: all meshes lie inside [-1, 1], the scaled frame, which is
   what `cull_mesh.py` expects (it applies `scale_mat_0`). They are complete room meshes. No change was needed.
5. Built the image. tiny-cuda-nn takes most of the 19 minutes.
6. Checked the scorer with the office1 ground truth against itself (CPU): Acc 0.84 cm, Comp 0.84 cm, F-score 100 %. The
   0.84 cm is the floor set by the random sampling of 200,000 points, and it is part of every value below.
7. First model check failed because of my own test: the kernels accept float32 positions only (`RuntimeError: expected
   scalar type Float but found Double`). I changed the test to float positions with a double table and a finest grid of
   256. A first scoring attempt stopped before any score because my output folder was not writable for the container user.
8. Ran the complete demo twice. Most of the working time was waiting for a GPU shared with other work.

## Result

Both runs, mean over the eight scenes (`eval_recon.py` samples without a seed):

| Metric | Paper, Table I "Ours", Replica | Run 1 | Run 2 |
| --- | --- | --- | --- |
| Acc (cm) | 2.6 | 2.572 | 2.575 |
| Comp (cm) | 2.5 | 2.447 | 2.446 |
| Chamfer (cm) | 2.5 | 2.510 | 2.511 |
| F-score (%), 5 cm | 92.4 | 92.346 | 92.354 |

Criterion: PASS in both runs. Rounded to the paper's precision, Acc and Chamfer are the same as in the paper; Comp is
2.4 instead of 2.5 and the F-score 92.3 or 92.4 instead of 92.4.

Per scene (run 1; the paper has no values per scene):

```
scene         Acc     Comp  Chamfer     Prec   Recall  F-score    N-acc   N-comp    N-avg
room0       2.667    2.036    2.352   92.395   96.198   94.258   93.942   95.003   94.473
room1       2.200    1.985    2.092   94.116   95.596   94.850   93.459   93.544   93.501
room2       2.156    2.383    2.269   93.503   92.490   92.994   94.510   93.702   94.106
office0     2.456    2.505    2.481   91.025   90.275   90.649   92.441   91.602   92.021
office1     1.866    2.643    2.254   96.623   91.176   93.821   93.771   90.981   92.376
office2     3.671    2.512    3.092   87.694   92.160   89.872   91.004   92.683   91.843
office3     3.170    2.749    2.959   89.106   90.306   89.701   91.190   91.840   91.515
office4     2.390    2.767    2.578   94.053   91.233   92.621   94.646   93.140   93.893
mean        2.572    2.447    2.510   92.314   92.429   92.346   93.120   92.812   92.966
[score] Acc: 2.572, paper 2.6 +- 0.2: ok
[score] Comp: 2.447, paper 2.5 +- 0.2: ok
[score] Chamfer: 2.510, paper 2.5 +- 0.2: ok
[score] F-score: 92.346, paper 92.4 +- 1.0: ok
[demo] RESULT: PASS
```

Run 2:

```
scene         Acc     Comp  Chamfer     Prec   Recall  F-score    N-acc   N-comp    N-avg
room0       2.693    2.031    2.362   92.279   96.267   94.231   94.024   94.963   94.494
room1       2.199    1.975    2.087   94.088   95.665   94.870   93.491   93.638   93.565
room2       2.166    2.387    2.276   93.383   92.424   92.901   94.601   93.912   94.257
office0     2.458    2.509    2.484   91.037   90.325   90.679   92.480   91.616   92.048
office1     1.861    2.641    2.251   96.640   91.240   93.863   93.777   91.077   92.427
office2     3.662    2.513    3.087   87.798   92.093   89.894   90.881   92.770   91.825
office3     3.163    2.756    2.960   89.201   90.391   89.792   91.306   91.762   91.534
office4     2.394    2.758    2.576   94.007   91.234   92.600   94.820   93.177   93.998
mean        2.575    2.446    2.511   92.304   92.455   92.354   93.173   92.864   93.018
[score] Acc: 2.575, paper 2.6 +- 0.2: ok
[score] Comp: 2.446, paper 2.5 +- 0.2: ok
[score] Chamfer: 2.511, paper 2.5 +- 0.2: ok
[score] F-score: 92.354, paper 92.4 +- 1.0: ok
[demo] RESULT: PASS
```

Model check (random initial weights, so it says only that the code runs):

- 20 of 21 modules import; the exception is `models.grid` (`No module named 'helixsurf'`).
- Hash encoder: compiled for the RTX 3090; median relative difference to finite differences 3.3e-4 for positions
  and 8.6e-12 for the table.
- Model from `confs/replica.yaml`: 12.90 M parameters. Four views of 1,024 rays of room0 (real cameras) give finite
  `rgb`, `depth`, `normal`, `edge`, `opacity` and `quat` of the expected shapes, in evaluation mode and in training mode with
  the multi-view consistency branch. No loss, no gradient step. The mono normal, deflection angle and uncertainty inputs
  were constants.
- `BaseDataset` on the public MonoSDF scene stops with `IndexError: list index out of range` at
  `dataset/base_dataset.py:135`, because the `depth_uncer` folder does not exist.

ScanNet meshes: the ground truth needs a signed agreement, so they were only opened. They are also in the scaled frame:

| Mesh | Vertices | Faces |
| --- | --- | --- |
| scan1 | 663,576 | 1,327,118 |
| scan2 | 451,604 | 903,232 |
| scan3 | 705,454 | 1,411,004 |
| scan4 | 593,258 | 1,186,550 |

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/IRMVLab__GPU-SDF.git
cd IRMVLab__GPU-SDF
docker build -t osrr/irmvlab__gpu-sdf:demo .
mkdir <data>
docker run --rm --user $(id -u):$(id -g) -v <data>:/data osrr/irmvlab__gpu-sdf:demo python /demo/fetch_data.py /data
docker run --rm --gpus all -v <data>:/data:ro osrr/irmvlab__gpu-sdf:demo
```

The image is compiled for RTX 30xx cards; `--build-arg CUDA_ARCH=<x.y>` selects another generation (not tested). There is no CPU
path: `cull_mesh.py`, tiny-cuda-nn and the hash encoder call CUDA directly.

## Limitations / notes

- The scores are for the authors' output, not for a mesh made here. That the meshes come from this code and
  configuration cannot be checked without training (128,000 steps per scene, about 24 h on an RTX 4090 in the paper).
- Table I for ScanNet and Tables II and III (ScanNet++) were not tested. No ScanNet++ mesh is published.
- The other methods in Table I were not scored.
- Containers ran with 2 CPUs and 24 GB. The GPU was shared with other jobs, so times are only indicative (8 and 10 minutes
  per run). Each run was started only when no other process used the GPU, but other jobs started seconds later. This does
  not affect the scores.
- `fetch_data.py` was tested outside the container, including a resumed file and a deleted file; every file has a checksum.
- The repository has no licence.

## Reviewer note (2026-12-26)

- All eight meshes were scored again with separate code on the CPU (own culling with all 2000 camera poses, own sampling): means Acc 2.64, Comp 2.45,
  Chamfer 2.54 cm, F-score 92.26 %. Six scenes agree with run 1 within 0.02 cm in Acc, Comp and Chamfer.
- office0 and office3 have a higher Acc in this check (2.64 and 3.51 instead of 2.46 and 3.17 cm). The reason is a step of `eval_recon.py` that the
  check left out: it removes the parts of the mesh that lie outside the ground-truth box enlarged by 5 %. With or without this step the
  means stay inside the criterion.
- Read in the source: the loader needs the uncertainty and `TEED_field` files, the missing `f` prefix in `scannet_eval/evaluate.py:198`, and the
  imports of `helixsurf`. The criterion file (16:21) is older than the first score. The result stays **partial**.

## Test of this branch

26 December 2026, on the same computer (RTX 3090 shared with other work, 2 CPU cores, 24 GB memory limit), upstream commit 0b5c428.

**Changes against the tested setup above**: the image is built in two stages, so the CUDA compiler is not in the final image (5.5 GB instead
of 14.8 GB; 22 minutes on a busy computer). `open3d-cpu` 0.17.0 replaces `open3d` 0.17.0. The scripts are in `docker/` instead of
`docker/demo/`. The demo stops with exit code 2 if there is no GPU. The checks and the criterion are the same.

**Download**: `docker/fetch_data.py` fetched all 40 files into an empty folder, and all checksums agree. No mesh, camera or
trajectory file is in the image.

**Complete demo, one run** (image built from a fresh clone of the branch): PASS. The model check gives the same results as above (all three parts ok;
`models.grid` still needs `helixsurf`).

```
scene         Acc     Comp  Chamfer     Prec   Recall  F-score    N-acc   N-comp    N-avg
room0       2.665    2.031    2.348   92.332   96.205   94.228   94.020   94.984   94.502
room1       2.211    1.979    2.095   94.088   95.662   94.869   93.426   93.597   93.511
room2       2.162    2.377    2.269   93.418   92.559   92.986   94.577   93.819   94.198
office0     2.457    2.505    2.481   91.023   90.346   90.683   92.457   91.608   92.033
office1     1.868    2.626    2.247   96.596   91.341   93.895   93.784   90.965   92.375
office2     3.656    2.508    3.082   87.815   92.221   89.964   90.821   92.749   91.785
office3     3.180    2.749    2.965   89.086   90.371   89.724   91.278   91.854   91.566
office4     2.396    2.759    2.578   94.016   91.250   92.612   94.753   93.198   93.976
mean        2.574    2.442    2.508   92.297   92.495   92.370   93.140   92.847   92.993
[score] Acc: 2.574, paper 2.6 +- 0.2: ok
[score] Comp: 2.442, paper 2.5 +- 0.2: ok
[score] Chamfer: 2.508, paper 2.5 +- 0.2: ok
[score] F-score: 92.370, paper 92.4 +- 1.0: ok
[demo] RESULT: PASS
```

**Origin of some settings and lines**: the ND-SDF repository (https://github.com/zju3dv/ND-SDF) has the same `models/grid.py`,
`evals/scannet_eval/evaluate.py` and `evals/replica_eval/evaluate_single_scene.py`. Its `confs/replica.yaml` also has the
weights 0.04, `base_resolution` 16, `init_active_level` 4 and AdamW, while the ND-SDF paper gives 0.025 and 0.05, 2^5, 8 and AdamW. So these
differences from the text were probably taken over from ND-SDF. Its `requirements.txt` asks for nerfacc 0.3.3 (here 0.3.5).

**`evals/scannet_eval/evaluate.py:198`** was now run, with small artificial scenes and a stand-in for the renderer: it stops at the first
scene because of the literal folder name `{data_dir}`. With the `f` prefix it scores all four scenes.

**`evals/replica_eval/evaluate_single_scene.py:37`** was run for office1 with `--data_dir /data/Replica` (on the CPU, with `.cuda()` replaced by
a function that does nothing): it stops because `/data/monosdf/Replica/cull_GTmesh/office1.ply` does not exist. With `{data_dir}/cull_GTmesh/`
in that line it ends normally: Acc 1.85, Comp 2.63, Chamfer 2.24 cm, F-score 93.92 %, as in the complete evaluation.
