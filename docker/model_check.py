"""Import the code, test the CUDA hash encoder, run one forward pass (no optimisation).

The model is built from confs/replica.yaml with its initial random weights: no trained
checkpoint is published. The output says that the code runs, nothing about quality.
"""
import argparse
import importlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

MODULES = ["models.encoder", "models.fields", "models.nerf_util", "models.ray_sampler", "models.loss",
           "models.spherical_harmonics", "models.sdf_backup", "models.metrics.ssim", "models.metrics.s3im",
           "models.system", "models.hash_encoder.hash_encoder", "dataset.base_dataset",
           "dataset.dataloader", "utils.align_utils", "utils.general", "utils.mesh", "utils.rend_util",
           "utils.utils", "utils.visual_utils", "exp_runner"]
# models/grid.py needs helixsurf (not in the repository); no other file imports models.grid
KNOWN_MISSING = ["models.grid"]


def check_imports():
    good = True
    for name in MODULES + KNOWN_MISSING:
        try:
            importlib.import_module(name)
            print(f"[import] {name}: ok")
        except Exception as error:  # every import problem is reported, whatever its type
            where = traceback.extract_tb(error.__traceback__)[-1]
            print(f"[import] {name}: {type(error).__name__}: {error} ({where.filename}:{where.lineno})")
            good = good and name in KNOWN_MISSING
    return good


def check_hash_encoder():
    """Compare the encoder's hand-written gradients with finite differences.

    The kernels take float32 positions only; the table is double to reduce rounding.
    The finest grid is 256 so that the step stays small against a cell.
    """
    encoder_module = importlib.import_module("models.hash_encoder.hash_encoder")
    torch.manual_seed(0)
    encoder = encoder_module.HashEncoder(max_resolution=256, type="double").cuda()
    encoder.embeddings.data.uniform_(-1, 1)
    points = (torch.rand(256, 3, device="cuda") * 1.8 - 0.9).requires_grad_(True)
    weights = torch.rand(256, encoder.encoded_length(), dtype=torch.double, device="cuda")
    value = (encoder(points) * weights).sum()
    grad_x, grad_e = torch.autograd.grad(value, [points, encoder.embeddings])
    step = 1e-4
    numeric = torch.zeros(256, 3, dtype=torch.double, device="cuda")
    with torch.no_grad():
        for axis in range(3):
            shift = torch.zeros(3, device="cuda")
            shift[axis] = step
            change = encoder(points + shift) - encoder(points - shift)
            numeric[:, axis] = (change * weights).sum(-1) / (2 * step)
        direction = torch.rand_like(encoder.embeddings) - 0.5
        expected = (grad_e * direction).sum().item()
        encoder.embeddings.data.add_(direction, alpha=1e-3)
        measured = ((encoder(points) * weights).sum() - value).item() / 1e-3
    error_x = ((numeric - grad_x).norm(dim=1) / grad_x.norm(dim=1)).median().item()
    error_e = abs(measured - expected) / abs(expected)
    print(f"[hash] output {tuple(encoder(points).shape)}, median relative gradient error: "
          f"position {error_x:.2e}, table {error_e:.2e}")
    return error_x < 1e-2 and error_e < 1e-3


def make_sample(scan, rays=1024, views=4):
    """Rays of the first cameras of a scene, as exp_runner.py prepares them."""
    get_rays = importlib.import_module("models.nerf_util").get_rays_batch_image
    meta = json.loads((scan / "meta_data.json").read_text())
    frames = meta["frames"][:views]
    pose = torch.tensor([f["camtoworld"] for f in frames], dtype=torch.float32).cuda()
    intrinsics = torch.tensor([f["intrinsics"] for f in frames], dtype=torch.float32).cuda()
    height = torch.full((views,), meta["height"], dtype=torch.long)
    width = torch.full((views,), meta["width"], dtype=torch.long)
    pixels = torch.stack([torch.randperm(meta["height"] * meta["width"])[:rays] for _ in frames]).cuda()
    rays_o, rays_d, depth_scale = get_rays(intrinsics, pose, height, width, pixels)
    return {"idx": torch.arange(views).cuda(), "pose": pose, "K": intrinsics,
            "rays_o": rays_o, "rays_d": rays_d, "depth_scale": depth_scale,
            # only rotated for display in evaluation mode: constant stand-in for the prior
            "normal": torch.tensor([0.0, 0.0, 1.0]).expand(views, rays, 3).cuda()}


def report(name, output, expected):
    good = True
    for key, shape in expected.items():
        value = output[key]
        fine = tuple(value.shape) == shape and bool(torch.isfinite(value).all())
        good = good and fine
        print(f"[{name}] {key} {tuple(value.shape)} mean {value.float().mean().item():.4f} "
              f"{'ok' if fine else 'BAD (expected ' + str(shape) + ', finite)'}")
    return good


def check_forward(repo, data):
    system = importlib.import_module("models.system").ImplicitReconSystem
    torch.manual_seed(0)
    np.random.seed(0)
    conf = OmegaConf.load(repo / "confs" / "replica.yaml")
    model = system(conf, bound=conf.model.bound, device="cuda").cuda()
    print(f"[model] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    model.sdf.set_active_levels(0)
    model.sdf.set_normal_epsilon()
    sample = make_sample(data / "scan1")
    views, rays = sample["rays_o"].shape[:2]
    common = {"rgb": (views, rays, 3), "depth": (views, rays, 1), "normal": (views, rays, 3),
              "edge": (views, rays, 1), "opacity": (views, rays, 1), "quat": (views, rays, 4)}
    model.eval()
    with torch.no_grad():
        good = report("forward eval", model(dict(sample, progress=1.0)), common)
        # training-mode branch: uncertainty mask and multi-view consistency, still without a loss
        model.train()
        extra = {"progress": 1.0, "train_angle": torch.zeros(views, rays).cuda(),
                 "prob_map": torch.ones(views, rays).cuda(), "depth_uncer": torch.ones(views, rays, 1).cuda()}
        half = rays // 2
        good &= report("forward train mode", model(dict(sample, **extra)),
                       dict(common, angle=(views, rays, 1), visibility=(views, half), depth_mv=(views, half, 1)))
    return good


def check_dataset(repo, data):
    """Informative only: which inputs of the training data are missing."""
    dataset = importlib.import_module("dataset.base_dataset").BaseDataset
    conf = OmegaConf.load(repo / "confs" / "replica.yaml").dataset
    conf.data_dir = str(data)
    try:
        dataset(conf, split="valid")
        print("[dataset] BaseDataset opened the MonoSDF scene")
    except Exception as error:  # reported, not judged
        where = traceback.extract_tb(error.__traceback__)[-1]
        print(f"[dataset] BaseDataset on the MonoSDF scene: {type(error).__name__}: {error} "
              f"({where.filename}:{where.lineno}: {where.line})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo))
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}")
    results = {"imports": check_imports(), "hash encoder": check_hash_encoder(),
               "forward pass": check_forward(args.repo, args.data)}
    check_dataset(args.repo, args.data)
    for name, good in results.items():
        print(f"[model_check] {name}: {'ok' if good else 'FAILED'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
