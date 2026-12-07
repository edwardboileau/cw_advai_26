"""Opt-in x8 SR3 full-image inference on a CUDA GPU. LR inputs only."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 64
SCALE = 8
SIZE = TILE * SCALE
STRIDE = 48


def tile_positions(length):
    if length < TILE:
        raise ValueError(f"each input dimension must be at least {TILE} pixels")
    span = length - TILE
    intervals = math.ceil(span / STRIDE)
    if intervals == 0:
        return [0]
    return [round(span * index / intervals) for index in range(intervals + 1)]


def weight_1d(positions, index):
    weights = np.ones(SIZE, np.float32)
    if index:
        overlap = SIZE - SCALE * (positions[index] - positions[index - 1])
        weights[:overlap] *= (np.arange(overlap) + 0.5) / overlap
    if index + 1 < len(positions):
        overlap = SIZE - SCALE * (positions[index + 1] - positions[index])
        weights[-overlap:] *= 1 - (np.arange(overlap) + 0.5) / overlap
    return weights


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--seed",type=int,default=771000)
    p.add_argument("--max-tiles",type=int,default=32)
    p.add_argument("--plan-only",action="store_true")
    a=p.parse_args()
    if a.max_tiles<1 or not 0<=a.seed<2**63-10**7:
        p.error("invalid tile limit or seed")
    with Image.open(a.input) as im:
        w,h=im.size
        try:
            xs,ys=tile_positions(w),tile_positions(h)
        except ValueError as e:
            p.error(str(e))
        count=len(xs)*len(ys)
        if count>a.max_tiles:
            p.error(f"planned {count} tiles exceeds --max-tiles={a.max_tiles}")
        plan={"input_size":[w,h],"output_size":[w*SCALE,h*SCALE],"x_lr":xs,"y_lr":ys,"total":count}
        if a.plan_only:
            print(json.dumps(plan,indent=2))
            return
        lr=im.convert("RGB")
    if a.checkpoint is None or not a.checkpoint.is_file() or a.output_dir is None:
        p.error("provide a checkpoint file and a new output directory")
    import torch
    from sr3 import PRETRAINED_CHECKPOINTS, load_model, rgb_tensor, match_lr_mean
    from sr3_respaced_ddim import sample
    if not torch.cuda.is_available():
        p.error("CUDA is required")
    a.output_dir.mkdir(parents=True,exist_ok=False)
    plan.update(seed=a.seed,stage="running",finished=[],denoiser_precision="amp_fp16",calls_per_tile=64,eta=1.0,anchor_alpha=.25)
    def state():
        temporary_path = a.output_dir / ".state.tmp"
        temporary_path.write_text(json.dumps(plan, indent=2) + "\n")
        temporary_path.replace(a.output_dir / "state.json")
    state()
    t0=time.monotonic()
    config=json.loads((Path(__file__).with_name("sr3_adapted")/PRETRAINED_CHECKPOINTS[512][0]).read_text())
    device=torch.device("cuda")
    model=load_model(config,a.checkpoint,device)
    model.set_new_noise_schedule(dict(config["beta_schedule"]["val"],n_timestep=2000),device)
    blended = np.zeros((h * SCALE, w * SCALE, 3), np.float32)
    weights = np.zeros(blended.shape[:2], np.float32)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            torch.manual_seed(a.seed + max(100, len(xs)) * row + col)
            tile = lr.crop((x, y, x + TILE, y + TILE))
            bicubic = tile.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
            condition = rgb_tensor(bicubic)[None].mul(2).sub(1).to(device)
            with torch.inference_mode():
                trajectory = sample(model, condition, 64, eta=1.0, anchor_alpha=0.25, amp=True).cpu()
            prediction = trajectory[-1].add(1).div(2).clamp(0, 1)
            pixels = prediction.permute(1, 2, 0).mul(255).round().byte().numpy()
            corrected, _ = match_lr_mean(pixels, tile)
            tile_weights = weight_1d(ys, row)[:, None] * weight_1d(xs, col)[None, :]
            region = np.s_[y * SCALE:y * SCALE + SIZE, x * SCALE:x * SCALE + SIZE]
            blended[region] += corrected * tile_weights[..., None]
            weights[region] += tile_weights
            plan["finished"].append([col, row])
            state()

    assert np.all(weights > 0)
    pixels = np.rint(np.clip(blended / weights[..., None], 0, 255)).astype(np.uint8)
    prediction_path = a.output_dir / "prediction.png"
    temporary_path = prediction_path.with_suffix(".tmp")
    Image.fromarray(pixels).save(temporary_path, format="PNG")
    temporary_path.replace(prediction_path)
    plan.update(stage="finished", wall_seconds=time.monotonic() - t0)
    state()
    print(prediction_path)


if __name__ == "__main__":
    main()
