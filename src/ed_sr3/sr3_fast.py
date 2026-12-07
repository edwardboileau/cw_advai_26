"""Run the pretrained SR3 model on an aligned DIV2K validation crop."""

import argparse
import json
import logging
import sys
from pathlib import Path
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ed_sr3.sr3 import (
    PRETRAINED_CHECKPOINTS,
    PROJECT,
    add_observation_noise,
    default_checkpoint,
    crop_observation,
    inference_root,
    load_model,
    match_lr_mean,
    numbered_inference_dir,
    rgb_tensor,
)

import numpy as np
import torch
from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from evaluate import ImageMetrics
from ed_sr3.sr3_adapted.logger import setup_logger


def load_lr_crop(data_dir, image_id, x, y, scale, size):
    """Build the condition from the LR image alone."""
    with Image.open(data_dir / "DIV2K_valid_LR_x8" / f"{image_id}x8.png") as image:
        lr = image.convert("RGB")
    factor = scale // 8
    width, height = lr.width // factor, lr.height // factor
    patch = size // scale
    if x < 0 or y < 0 or x + patch > width or y + patch > height:
        raise ValueError(f"crop lies outside the LR image ({width}×{height})")
    lr = crop_observation(lr, (x, y, x + patch, y + patch), scale)
    return lr, lr.resize((size, size), Image.Resampling.BICUBIC)


def load_reference(data_dir, image_id, x, y, scale, size):
    """Open ground truth for scoring only, after saving predictions."""
    box = (scale * x, scale * y, scale * x + size, scale * y + size)
    with Image.open(data_dir / "DIV2K_valid_HR" / f"{image_id}.png") as image:
        if box[2] > image.width or box[3] > image.height:
            raise ValueError(f"reference crop {box} falls outside {image.size}")
        return image.crop(box).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--model-size", type=int, choices=(128, 512), default=128,
                        help="SR3 checkpoint variant and HR crop size")
    parser.add_argument("--checkpoint", type=Path,
                        help="override the default generator weights for the chosen variant")
    parser.add_argument("--base-checkpoint", type=Path,
                        help="location of the original weights if moved since fine-tuning")
    parser.add_argument("--image-id", type=int, default=801)
    parser.add_argument("--crop", nargs=2, type=int, default=(32, 32), metavar=("X", "Y"),
                        help="crop origin in pixels of the input at the selected scale")
    parser.add_argument("--scale", type=int, choices=(8, 16), default=8)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, help="override the sampling schedule for testing")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ddim-steps", type=int)
    parser.add_argument("--ddim-eta", type=float, default=0.0)
    parser.add_argument("--ddim-anchor-alpha", type=float)
    parser.add_argument("--lr-noise-sigma", type=float, default=0, help="Gaussian RGB standard deviation on the 0–255 input scale")
    parser.add_argument("--lr-noise-seed", type=int, default=0)
    parser.add_argument("--no-reference", action="store_true",
                        help="save predictions without opening any ground-truth file")
    args = parser.parse_args()
    if not np.isfinite(args.lr_noise_sigma) or args.lr_noise_sigma < 0:
        parser.error("--lr-noise-sigma must be finite and nonnegative")
    if not 0 <= args.ddim_eta <= 1:
        parser.error("--ddim-eta must be in [0, 1]")

    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    config_name, checkpoint_name = PRETRAINED_CHECKPOINTS[args.model_size]
    checkpoint = args.checkpoint or default_checkpoint(checkpoint_name)
    if not checkpoint.is_file():
        parser.error(f"checkpoint missing for model size {args.model_size}: {checkpoint}")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    config = json.loads(Path(__file__).with_name("sr3_adapted")
                        .joinpath(config_name).read_text())
    val_schedule = dict(config["beta_schedule"]["val"])
    if args.steps is not None:
        val_schedule["n_timestep"] = args.steps
    steps = val_schedule["n_timestep"]
    if args.ddim_steps is not None and not 2 <= args.ddim_steps <= steps:
        parser.error("--ddim-steps must be between 2 and the original schedule length")
    image_id = f"{args.image_id:04d}"
    x, y = args.crop
    try:
        lr, bicubic = load_lr_crop(
            args.data_dir, image_id, x, y, args.scale, config["diffusion"]["image_size"]
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    output = args.output_dir
    if output is None:
        output = numbered_inference_dir(inference_root(checkpoint))
    else:
        output.mkdir(parents=True)

    setup_logger("sr3", output, "inference", screen=True)
    logger = logging.getLogger("sr3")
    lr = add_observation_noise(lr, args.lr_noise_sigma, np.random.default_rng(args.lr_noise_seed))
    if args.lr_noise_sigma:
        bicubic = lr.resize(bicubic.size, Image.Resampling.BICUBIC)
    settings = {
        "image_id": image_id, "crop_xy": [x, y], "scale": args.scale,
        "model_size": args.model_size, "data_dir": str(args.data_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "sampling_schedule": val_schedule, "seed": args.seed, "device": str(device),
        "color_correction": "lr_rgb_mean", "lr_noise_sigma": args.lr_noise_sigma, "lr_noise_seed": args.lr_noise_seed,
        "sampler": {"type": "ddim", "denoiser_calls": args.ddim_steps, "eta": args.ddim_eta, "anchor_alpha_target": args.ddim_anchor_alpha} if args.ddim_steps else {"type": "ancestral", "denoiser_calls": steps},
    }
    calls = settings["sampler"]["denoiser_calls"]
    settings_text = json.dumps(settings, indent=2)
    (output / "settings.json").write_text(settings_text + "\n")
    logger.info("Output directory: %s\n%s", output, settings_text)

    torch.manual_seed(args.seed)
    try:
        model = load_model(config, checkpoint, device, args.base_checkpoint)
    except ValueError as error:
        parser.error(str(error))
    model.set_new_noise_schedule(val_schedule, device)
    condition = rgb_tensor(bicubic)[None].mul(2).sub(1).to(device)
    with torch.inference_mode():
        start = perf_counter()
        if args.ddim_steps:
            from ed_sr3.sr3_respaced_ddim import sample
            samples = sample(model, condition, args.ddim_steps, args.ddim_eta, args.ddim_anchor_alpha).cpu()
        else:
            samples = model.super_resolution(condition, continous=True).cpu()
        elapsed = perf_counter() - start
    samples = samples.add(1).div(2).clamp(0, 1)
    prediction = samples[-1].permute(1, 2, 0).mul(255).round().byte().numpy()
    corrected, offset = match_lr_mean(prediction, lr)
    corrected_image = Image.fromarray(corrected)
    grid = make_grid(samples, nrow=4)
    process = grid.permute(1, 2, 0).mul(255).round().byte().numpy()

    for filename, image in {
        "lr.png": lr, "bicubic.png": bicubic,
        f"prediction_{calls}_calls.png": Image.fromarray(prediction),
        f"prediction_{calls}_calls_color_corrected.png": corrected_image,
        "sampling_process.png": Image.fromarray(process),
    }.items():
        image.save(output / filename)

    if args.no_reference:
        logger.info("Saved LR-only prediction; reference evaluation disabled. Sampling: %.2f s", elapsed)
        return
    try:
        hr = load_reference(args.data_dir, image_id, x, y, args.scale, args.model_size)
    except (FileNotFoundError, ValueError) as error:
        parser.error(f"prediction saved, but reference evaluation failed: {error}")
    hr.save(output / "reference.png")
    metrics = ImageMetrics(device)
    reference = np.asarray(hr, dtype=np.float32) / 255
    scores = metrics.score(prediction.astype(np.float32) / 255, reference)
    corrected_scores = metrics.score(corrected.astype(np.float32) / 255, reference)
    baseline = metrics.score(np.asarray(bicubic, dtype=np.float32) / 255, reference)
    (output / "metrics.json.tmp").write_text(json.dumps({
        "prediction": scores, "color_corrected": corrected_scores, "bicubic": baseline,
        "lr_rgb_offset": offset.tolist(), "sampling_seconds": elapsed,
    }, indent=2, default=float) + "\n")
    (output / "metrics.json.tmp").replace(output / "metrics.json")
    with SummaryWriter(log_dir=str(output)) as writer:
        writer.add_text("Run/settings", "```json\n" + settings_text + "\n```", 0)
        writer.add_image("Images/LR", rgb_tensor(lr), 0)
        writer.add_image("Images/HR_reference", rgb_tensor(hr), 0)
        writer.add_image("Images/bicubic", rgb_tensor(bicubic), 0)
        writer.add_image("Images/prediction", rgb_tensor(Image.fromarray(prediction)), calls)
        writer.add_image("Images/color_corrected", rgb_tensor(corrected_image), calls)
        writer.add_image("Images/sampling_process", grid, calls)
        writer.add_custom_scalars({"SR3 vs bicubic": {
            name: ["Multiline", [f"Metrics/{name}", f"Color_corrected/{name}", f"Bicubic/{name}"]]
            for name in scores
        }})
        for name, value in scores.items():
            writer.add_scalar(f"Metrics/{name}", value, calls)
            writer.add_scalar(f"Color_corrected/{name}", corrected_scores[name], calls)
            writer.add_scalar(f"Bicubic/{name}", baseline[name], calls)
        writer.add_scalar("Timing/sampling_seconds", elapsed, calls)
    logger.info("SR3: %s | Colour-corrected: %s | Bicubic: %s | Sampling: %.2f s",
                scores, corrected_scores, baseline, elapsed)


if __name__ == "__main__":
    main()
