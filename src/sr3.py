"""Run the pretrained SR3 model on an aligned DIV2K validation crop."""

import argparse
import json
import logging
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[1]
CACHE = PROJECT / "outputs" / "torch_cache"
if CACHE.is_dir():
    os.environ.setdefault("TORCH_HOME", str(CACHE))

import numpy as np
import torch
from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from evaluate import ImageMetrics
from sr3_adapted.diffusion import GaussianDiffusion
from sr3_adapted.logger import setup_logger
from sr3_adapted.unet import UNet


def load_crop(data_dir, image_id, x, y, scale, size):
    with Image.open(data_dir / "DIV2K_valid_LR_x8" / f"{image_id}x8.png") as image:
        lr = image.convert("RGB")
    with Image.open(data_dir / "DIV2K_valid_HR" / f"{image_id}.png") as image:
        hr = image.convert("RGB")

    width = min(lr.width, hr.width // 8) // (scale // 8)
    height = min(lr.height, hr.height // 8) // (scale // 8)
    patch = size // scale
    if x < 0 or y < 0 or x + patch > width or y + patch > height:
        raise ValueError(f"crop lies outside the aligned LR image ({width}×{height})")
    if scale == 16:
        lr = lr.crop((0, 0, 2 * width, 2 * height))
        lr = lr.resize((width, height), Image.Resampling.BICUBIC)
    box = (x, y, x + patch, y + patch)
    lr = lr.crop(box)
    hr = hr.crop(tuple(coordinate * scale for coordinate in box))
    bicubic = lr.resize((size, size), Image.Resampling.BICUBIC)
    return lr, bicubic, hr


def load_model(config, checkpoint, device):
    unet_options = dict(config["unet"])
    unet_options["channel_mults"] = unet_options.pop("channel_multiplier")
    size = config["diffusion"]["image_size"]
    denoiser = UNet(image_size=size, **unet_options)
    model = GaussianDiffusion(denoiser, **config["diffusion"])
    # Register the original schedule buffers before loading the full state dict.
    model.set_new_noise_schedule(config["beta_schedule"]["train"], torch.device("cpu"))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def rgb_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div(255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT.parent / "checkpoints" / "I640000_E37_gen.pth")
    parser.add_argument("--image-id", type=int, default=801)
    parser.add_argument("--crop", nargs=2, type=int, default=(32, 32), metavar=("X", "Y"),
                        help="crop origin in pixels of the input at the selected scale")
    parser.add_argument("--scale", type=int, choices=(8, 16), default=8)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, help="override the sampling schedule for testing")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint missing: {args.checkpoint}")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    config = json.loads(Path(__file__).with_name("sr3_adapted")
                        .joinpath("model_config.json").read_text())
    val_schedule = dict(config["beta_schedule"]["val"])
    if args.steps is not None:
        val_schedule["n_timestep"] = args.steps
    steps = val_schedule["n_timestep"]
    image_id = f"{args.image_id:04d}"
    x, y = args.crop
    try:
        lr, bicubic, hr = load_crop(
            args.data_dir, image_id, x, y, args.scale, config["diffusion"]["image_size"]
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    output = args.output_dir
    if output is None:
        root = PROJECT / "outputs" / "diffusion"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix=f"sr3_{image_id}_x{args.scale}_", dir=root))
    else:
        output.mkdir(parents=True)

    setup_logger("sr3", output, "inference", screen=True)
    logger = logging.getLogger("sr3")
    settings = {
        "image_id": image_id, "crop_xy": [x, y], "scale": args.scale,
        "data_dir": str(args.data_dir.resolve()), "checkpoint": str(args.checkpoint.resolve()),
        "sampling_schedule": val_schedule, "seed": args.seed, "device": str(device),
    }
    settings_text = json.dumps(settings, indent=2)
    (output / "settings.json").write_text(settings_text + "\n")
    logger.info("Output directory: %s\n%s", output, settings_text)

    torch.manual_seed(args.seed)
    model = load_model(config, args.checkpoint, device)
    model.set_new_noise_schedule(val_schedule, device)
    condition = rgb_tensor(bicubic)[None].mul(2).sub(1).to(device)
    with torch.inference_mode():
        start = perf_counter()
        samples = model.super_resolution(condition, continous=True).cpu()
        elapsed = perf_counter() - start
    samples = samples.add(1).div(2).clamp(0, 1)
    prediction = samples[-1].permute(1, 2, 0).mul(255).round().byte().numpy()
    grid = make_grid(samples, nrow=4)
    process = grid.permute(1, 2, 0).mul(255).round().byte().numpy()

    for filename, image in {
        "lr.png": lr, "bicubic.png": bicubic, "reference.png": hr,
        f"prediction_{steps}.png": Image.fromarray(prediction),
        "sampling_process.png": Image.fromarray(process),
    }.items():
        image.save(output / filename)

    metrics = ImageMetrics(device)
    reference = np.asarray(hr, dtype=np.float32) / 255
    scores = metrics.score(prediction.astype(np.float32) / 255, reference)
    baseline = metrics.score(np.asarray(bicubic, dtype=np.float32) / 255, reference)
    (output / "metrics.json").write_text(json.dumps({
        "prediction": scores, "bicubic": baseline, "sampling_seconds": elapsed,
    }, indent=2, default=float) + "\n")
    with SummaryWriter(log_dir=str(output)) as writer:
        writer.add_text("Run/settings", "```json\n" + settings_text + "\n```", 0)
        writer.add_image("Images/LR", rgb_tensor(lr), 0)
        writer.add_image("Images/HR_reference", rgb_tensor(hr), 0)
        writer.add_image("Images/bicubic", rgb_tensor(bicubic), 0)
        writer.add_image("Images/prediction", rgb_tensor(Image.fromarray(prediction)), steps)
        writer.add_image("Images/sampling_process", grid, steps)
        writer.add_custom_scalars({"SR3 vs bicubic": {
            name: ["Multiline", [f"Metrics/{name}", f"Bicubic/{name}"]] for name in scores
        }})
        for name, value in scores.items():
            writer.add_scalar(f"Metrics/{name}", value, steps)
            writer.add_scalar(f"Bicubic/{name}", baseline[name], steps)
        writer.add_scalar("Timing/sampling_seconds", elapsed, steps)
    logger.info("SR3: %s | Bicubic: %s | Sampling: %.2f s", scores, baseline, elapsed)


if __name__ == "__main__":
    main()
