"""Run the pretrained SR3 model on an aligned DIV2K validation crop."""

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[2]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

CACHE = PROJECT / "outputs" / "torch_cache"
if CACHE.is_dir():
    os.environ.setdefault("TORCH_HOME", str(CACHE))

import numpy as np
import torch
from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from evaluate import ImageMetrics
from ed_sr3.sr3_adapted.diffusion import GaussianDiffusion
from ed_sr3.sr3_adapted.logger import setup_logger
from ed_sr3.sr3_adapted.unet import UNet


def crop_observation(lr, box, scale):
    """Extract the native x8 crop, then derive its requested observation scale."""
    factor = scale // 8
    crop = lr.crop(tuple(coordinate * factor for coordinate in box))
    if factor == 1:
        return crop
    x, y, right, bottom = box
    return crop.resize((right - x, bottom - y), Image.Resampling.BICUBIC)


def load_crop(data_dir, image_id, x, y, scale, size, split="valid"):
    with Image.open(data_dir / f"DIV2K_{split}_LR_x8" / f"{image_id}x8.png") as image:
        lr = image.convert("RGB")
    with Image.open(data_dir / f"DIV2K_{split}_HR" / f"{image_id}.png") as image:
        hr = image.convert("RGB")

    width = min(lr.width, hr.width // 8) // (scale // 8)
    height = min(lr.height, hr.height // 8) // (scale // 8)
    patch = size // scale
    if width < patch or height < patch:
        raise ValueError(f"image {image_id} is too small for a {patch}×{patch} LR crop")
    if x is None and y is None:
        if split == "train":
            x = torch.randint(width - patch + 1, ()).item()
            y = torch.randint(height - patch + 1, ()).item()
        else:
            x, y = (width - patch) // 2, (height - patch) // 2
    if x < 0 or y < 0 or x + patch > width or y + patch > height:
        raise ValueError(f"crop lies outside the aligned LR image ({width}×{height})")
    box = (x, y, x + patch, y + patch)
    lr = crop_observation(lr, box, scale)
    hr = hr.crop(tuple(coordinate * scale for coordinate in box))
    bicubic = lr.resize((size, size), Image.Resampling.BICUBIC)
    return lr, bicubic, hr


def build_model(config):
    unet_options = dict(config["unet"])
    unet_options["channel_mults"] = unet_options.pop("channel_multiplier")
    size = config["diffusion"]["image_size"]
    denoiser = UNet(image_size=size, **unet_options)
    model = GaussianDiffusion(denoiser, **config["diffusion"])
    # Register the original schedule buffers before loading the full state dict.
    model.set_new_noise_schedule(config["beta_schedule"]["train"], torch.device("cpu"))
    return model


def decoder_modules(model, config, stages=1):
    denoiser = model.denoise_fn
    unet = config["unet"]
    if not 1 <= stages <= len(unet["channel_multiplier"]):
        raise ValueError("decoder stages must be within the U-Net's decoder depth")
    # Each stage has res_blocks + 1 blocks, with an upsampler between stages.
    module_count = stages * (unet["res_blocks"] + 1) + stages - 1
    return [*denoiser.ups[-module_count:], denoiser.final_conv, denoiser.lr_projections]


class LoRAConv2d(torch.nn.Module):
    def __init__(self, convolution, rank):
        super().__init__()
        self.base = convolution
        self.adapter = torch.nn.Sequential(
            torch.nn.Conv2d(
                convolution.in_channels, rank, convolution.kernel_size,
                stride=convolution.stride, padding=convolution.padding,
                dilation=convolution.dilation, bias=False,
            ),
            torch.nn.Conv2d(rank, convolution.out_channels, 1, bias=False),
        )
        torch.nn.init.zeros_(self.adapter[1].weight)

    def forward(self, features):
        return self.base(features) + self.adapter(features)


def add_decoder_lora(model, config, stages, rank):
    modules = decoder_modules(model, config, stages)
    with torch.random.fork_rng(devices=[]):
        for module in modules:
            for parent in list(module.modules()):
                for name, child in list(parent.named_children()):
                    if isinstance(child, torch.nn.Conv2d):
                        setattr(parent, name, LoRAConv2d(child, rank))


def trainable_decoder_modules(model, config, stages, lora_rank):
    if lora_rank is None:
        return decoder_modules(model, config, stages)
    return [module.adapter for module in model.denoise_fn.modules()
            if isinstance(module, LoRAConv2d)] + [model.denoise_fn.lr_projections]


def base_checkpoint_identity(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


def restore_checkpoint(model, config, state, base_override=None):
    if "decoder_weights" not in state:
        if base_override is not None:
            raise ValueError("--base-checkpoint requires a decoder-only checkpoint")
        model.load_state_dict(state.get("model", state))
        return None

    if state["model_size"] != config["diffusion"]["image_size"]:
        raise ValueError("decoder checkpoint requires the original model size")
    base = state["base_checkpoint"]
    path = base_override or Path(base["path"])
    if base_override is None and not path.is_file():
        checkpoint_name = PRETRAINED_CHECKPOINTS[state["model_size"]][1]
        path = default_checkpoint(checkpoint_name)
    if not path.is_file():
        raise ValueError(f"base checkpoint missing: {path}. Supply --base-checkpoint PATH")
    identity = base_checkpoint_identity(path)
    if identity["sha256"] != base["sha256"]:
        raise ValueError(f"base checkpoint SHA-256 does not match: {path}")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    stages = state.get("decoder_stages", 1)
    lora_rank = state.get("decoder_lora_rank")
    if lora_rank is not None:
        add_decoder_lora(model, config, stages, lora_rank)
    if state.get("decoder_lr_conditioning", False):
        model.denoise_fn.enable_decoder_lr_conditioning(stages)
    modules = trainable_decoder_modules(model, config, stages, lora_rank)
    trainable = {parameter for module in modules for parameter in module.parameters()}
    expected = {name: parameter for name, parameter in model.named_parameters()
                if parameter in trainable}
    updates = state["decoder_weights"]
    if updates.keys() != expected.keys():
        raise ValueError("decoder checkpoint does not match the expected parameter names")
    with torch.no_grad():
        for name, parameter in expected.items():
            if parameter.shape != updates[name].shape:
                raise ValueError(f"decoder checkpoint has an unexpected shape for {name}")
            parameter.copy_(updates[name])
    return identity


def load_model(config, checkpoint, device, base_override=None):
    model = build_model(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restore_checkpoint(model, config, state, base_override)
    return model.to(device).eval()


def rgb_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div(255)


def match_lr_mean(prediction, lr):
    """Shift a uint8 RGB prediction by the LR-to-prediction channel mean difference."""
    offset = np.asarray(lr).mean(axis=(0, 1)) - prediction.mean(axis=(0, 1))
    corrected = np.clip(np.rint(prediction + offset), 0, 255).astype(np.uint8)
    return corrected, offset


PRETRAINED_CHECKPOINTS = {
    128: ("model_config.json", "I640000_E37_gen.pth"),
    512: ("model_config_512.json", "I830000_E32_gen.pth"),
}


def default_checkpoint(filename):
    local = PROJECT / "checkpoints" / filename
    return local if local.is_file() else PROJECT.parent / "checkpoints" / filename


def add_observation_noise(image, sigma, rng):
    """Apply Gaussian noise in 8-bit intensity units and return an RGB image."""
    if sigma == 0:
        return image
    pixels = np.asarray(image, dtype=np.float32)
    noisy = pixels + rng.standard_normal(pixels.shape) * sigma
    return Image.fromarray(np.clip(np.rint(noisy), 0, 255).astype(np.uint8))


def inference_root(checkpoint):
    checkpoint = checkpoint.resolve()
    root = PROJECT / "outputs" / "diffusion"
    for size, (_, filename) in PRETRAINED_CHECKPOINTS.items():
        if checkpoint.name == filename:
            return root / "untuned" / str(size)
    if (checkpoint.parent / "settings.json").is_file() and checkpoint.stem.startswith("step_"):
        return checkpoint.parent / "inference"
    return root / "checkpoints" / checkpoint.stem


def numbered_inference_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    number = max(
        (int(path.name[4:]) for path in root.glob("run_*") if path.name[4:].isdigit()),
        default=0,
    ) + 1
    while True:
        path = root / f"run_{number:03d}"
        try:
            path.mkdir()
        except FileExistsError:
            number += 1
        else:
            return path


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
    args = parser.parse_args()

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
        output = numbered_inference_dir(inference_root(checkpoint))
    else:
        output.mkdir(parents=True)

    setup_logger("sr3", output, "inference", screen=True)
    logger = logging.getLogger("sr3")
    settings = {
        "image_id": image_id, "crop_xy": [x, y], "scale": args.scale,
        "model_size": args.model_size, "data_dir": str(args.data_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "sampling_schedule": val_schedule, "seed": args.seed, "device": str(device),
        "color_correction": "lr_rgb_mean",
        "sampler": {"type": "ancestral", "denoiser_calls": steps},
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
        samples = model.super_resolution(condition, continous=True).cpu()
        elapsed = perf_counter() - start
    samples = samples.add(1).div(2).clamp(0, 1)
    prediction = samples[-1].permute(1, 2, 0).mul(255).round().byte().numpy()
    corrected, offset = match_lr_mean(prediction, lr)
    corrected_image = Image.fromarray(corrected)
    grid = make_grid(samples, nrow=4)
    process = grid.permute(1, 2, 0).mul(255).round().byte().numpy()

    for filename, image in {
        "lr.png": lr, "bicubic.png": bicubic, "reference.png": hr,
        f"prediction_{calls}_calls.png": Image.fromarray(prediction),
        f"prediction_{calls}_calls_color_corrected.png": corrected_image,
        "sampling_process.png": Image.fromarray(process),
    }.items():
        image.save(output / filename)

    metrics = ImageMetrics(device)
    reference = np.asarray(hr, dtype=np.float32) / 255
    scores = metrics.score(prediction.astype(np.float32) / 255, reference)
    corrected_scores = metrics.score(corrected.astype(np.float32) / 255, reference)
    baseline = metrics.score(np.asarray(bicubic, dtype=np.float32) / 255, reference)
    (output / "metrics.json").write_text(json.dumps({
        "prediction": scores, "color_corrected": corrected_scores, "bicubic": baseline,
        "lr_rgb_offset": offset.tolist(), "sampling_seconds": elapsed,
    }, indent=2, default=float) + "\n")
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
