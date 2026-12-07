"""Train SR3 on aligned DIV2K ×8 patches.

Training loop adapted from Janspiry's sr.py and model/model.py.
See sr3_adapted/LICENSE for the upstream Apache 2.0 license.
"""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from sr3 import (
    PROJECT, add_observation_noise, base_checkpoint_identity, build_model, load_crop,
    decoder_modules, restore_checkpoint, rgb_tensor,
)


class DIV2KPatches(Dataset):
    def __init__(self, root, split, size, scale, noise_levels=(0.0,)):
        self.root = root
        self.split = split
        self.size = size
        self.scale = scale
        self.noise_levels = noise_levels
        lr_dir = root / f"DIV2K_{split}_LR_x8"
        hr_dir = root / f"DIV2K_{split}_HR"
        self.ids = [
            path.stem for path in sorted(hr_dir.glob("*.png"))
            if (lr_dir / f"{path.stem}x8.png").is_file()
        ]
        if not self.ids:
            raise ValueError(f"No paired PNGs in {hr_dir} and {lr_dir}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        lr, bicubic, hr = load_crop(
            self.root, self.ids[index], None, None, self.scale, self.size, self.split
        )
        if any(self.noise_levels):
            sigma = np.random.choice(self.noise_levels) * 255
            lr = add_observation_noise(lr, sigma, np.random)
            bicubic = lr.resize(bicubic.size, Image.Resampling.BICUBIC)
        return {"SR": rgb_tensor(bicubic).mul(2).sub(1),
                "HR": rgb_tensor(hr).mul(2).sub(1),
                "LR_mean": rgb_tensor(lr).mean(dim=(1, 2)).mul(2).sub(1)}


@torch.inference_mode()
def validate(model, dataset, count, schedule, device, writer, step):
    model.eval()
    model.set_new_noise_schedule(schedule, device)
    scores = []
    color_errors = []
    for index in range(min(count, len(dataset))):
        patch = dataset[index]
        condition = patch["SR"].unsqueeze(0).to(device)
        reference = patch["HR"].add(1).div(2)
        prediction = model.super_resolution(condition).cpu().add(1).div(2).clamp(0, 1)
        lr_mean = patch["LR_mean"].add(1).div(2)
        color_errors.append((prediction.mean(dim=(1, 2)) - lr_mean).abs().mean().item())
        mse = (prediction - reference).square().mean()
        scores.append((-10 * torch.log10(mse)).item())
        if index == 0:
            writer.add_images("Validation/crops", torch.stack([
                condition[0].cpu().add(1).div(2), prediction, reference,
            ]), step)
    writer.add_scalar("Validation/PSNR", np.mean(scores), step)
    writer.add_scalar("Validation/LR_RGB_mean_MAE", np.mean(color_errors), step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--model-size", type=int, choices=(128, 512), default=128)
    parser.add_argument("--scale", type=int, choices=(8, 16), default=8)
    parser.add_argument("--steps", type=int, required=True, help="total optimizer steps")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--min-snr-gamma", type=float,
                        help="enable Min-SNR weighting with this positive gamma")
    parser.add_argument("--lr-noise-levels", type=float, nargs="+", default=(0.0,),
                        help="training observation sigmas on the 0–1 scale, sampled uniformly")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--val-every", type=int, default=0, help="0 disables sampling validation")
    parser.add_argument("--val-images", type=int, default=1)
    parser.add_argument("--val-steps", type=int, help="override sampling steps for validation")
    parser.add_argument("--output-dir", type=Path)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--pretrained", type=Path, help="initialize from a generator checkpoint")
    weights.add_argument("--resume", type=Path, help="restore a checkpoint written by this trainer")
    parser.add_argument("--decoder-only", action="store_true",
                        help="train only the selected final decoder stages and output block")
    parser.add_argument("--decoder-stages", type=int,
                        help="number of final decoder stages to train (default: 1)")
    parser.add_argument("--base-checkpoint", type=Path,
                        help="location of the original weights if moved since fine-tuning")
    args = parser.parse_args()
    if args.decoder_only and not (args.pretrained or args.resume):
        parser.error("--decoder-only requires --pretrained or a decoder-only --resume")
    if args.decoder_stages is not None and not (args.decoder_only or args.resume):
        parser.error("--decoder-stages requires --decoder-only or a decoder-only --resume")
    if args.base_checkpoint and not args.resume:
        parser.error("--base-checkpoint requires --resume")
    if min(args.steps, args.batch_size, args.log_every, args.save_every, args.val_images) < 1:
        parser.error("steps, batch size, log interval, save interval and validation images must be positive")
    if args.val_every < 0 or (args.val_steps is not None and args.val_steps < 1):
        parser.error("validation interval must be nonnegative and validation steps must be positive")
    if args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("learning rate must be finite and positive")
    if any(not np.isfinite(level) or level < 0 for level in args.lr_noise_levels):
        parser.error("--lr-noise-levels must be finite and nonnegative")
    if args.min_snr_gamma is not None and (
        not np.isfinite(args.min_snr_gamma) or args.min_snr_gamma <= 0
    ):
        parser.error("--min-snr-gamma must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config_name = "model_config.json" if args.model_size == 128 else "model_config_512.json"
    config = json.loads(Path(__file__).with_name("sr3_adapted").joinpath(config_name).read_text())
    if args.decoder_stages is not None:
        depth = len(config["unet"]["channel_multiplier"])
        if not 1 <= args.decoder_stages <= depth:
            parser.error(f"--decoder-stages must be between 1 and {depth}")
    train_schedule = config["beta_schedule"]["train"]
    val_schedule = dict(config["beta_schedule"]["val"])
    if args.val_steps is not None:
        val_schedule["n_timestep"] = args.val_steps
    try:
        train_set = DIV2KPatches(args.data_dir, "train", args.model_size, args.scale, args.lr_noise_levels)
        val_set = (
            DIV2KPatches(args.data_dir, "valid", args.model_size, args.scale)
            if args.val_every else None
        )
    except ValueError as error:
        parser.error(str(error))

    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    model = build_model(config)
    step = 0
    checkpoint = None
    base = None
    decoder_stages = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (checkpoint["model_size"], checkpoint["scale"]) != (args.model_size, args.scale):
            parser.error("resume checkpoint requires the original model size and scale")
        step = checkpoint["step"]
        if step >= args.steps:
            parser.error("--steps must exceed the checkpoint's completed steps")
        if checkpoint.get("decoder_lora_rank") or checkpoint.get("decoder_lr_conditioning"):
            parser.error("legacy LoRA and LR-conditioned checkpoints are supported for inference only")
        if "decoder_weights" in checkpoint:
            decoder_stages = checkpoint.get("decoder_stages", 1)
            if args.decoder_stages is not None and args.decoder_stages != decoder_stages:
                parser.error("--decoder-stages must match the resume checkpoint")
        elif args.decoder_only or args.decoder_stages is not None:
            parser.error("decoder-only training cannot resume a full-model checkpoint")
        try:
            base = restore_checkpoint(model, config, checkpoint, args.base_checkpoint)
        except ValueError as error:
            parser.error(str(error))
    elif args.pretrained:
        if args.decoder_only:
            decoder_stages = args.decoder_stages if args.decoder_stages is not None else 1
            base = base_checkpoint_identity(args.pretrained)
        model.load_state_dict(torch.load(args.pretrained, map_location="cpu", weights_only=True))
    saved_objectives = checkpoint.get("objectives", {}) if checkpoint is not None else {}
    if any(value for key, value in saved_objectives.items() if key != "min_snr_gamma"):
        parser.error("this checkpoint used an experimental training loss and is supported for inference only")
    gamma = args.min_snr_gamma if args.min_snr_gamma is not None else saved_objectives.get("min_snr_gamma")
    objectives = {"min_snr_gamma": gamma}
    model.to(device)
    tuned_modules = (decoder_modules(model, config, decoder_stages)
                     if base else [])
    if base:
        model.requires_grad_(False)
        for module in tuned_modules:
            module.requires_grad_(True)
    trainable = {name: parameter for name, parameter in model.named_parameters()
                 if parameter.requires_grad}

    def set_training_mode():
        model.train()
        if base:
            model.denoise_fn.eval()
            for module in tuned_modules:
                module.train()

    set_training_mode()
    model.set_loss(device)
    default_lr = 1e-4 if args.model_size == 128 else 3e-6
    optimizer = torch.optim.Adam(trainable.values(), lr=args.lr or default_lr)
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        if args.lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        del checkpoint

    output = args.output_dir
    if output is None:
        root = PROJECT / "outputs" / "diffusion"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix=f"train_sr3_x{args.scale}_{args.model_size}_", dir=root))
    else:
        output.mkdir(parents=True)
    settings = dict(vars(args), decoder_only=base is not None, decoder_stages=decoder_stages,
                    base_checkpoint=base,
                    lr=optimizer.param_groups[0]["lr"])
    settings.update(objectives)
    (output / "settings.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")
    print(f"Trainable parameters: {sum(p.numel() for p in trainable.values()):,}", flush=True)
    print(f"Training on {len(train_set)} pairs. Output: {output}", flush=True)

    with SummaryWriter(log_dir=str(output)) as writer:
        while step < args.steps:
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                optimizer.zero_grad()
                loss, terms = model.training_losses(batch, **objectives)
                loss.backward()
                optimizer.step()
                step += 1
                if step == 1 or step % args.log_every == 0 or step == args.steps:
                    values = {name: term.detach().item() for name, term in terms.items()}
                    if len(values) > 1:
                        values["objective"] = loss.item()
                    for name, value in values.items():
                        writer.add_scalar(f"Training/{name}", value, step)
                    message = ", ".join(f"{name}={value:.5f}" for name, value in values.items())
                    print(f"Step {step}/{args.steps}, {message}", flush=True)
                if val_set is not None and step % args.val_every == 0:
                    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices):
                        torch.random.default_generator.manual_seed(args.seed)
                        if devices:
                            torch.cuda.manual_seed(args.seed)
                        validate(model, val_set, args.val_images, val_schedule, device, writer, step)
                    model.set_new_noise_schedule(train_schedule, device)
                    set_training_mode()
                if step % args.save_every == 0 or step == args.steps:
                    path = output / f"step_{step:08d}.pth"
                    temporary = path.with_suffix(".tmp")
                    state = {
                        "optimizer": optimizer.state_dict(), "step": step,
                        "model_size": args.model_size, "scale": args.scale,
                        "objectives": objectives,
                    }
                    if base:
                        state["base_checkpoint"] = base
                        state["decoder_stages"] = decoder_stages
                        state["decoder_weights"] = {
                            name: parameter.detach() for name, parameter in trainable.items()
                        }
                    else:
                        state["model"] = model.state_dict()
                    torch.save(state, temporary)
                    temporary.replace(path)
                if step == args.steps:
                    break


if __name__ == "__main__":
    main()
