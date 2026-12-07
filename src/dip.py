import argparse
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from collections.abc import Sequence
from time import perf_counter

project_dir = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    torch_cache = project_dir / "outputs" / "torch_cache"
    if torch_cache.is_dir():
        os.environ.setdefault("TORCH_HOME", str(torch_cache))

    # Set the allocator default before importing PyTorch.
    if "PYTORCH_ALLOC_CONF" not in os.environ:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

from evaluate import ImageMetrics
from ed_sr3.sr3 import add_observation_noise, load_crop, rgb_tensor
from lab2_adapted.skip import skip

def timestamp():
    if device.type == "cuda":
        torch.cuda.synchronize()
    return perf_counter()

#one image or sequence of images side by side. Each image is a tensor shaped [3, H, W] or [1, 3, H, W],
#with RGB pixel values between 0 and 1. either all titles or no titles please
def display_images(
    images: torch.Tensor | Sequence[torch.Tensor],
    titles: str | Sequence[str] | None = None,
) -> None:
    if isinstance(images, torch.Tensor):
        images = [images]
    if not images:
        raise ValueError("Provide at least one image")

    if titles is None:
        titles = [""] * len(images)
    elif isinstance(titles, str):
        titles = [titles]
    if len(titles) != len(images):
        raise ValueError("Provide one title per image")

    for image in images:
        if not isinstance(image, torch.Tensor):
            raise TypeError("Each image must be a torch.Tensor")
        if not (
            (image.ndim == 3 and image.shape[0] == 3)
            or (image.ndim == 4 and image.shape[:2] == (1, 3))
        ):
            raise ValueError("Each image must have shape [3, H, W] or [1, 3, H, W]")

    fig, axes = plt.subplots(1, len(images), figsize=(6 * len(images), 5), squeeze=False)
    for ax, image, title in zip(axes[0], images, titles):
        if image.ndim == 4:
            image = image[0]
        # Move colour channels last for plotting.
        ax.imshow(image.detach().cpu().permute(1, 2, 0).numpy())
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit DIP to a DIV2K validation image.")
    parser.add_argument("--image-id", type=int, default=801)
    parser.add_argument(
        "--data-dir", type=Path, default=project_dir / "data",
        help="directory containing DIV2K_valid_HR and DIV2K_valid_LR_x8",
    )
    parser.add_argument("--lr", type=float, default=0.0075)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument(
        "--activation", choices=("leaky_relu", "relu"), default="leaky_relu",
        help="hidden-layer activation",
    )
    parser.add_argument(
        "--input-noise-std", type=float, default=0.0,
        help="standard deviation of fresh Gaussian noise added to the network input each step",
    )
    parser.add_argument("--crop", type=int, nargs=2, metavar=("X", "Y"),
                        help="LR crop origin at the requested scale")
    parser.add_argument("--crop-size", type=int, default=512, help="HR crop size when using --crop")
    parser.add_argument("--scale", type=int, choices=(8, 16), default=8)
    parser.add_argument("--lr-noise-sigma", type=float, default=0, help="observation noise in 0–255 units")
    parser.add_argument("--lr-noise-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--detach", action="store_true", help="run in a detached tmux session")
    args = parser.parse_args()
    if args.steps < 1 or args.channels < 1:
        parser.error("--steps and --channels must be positive")
    if not math.isfinite(args.input_noise_std) or args.input_noise_std < 0:
        parser.error("--input-noise-std must be finite and non-negative")
    if not math.isfinite(args.lr_noise_sigma) or args.lr_noise_sigma < 0:
        parser.error("--lr-noise-sigma must be finite and nonnegative")
    if args.crop and (args.crop_size < 64 or args.crop_size % 32):
        parser.error("--crop-size must be a multiple of 32 and at least 64")
    if args.detach:
        # A dedicated tmux server inherits the launching terminal's environment.
        session = f"dip-{args.image_id:04d}-{os.getpid()}"
        tmux = ["tmux", "-L", session]
        training_args = [
            arg for arg in sys.argv[1:]
            if not (arg.startswith("--det") and "--detach".startswith(arg))
        ]
        training_command = shlex.join([
            sys.executable, "-u", str(Path(__file__).resolve()), *training_args,
        ])
        try:
            subprocess.run([
                *tmux, "new-session", "-d", "-s", session, "-c", str(Path.cwd()),
                f"exec {training_command}",
                ";", "set-option", "-w", "-t", session, "remain-on-exit", "on",
            ], check=True)
        except FileNotFoundError:
            parser.exit(1, "--detach requires tmux on the workstation.\n")
        except subprocess.CalledProcessError as exc:
            parser.exit(1, f"tmux launch failed (exit status {exc.returncode}).\n")
        print(f"Started tmux session {session}.")
        print(shlex.join([*tmux, "attach", "-t", session]))
        sys.exit(0)

    image_id = f"{args.image_id:04d}"
    output_dir = args.output_dir
    if output_dir is None:
        root = project_dir / "outputs" / "dip" / image_id
        root.mkdir(parents=True, exist_ok=True)
        run_number = max(
            (int(path.name[4:]) for path in root.glob("run_*")
             if path.name[4:].isdigit()),
            default=0,
        ) + 1
        while True:
            output_dir = root / f"run_{run_number:03d}"
            try:
                output_dir.mkdir()
            except FileExistsError:
                run_number += 1
            else:
                break
    else:
        output_dir.mkdir(parents=True)
    print(f"Saving images to: {output_dir}")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")


    if args.seed is not None:
        torch.manual_seed(args.seed)

    try:
        if args.crop:
            lr, _, hr = load_crop(args.data_dir, image_id, *args.crop, args.scale, args.crop_size)
        else:
            with Image.open(args.data_dir / f"DIV2K_valid_LR_x8/{image_id}x8.png") as image:
                lr = image.convert("RGB")
            if args.scale == 16:
                width, height = lr.width // 2, lr.height // 2
                lr = lr.crop((0, 0, 2 * width, 2 * height))
                lr = lr.resize((width, height), Image.Resampling.BICUBIC)
            with Image.open(args.data_dir / f"DIV2K_valid_HR/{image_id}.png") as image:
                hr = image.convert("RGB").crop((0, 0, lr.width * args.scale, lr.height * args.scale))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    lr = add_observation_noise(lr, args.lr_noise_sigma, np.random.default_rng(args.lr_noise_seed))
    lr_image = rgb_tensor(lr).unsqueeze(0).to(device)
    hr_image = rgb_tensor(hr).unsqueeze(0)
    hr_width, hr_height = hr.size

    #create the fixed network input image
    fixed_random_noise = torch.rand(1, 32, hr_height, hr_width, device = device) * 0.1
    net_input = fixed_random_noise

    #test by adding the low res/high res images and the first three channels 
    #of the 32 channel noise image to the matplotlib plot
    display_images([lr_image, hr_image, fixed_random_noise[:, :3] / 0.1], ["LR", "HR", "Noise (first 3 channels)"])
    
    #plt.show() #use this to have images just appear on the screen
    plt.savefig(output_dir / "plot.png", dpi=150, bbox_inches="tight") #use this to save images

    input_noise_std = args.input_noise_std
    if input_noise_std > 0:
        # Reuse the training input on the GPU and keep the fixed copy on the host.
        fixed_random_noise = net_input.to("cpu", copy=True)
        input_noise = torch.empty_like(net_input[:, :1])

    #create network as in dip paper
    net = skip(
        num_input_channels=32,
        num_output_channels=3,
        num_channels_down=[args.channels] * 5,
        num_channels_up=[args.channels] * 5,
        num_channels_skip=[4] * 5,
        filter_size_down=3,
        filter_size_up=3,
        filter_skip_size=1,
        pad="reflection",
        upsample_mode="bilinear",
        downsample_mode="stride",
        act_fun={"leaky_relu": "LeakyReLU", "relu": "ReLU"}[args.activation],
        need_sigmoid=True,
        need_bias=True,
        need1x1_up=True,
    ).to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    num_steps = args.steps
    log_every = 50
    save_every = 200
    metrics = ImageMetrics(device)
    reference_rgb = hr_image[0].permute(1, 2, 0).numpy()
    bicubic = lr.resize(hr.size, Image.Resampling.BICUBIC)
    bicubic_scores = metrics.score(np.asarray(bicubic, dtype=np.float32) / 255, reference_rgb)
    print(f"Bicubic ×{args.scale} | " + " | ".join(
        f"{name}: {value:.4f}" for name, value in bicubic_scores.items()
    ))
    run_summary = (
        f"Image: {image_id}\n"
        f"Data directory: {args.data_dir.resolve()}\n"
        f"Learning rate: {args.lr}\n"
        f"Seed: {args.seed}\n"
        f"Scale: {args.scale}\n"
        f"Crop: {args.crop}\n"
        f"Observation noise (0–255): {args.lr_noise_sigma}\n"
        f"Observation noise seed: {args.lr_noise_seed}\n"
        f"Channels: {args.channels}\n"
        f"Hidden activation: {args.activation}\n"
        f"Input noise standard deviation: {args.input_noise_std}\n"
        f"Device: {device}\n"
        f"Input shape: {tuple(fixed_random_noise.shape)}\n"
        f"LR shape: {tuple(lr_image.shape)}\n"
        f"Steps: {num_steps}\n"
        f"Log metrics every: {log_every} steps\n"
        f"Save predictions every: {save_every} steps\n"
        f"Parameters: {sum(p.numel() for p in net.parameters()):,}\n"
        f"Trainable parameters: {sum(p.numel() for p in net.parameters() if p.requires_grad):,}\n"
        f"Optimizer:\n{optimizer}\n\n"
        f"Model architecture:\n{net}\n\n"
    )

    #summarywriter writes tensorflow logs for the run
    with SummaryWriter(log_dir=str(output_dir)) as writer:
        writer.add_text("Run/settings", "```text\n" + run_summary + "\n```", 0)
        writer.add_image("Images/LR", lr_image[0].detach().cpu(), 0)
        writer.add_image("Images/HR_reference", hr_image[0], 0)
        writer.add_custom_scalars({"DIP vs bicubic": {
            name: ["Multiline", [f"Metrics/{name}", f"Bicubic/{name}"]]
            for name in bicubic_scores
        }})
        for name, value in bicubic_scores.items():
            writer.add_scalar(f"Bicubic/{name}", value, 0)
        writer.flush()

        for step in range(num_steps):
            this_step_is_logged = (step + 1) % log_every == 0 or step + 1 == num_steps
            optimizer.zero_grad()
            if this_step_is_logged:
                t0 = timestamp()

            # add independent gaussian noise at each pixel if input_noise_std > 0
            if input_noise_std > 0:
                net_input.copy_(fixed_random_noise)
                for channel in net_input.split(1, dim=1):
                    input_noise.normal_(std=input_noise_std)
                    channel.add_(input_noise)
            predicted_hr = net(net_input)
            if this_step_is_logged:
                t1 = timestamp()

            predicted_lr = torch.nn.functional.interpolate(
                predicted_hr,
                size=lr_image.shape[-2:],
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            #maybe test the other downsampler?
            loss = torch.nn.functional.mse_loss(predicted_lr, lr_image)
            if this_step_is_logged:
                t2 = timestamp()

            loss.backward()
            optimizer.step()
            if this_step_is_logged:
                t3 = timestamp()

            if this_step_is_logged:
                # Render the updated weights using the same input and batch
                # statistics while keeping the training buffers untouched.
                with torch.no_grad():
                    buffers = {name: buffer.clone() for name, buffer in net.named_buffers()}
                    prediction = torch.func.functional_call(net, buffers, (net_input,))[0].cpu()
                image = prediction.permute(1, 2, 0).numpy()
                render_seconds = timestamp() - t3
                save_seconds = 0.0
                if (step + 1) % save_every == 0 or step + 1 == num_steps:
                    prediction_path = output_dir / f"prediction_{step + 1}.png"
                    plt.imsave(prediction_path, image)
                    save_seconds = timestamp() - t3 - render_seconds
                    writer.add_scalar("Timing/save_png_seconds", save_seconds, step + 1)
                    writer.add_image("Images/prediction", prediction, step + 1)

                # Match Matplotlib's PNG quantization at every metrics checkpoint.
                prediction_rgb = (image * 255).astype(np.uint8).astype(np.float32) / 255.0
                scores = metrics.score(prediction_rgb, reference_rgb)
                for name, value in scores.items():
                    writer.add_scalar(f"Metrics/{name}", value, step + 1)
                    writer.add_scalar(f"Bicubic/{name}", bicubic_scores[name], step + 1)

                timing = (
                    f"Step {step + 1} | Forward: {t1-t0:.3f}s | "
                    f"Downsample + loss: {t2-t1:.3f}s | "
                    f"Backward + update: {t3-t2:.3f}s | "
                    f"Render: {render_seconds:.3f}s | Save: {save_seconds:.3f}s | Loss: {loss.item():.6f}"
                )
                print(timing)
                writer.add_scalar("Loss/LR_MSE", loss.item(), step + 1)
                writer.add_scalar("Training/Learning_rate", args.lr, step + 1)
                writer.add_scalar("Training/Input_noise_std", input_noise_std, step + 1)
                writer.add_scalar("Timing/forward_seconds", t1 - t0, step + 1)
                writer.add_scalar("Timing/downsample_loss_seconds", t2 - t1, step + 1)
                writer.add_scalar("Timing/backward_update_seconds", t3 - t2, step + 1)
                writer.flush()
