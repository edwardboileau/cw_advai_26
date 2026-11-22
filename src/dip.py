import argparse
import os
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

from evaluate import ImageMetrics, load_bicubic_x8, load_rgb
from lab2_adapted.skip import skip

data_dir = project_dir / "data"

def timestamp():
    if device.type == "cuda":
        torch.cuda.synchronize()
    return perf_counter()

def load_image(path):
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)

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
    parser.add_argument("--lr", type=float, default=0.0075)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.steps < 1 or args.channels < 1:
        parser.error("--steps and --channels must be positive")

    output_dir = args.output_dir
    if output_dir is None:
        root = project_dir / "outputs"
        run_number = max(
            (int(path.name[4:]) for path in root.glob("run_*")
             if path.name[4:].isdigit()),
            default=0,
        ) + 1
        output_dir = root / f"run_{run_number:03d}"
    output_dir.mkdir(parents=True)
    print(f"Saving images to: {output_dir}")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")


    if args.seed is not None:
        torch.manual_seed(args.seed)

    image_id = f"{args.image_id:04d}"
    lr_path = data_dir / f"DIV2K_valid_LR_x8/{image_id}x8.png"
    lr_image = load_image(lr_path).to(device)
    hr_image = load_image(data_dir / f"DIV2K_valid_HR/{image_id}.png")
    hr_height, hr_width = (size * 8 for size in lr_image.shape[-2:])
    # DIV2K bicubic LR images are generated after cropping HR to a multiple of 8.
    hr_image = hr_image[..., :hr_height, :hr_width]

    #create the fixed network input image
    fixed_random_noise = torch.rand(1, 32, hr_height, hr_width, device = device) * 0.1

    #test by adding the low res/high res images and the first three channels 
    #of the 32 channel noise image to the matplotlib plot
    display_images([lr_image, hr_image, fixed_random_noise[:, :3] / 0.1], ["LR", "HR", "Noise (first 3 channels)"])
    
    #plt.show() #use this to have images just appear on the screen
    plt.savefig(output_dir / "plot.png", dpi=150, bbox_inches="tight") #use this to save images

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
        act_fun="LeakyReLU",
        need_sigmoid=True,
        need_bias=True,
        need1x1_up=True,
    ).to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    num_steps = args.steps
    log_every = 50
    metrics = ImageMetrics(device)
    reference_rgb = hr_image[0].permute(1, 2, 0).numpy()
    bicubic_scores = metrics.score(load_bicubic_x8(lr_path), reference_rgb)
    print("Bicubic ×8 | " + " | ".join(
        f"{name}: {value:.4f}" for name, value in bicubic_scores.items()
    ))
    run_summary = (
        f"Image: {image_id}\n"
        f"Learning rate: {args.lr}\n"
        f"Seed: {args.seed}\n"
        f"Channels: {args.channels}\n"
        f"Device: {device}\n"
        f"Input shape: {tuple(fixed_random_noise.shape)}\n"
        f"LR shape: {tuple(lr_image.shape)}\n"
        f"Steps: {num_steps}\n"
        f"Log every: {log_every} steps\n"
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

            predicted_hr = net(fixed_random_noise)
            if this_step_is_logged:
                t1 = timestamp()

            predicted_lr = torch.nn.functional.interpolate(
                predicted_hr,
                size=lr_image.shape[-2:],
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            loss = torch.nn.functional.mse_loss(predicted_lr, lr_image)
            if this_step_is_logged:
                t2 = timestamp()

            loss.backward()
            optimizer.step()
            if this_step_is_logged:
                t3 = timestamp()

            if this_step_is_logged:
                prediction = predicted_hr[0].detach().cpu()
                image = prediction.permute(1, 2, 0).numpy()
                prediction_path = output_dir / f"prediction_{step + 1}.png"
                plt.imsave(prediction_path, image)
                t4 = timestamp()

                scores = metrics.score(load_rgb(prediction_path), reference_rgb)
                for name, value in scores.items():
                    writer.add_scalar(f"Metrics/{name}", value, step + 1)
                    writer.add_scalar(f"Bicubic/{name}", bicubic_scores[name], step + 1)

                timing = (
                    f"Step {step + 1} | Forward: {t1-t0:.3f}s | "
                    f"Downsample + loss: {t2-t1:.3f}s | "
                    f"Backward + update: {t3-t2:.3f}s | "
                    f"Save: {t4-t3:.3f}s | Loss: {loss.item():.6f}"
                )
                print(timing)
                writer.add_scalar("Loss/LR_MSE", loss.item(), step + 1)
                writer.add_scalar("Timing/forward_seconds", t1 - t0, step + 1)
                writer.add_scalar("Timing/downsample_loss_seconds", t2 - t1, step + 1)
                writer.add_scalar("Timing/backward_update_seconds", t3 - t2, step + 1)
                writer.add_scalar("Timing/save_png_seconds", t4 - t3, step + 1)
                writer.add_image("Images/prediction", prediction, step + 1)
                writer.flush()
