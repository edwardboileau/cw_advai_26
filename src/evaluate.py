"""Score a saved super-resolution prediction or a DIV2K bicubic baseline."""

import argparse
import os
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def load_bicubic_x8(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        size = (image.width * 8, image.height * 8)
        upscaled = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    return np.asarray(upscaled, dtype=np.float32) / 255.0


class ImageMetrics:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.inference_mode()
    def score(self, prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
        psnr = peak_signal_noise_ratio(reference, prediction, data_range=1.0)
        ssim = structural_similarity(
            reference, prediction, data_range=1.0, channel_axis=-1
        )
        prediction_tensor = torch.from_numpy(prediction).permute(2, 0, 1)[None]
        reference_tensor = torch.from_numpy(reference).permute(2, 0, 1)[None]
        distance = self.lpips(
            prediction_tensor.to(self.device),
            reference_tensor.to(self.device),
            normalize=True,
        ).item()
        return {"PSNR_dB": psnr, "SSIM": ssim, "LPIPS": distance}


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, nargs="?")
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("--bicubic", type=int, metavar="IMAGE_ID",
                        help="score an 8× bicubic upscale of a DIV2K validation image")
    parser.add_argument("--data-dir", type=Path, default=project_dir / "data",
                        help="DIV2K directory to use with --bicubic")
    args = parser.parse_args()

    if args.bicubic is None:
        if args.prediction is None or args.reference is None:
            parser.error("provide both prediction and reference, or use --bicubic IMAGE_ID")
        prediction = load_rgb(args.prediction)
        reference = load_rgb(args.reference)
    else:
        if args.prediction is not None or args.reference is not None:
            parser.error("--bicubic takes an image ID in place of prediction and reference paths")
        image_id = f"{args.bicubic:04d}"
        lr_path = args.data_dir / "DIV2K_valid_LR_x8" / f"{image_id}x8.png"
        hr_path = args.data_dir / "DIV2K_valid_HR" / f"{image_id}.png"
        try:
            prediction = load_bicubic_x8(lr_path)
        except FileNotFoundError as exc:
            parser.error(str(exc))
        if not hr_path.is_file():
            parser.error(f"missing HR reference: {hr_path}")
        height, width = prediction.shape[:2]
        reference = load_rgb(hr_path)[:height, :width]
    if prediction.shape != reference.shape:
        parser.error(
            f"prediction and HR reference's dimensions don't match"
            f"(got {prediction.shape[:2]} and {reference.shape[:2]})."
        )

    torch_cache = project_dir / "outputs" / "torch_cache"
    if torch_cache.is_dir():
        os.environ.setdefault("TORCH_HOME", str(torch_cache))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = ImageMetrics(device).score(prediction, reference)
    print(f"PSNR:  {scores['PSNR_dB']:.3f} dB")
    print(f"SSIM:  {scores['SSIM']:.4f}")
    print(f"LPIPS: {scores['LPIPS']:.4f}")


if __name__ == "__main__":
    main()
