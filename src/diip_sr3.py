"""Optimise the starting noise of anchored SR3 to match a DIP prediction."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.checkpoint import checkpoint
from torch.utils.tensorboard import SummaryWriter

from ed_sr3.sr3 import (
    PROJECT, PRETRAINED_CHECKPOINTS, add_observation_noise, default_checkpoint, load_model, rgb_tensor,
)
from ed_sr3.sr3_fast import load_lr_crop, load_reference
from ed_sr3.sr3_respaced_ddim import indices


def denoise(model, condition, noise, calls, anchor_alpha, gradients, *, anchor=None):
    alphas = model.alphas_cumprod
    start = int((alphas - anchor_alpha).abs().argmin().item())
    grid = indices(start + 1, calls)
    alpha = alphas[start]
    if anchor is None:
        anchor = condition
    image = alpha.sqrt() * anchor + (1 - alpha).sqrt() * noise
    for position, timestep in enumerate(grid):
        alpha = alphas[timestep]
        previous = alphas[grid[position + 1]] if position + 1 < len(grid) else torch.ones_like(alpha)
        level = alpha.sqrt().expand(image.shape[0], 1)
        model_input = torch.cat((condition, image), dim=1)
        if gradients:
            predicted_noise = checkpoint(model.denoise_fn, model_input, level, use_reentrant=False)
        else:
            predicted_noise = model.denoise_fn(model_input, level)
        clean = ((image - (1 - alpha).sqrt() * predicted_noise) / alpha.sqrt()).clamp(-1, 1)
        predicted_noise = (image - alpha.sqrt() * clean) / (1 - alpha).sqrt()
        image = previous.sqrt() * clean + (1 - previous).sqrt() * predicted_noise
    return image


def save_prediction(tensor, path):
    array = tensor.detach().clamp(-1, 1).add(1).mul(127.5)
    array = array[0].permute(1, 2, 0).round().byte().cpu().numpy()
    Image.fromarray(array).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=PROJECT / 'data')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--base-checkpoint', type=Path)
    parser.add_argument('--lr-noise-sigma', type=float, default=0, help='observation noise in 0–255 units')
    parser.add_argument('--lr-noise-seed', type=int, default=0)
    parser.add_argument('--blur-sigma', type=float, default=2.05, help='guidance blur in HR pixels; 0 disables blur')
    parser.add_argument('--model-size', type=int, choices=(128, 512), default=128)
    parser.add_argument('--image-id', type=int, default=801)
    parser.add_argument('--crop', type=int, nargs=2, default=(32, 32))
    parser.add_argument('--scale', type=int, choices=(8, 16), default=8)
    parser.add_argument('--calls', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=0.007)
    parser.add_argument('--anchor-alpha', type=float, default=0.25)
    parser.add_argument('--seeds', type=int, nargs='+', default=(123,))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--dip-target', type=Path, required=True,
                        help='DIP prediction already aligned to the selected HR crop')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if args.iterations < 1 or args.calls < 2 or not 0 < args.anchor_alpha < 1:
        parser.error('iterations must be positive, calls at least 2, and anchor alpha between 0 and 1')
    if not all(np.isfinite(value) and value >= 0 for value in (args.blur_sigma, args.lr_noise_sigma)):
        parser.error('blur and observation noise must be finite and nonnegative')
    with Image.open(args.dip_target) as image:
        if image.size != (args.model_size, args.model_size):
            parser.error(f'DIP target must be {args.model_size}×{args.model_size} pixels')
        dip_target = image.convert('RGB')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config_name, checkpoint_name = PRETRAINED_CHECKPOINTS[args.model_size]
    config_dir = Path(__file__).resolve().parent / 'ed_sr3' / 'sr3_adapted'
    config = json.loads((config_dir / config_name).read_text())
    checkpoint_path = args.checkpoint or default_checkpoint(checkpoint_name)
    device = torch.device(args.device)
    model = load_model(config, checkpoint_path, device, args.base_checkpoint)
    model.set_new_noise_schedule(config['beta_schedule']['val'], device)
    model.eval().requires_grad_(False)
    image_id = f'{args.image_id:04d}'
    lr, bicubic = load_lr_crop(args.data_dir, image_id, *args.crop, args.scale, args.model_size)
    if args.lr_noise_sigma:
        lr = add_observation_noise(lr, args.lr_noise_sigma, np.random.default_rng(args.lr_noise_seed))
        bicubic = lr.resize(bicubic.size, Image.Resampling.BICUBIC)
    condition = rgb_tensor(bicubic)[None].mul(2).sub(1).to(device)
    target = rgb_tensor(dip_target)[None].mul(2).sub(1).to(device)
    dip_target.save(args.output_dir / 'dip_target.png')
    if args.blur_sigma:
        grid = torch.arange(-4, 5, device=device, dtype=condition.dtype)
        kernel = torch.exp(-0.5 * (grid / args.blur_sigma).square())
        kernel = kernel / kernel.sum()
        kernel = torch.outer(kernel, kernel)[None, None].expand(3, 1, 9, 9).contiguous()

    def blur(image):
        if not args.blur_sigma:
            return image
        return F.conv2d(F.pad(image, (4, 4, 4, 4), mode='reflect'), kernel, groups=3)

    target = blur(target)
    lr.save(args.output_dir / 'lr.png')
    bicubic.save(args.output_dir / 'bicubic.png')
    start_time = perf_counter()
    for seed in args.seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(condition.shape, generator=generator, device=device)
        with torch.no_grad():
            result = denoise(model, condition, noise, args.calls, args.anchor_alpha, False)
        save_prediction(result, args.output_dir / f'seed_{seed}.png')
        if seed == args.seeds[0]:
            initial_noise = noise
    noise = torch.nn.Parameter(initial_noise.clone())
    optimizer = torch.optim.Adam([noise], lr=args.learning_rate)
    losses = []
    with SummaryWriter(log_dir=str(args.output_dir)) as writer:
        for step in range(1, args.iterations + 1):
            optimizer.zero_grad(set_to_none=True)
            result = denoise(model, condition, noise, args.calls, args.anchor_alpha, True)
            loss = F.mse_loss(blur(result), target)
            loss.backward()
            optimizer.step()
            loss_value = loss.item()
            losses.append(loss_value)
            writer.add_scalar('loss/dip_mse', loss_value, step)
            print(f'iteration {step}/{args.iterations} loss={loss_value:.6f}', flush=True)
    with torch.no_grad():
        result = denoise(model, condition, noise, args.calls, args.anchor_alpha, False)
    save_prediction(result, args.output_dir / 'optimized.png')
    settings = vars(args).copy()
    settings.update(checkpoint=str(checkpoint_path), losses=losses,
                    elapsed_seconds=perf_counter() - start_time)
    (args.output_dir / 'settings.json').write_text(json.dumps(settings, indent=2, default=str))

    # Read the HR reference only after all predictions are saved.
    reference = load_reference(args.data_dir, image_id, *args.crop, args.scale, args.model_size)
    reference.save(args.output_dir / 'reference.png')
    from evaluate import ImageMetrics, load_rgb
    metrics = ImageMetrics(device)
    reference_array = np.asarray(reference, dtype=np.float32) / 255.0
    scores = {}
    predictions = ['bicubic', *(f'seed_{seed}' for seed in args.seeds), 'optimized']
    predictions.append('dip_target')
    for name in predictions:
        path = args.output_dir / f'{name}.png'
        scores[path.stem] = {
            name: float(value)
            for name, value in metrics.score(load_rgb(path), reference_array).items()
        }
    (args.output_dir / 'metrics.json').write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
