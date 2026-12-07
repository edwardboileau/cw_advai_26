# Advanced Visual AI coursework

Single-image super-resolution on DIV2K with Deep Image Prior (DIP), SR3,
and DIP-guided diffusion. The [report](report/main.pdf) describes the methods
and held-out benchmark. All run commands below use the code in [src](src).
Run them from the coursework repository root.

## Setup

Create a Python 3.11 environment and install the dependencies.

```bash
conda create -n advai python=3.11 pip
conda activate advai
python -m pip install -r requirements.txt
```

Download the DIV2K validation HR images and NTIRE 2018 Track 1 bicubic ×8
LR images from the [DIV2K dataset page](https://data.vision.ee.ethz.ch/cvl/DIV2K/).
Use the directory names below. Add the matching training folders for
fine-tuning. For the example commands, the validation folders only need
`0824.png` and `0824x8.png`, respectively.

```text
data/
├── DIV2K_valid_HR/
├── DIV2K_valid_LR_x8/
├── DIV2K_train_HR/        # fine-tuning only
└── DIV2K_train_LR_x8/     # fine-tuning only
```

DIP needs no checkpoint. For SR3 and the hybrid, put Janspiry's
`I830000_E32_gen.pth` in `checkpoints/`. The 128-pixel variant uses
`I640000_E37_gen.pth`. Download the matching generator file from the
[512-pixel checkpoint folder](https://drive.google.com/drive/folders/1mCiWhFqHyjt5zE4IdA41fjFwCYdqDzSF?usp=sharing)
or the [128-pixel checkpoint folder](https://drive.google.com/drive/folders/12jh0K8XoM1FqpeByXvugHHAF3oAZ8KRu?usp=sharing).

The report used these fine-tuned decoder checkpoints. Put whichever files
you have in `checkpoints/` under the names below, or pass their locations
with `--checkpoint`. Each decoder checkpoint also requires the original
512-pixel generator. Use `--base-checkpoint PATH` if it is stored elsewhere.
The loader verifies the original file's SHA-256.

| Condition | Fine-tuned file | Report run |
| --- | --- | --- |
| Clean ×8 | `sr3-clean-x8.pth` | R130, step 11,200 |
| Noisy ×8, both noise levels | `sr3-noisy-x8.pth` | R134, step 11,200 |
| Clean ×16 | `sr3-clean-x16.pth` | R139, step 3,000 of the continuation |

For a pretrained-only run, omit `--checkpoint` and the command loads the
original generator. Scoring uses PSNR, SSIM and AlexNet LPIPS. The first
LPIPS run downloads AlexNet weights if they are missing from the PyTorch cache.

## Try the three methods on the same crop

The examples use held-out image 0824. GPU runs use `--device cuda`. For a
short CPU smoke test, use `--device cpu`, a 128-pixel HR crop
(`--crop-size 128` for DIP and `--model-size 128` for SR3 and the hybrid),
the matching pretrained generator, and fewer DIP steps, DDIM calls and
hybrid iterations. Use a fresh output directory for each run.

### Deep Image Prior

```bash
python src/dip.py --image-id 0824 --crop 62 14 --crop-size 512 --scale 8 \
  --channels 128 --activation relu --lr 0.0025 --input-noise-std 0.02 \
  --seed 42 --steps 4000 --device cuda --output-dir outputs/example-dip
```

Omit `--crop` to fit the complete image. The example saves
`outputs/example-dip/prediction_4000.png`, which can serve as the hybrid
target. The report's clean ×8 hybrid used a separate DIP fit with
`--lr 0.005` and the same input perturbation of `0.02`. To use that target,
run DIP again with those settings and choose a fresh output directory.

### SR3 with anchored DDIM

```bash
python src/ed_sr3/sr3_fast.py --image-id 0824 --crop 62 14 --scale 8 \
  --model-size 512 --checkpoint checkpoints/sr3-clean-x8.pth \
  --ddim-steps 64 --ddim-anchor-alpha 0.25 --ddim-eta 1 --seed 123 \
  --device cuda --output-dir outputs/example-sr3
```

The report used the colour-corrected output,
`prediction_2000_color_corrected.png`. Use `--no-reference` to generate
predictions when the matching HR image is unavailable. The original
ancestral sampler uses the same checkpoint and crop. For example:

```bash
python src/ed_sr3/sr3.py --image-id 0824 --crop 62 14 --scale 8 \
  --model-size 512 --checkpoint checkpoints/sr3-clean-x8.pth --seed 123 \
  --device cuda --output-dir outputs/example-ancestral
```

For complete LR images, see the [tiled inference command](sr3_tiled_opt_in/README.md).

### DIP-guided diffusion

Use a DIP PNG from the same observation, crop and scale. Pass its path with
`--dip-target`.

```bash
python src/diip_sr3.py --image-id 0824 --crop 62 14 --scale 8 --model-size 512 \
  --checkpoint checkpoints/sr3-clean-x8.pth \
  --calls 8 --iterations 20 --learning-rate 0.007 --anchor-alpha 0.25 \
  --blur-sigma 2.05 --seeds 123 --dip-target outputs/example-dip/prediction_4000.png \
  --device cuda --output-dir outputs/example-hybrid
```

The script saves the unguided seed prediction and `optimized.png`.
`--blur-sigma` is measured in HR pixels. Set it to zero for pixelwise guidance
without blur.

### ×16 and noisy inputs

- For clean ×16, use `--scale 16 --crop 31 7` in all three commands above
  and the ×16 decoder checkpoint in the SR3 commands. Coordinates are in
  LR pixels at the selected scale. The code extracts the corresponding ×8
  patch and then downsamples it by two.
- For noisy ×8, use the same ×8 crop and pass
  `--lr-noise-sigma 5.1 --lr-noise-seed 62824` to all three commands. For
  the higher noise condition use `15.3` instead of `5.1`. These are the
  report's 0.02 and 0.06 observation standard deviations on a 0–255
  intensity scale. Use the noisy decoder checkpoint for both conditions.
- The DIP settings are `--lr 0.0025 --input-noise-std 0.02` for clean ×8,
  clean ×16 and low observation noise. Use
  `--lr 0.005 --input-noise-std 0.04` for high observation noise. These
  perturbations affect the network input and are independent of LR noise.

## Settings reference

| Entry point | Model and experiment settings |
| --- | --- |
| `src/dip.py` | `--steps`, `--lr`, `--seed`, `--channels`, `--activation`, `--input-noise-std`, `--crop-size`. `--detach` runs in tmux. |
| `src/ed_sr3/sr3_fast.py` | `--model-size`, `--seed`, `--ddim-steps`, `--ddim-anchor-alpha`, `--ddim-eta`. `--steps` overrides the underlying diffusion schedule for debugging. |
| `src/diip_sr3.py` | `--model-size`, `--calls`, `--iterations`, `--learning-rate`, `--anchor-alpha`, `--blur-sigma`, `--seeds`, `--dip-target`. The first seed is used for optimisation. |

All three accept `--data-dir`, `--image-id`, `--crop`, `--scale`,
`--lr-noise-sigma`, `--lr-noise-seed`, `--device` and `--output-dir`.
Both diffusion commands accept `--checkpoint` and `--base-checkpoint`.
Use `--help` on a command for its full usage and value constraints.

## Fine-tune SR3

With the training pairs installed, start from the upstream generator.
The example uses the report's four trainable decoder stages, batch size
and Min-SNR weighting.

```bash
python src/ed_sr3/train_sr3.py --model-size 512 --scale 8 --decoder-only \
  --decoder-stages 4 --pretrained checkpoints/I830000_E32_gen.pth \
  --lr 0.000003 --batch-size 1 --min-snr-gamma 1 --steps 10000 \
  --device cuda --output-dir outputs/example-train
```

Use `--lr-noise-levels 0 0.02 0.06` to sample the report's noisy training
observations. This trainer option uses the 0–1 intensity scale.
`--resume PATH --steps TOTAL` continues a training checkpoint with its
optimizer state. `--base-checkpoint PATH` locates the original generator
when resuming if it has moved. Use `--val-every`, `--val-images` and
`--val-steps` for optional sampling validation, and `--log-every` and
`--save-every` to control logging and checkpoint frequency.

## Evaluate and export

```bash
python src/evaluate.py PREDICTION.png MATCHING_HR_CROP.png
python src/export_result.py outputs/example-sr3
tensorboard --logdir outputs
```

The model scripts score the aligned HR crop automatically when an HR reference
is used. The standalone evaluator expects images with the same dimensions.
The exporter creates a comparison image and run metadata. TensorBoard shows
training and inference metrics.

## Source attribution

- The DIP network uses COMSM0160 Lab 2 code adapted from
  [Deep Image Prior by Ulyanov, Vedaldi and Lempitsky](https://github.com/DmitryUlyanov/deep-image-prior).
- The SR3 U-Net, diffusion code, logger and configs are adapted from
  [Janspiry's SR3 implementation](https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement/tree/01d27a7cbfa8502be1d8dbd4ee02fcbd5e44389d)
  and distributed with its [Apache 2.0 license](src/ed_sr3/sr3_adapted/LICENSE).
  The checkpoint downloads above are the upstream generator files.
