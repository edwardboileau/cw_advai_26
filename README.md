# Advanced Visual AI coursework

Deep Image Prior (DIP) and pretrained SR3 for DIV2K super-resolution.

## Setup

First clone this repo. Then: 

### Install dependencies with Conda

Conda works on the lab machines, so that's why I'm using it. The dependencies are in requirements.txt so you can install them another way if you'd like.

In the project root, run: 

```bash
conda create -n advai python=3.11 pip
conda activate advai
python -m pip install -r requirements.txt
```

And then you can enter and leave the environment with `conda activate advai`and `conda deactivate`.


### Download the dataset

Download the DIV2K training and validation HR images and the NTIRE 2018 Track 1
bicubic x8 LR images from https://data.vision.ee.ethz.ch/cvl/DIV2K/.
Extract them into a directory called data:
(i should make a script to do this more easily)

```text
data/
├── DIV2K_train_HR/
├── DIV2K_train_LR_x8/
├── DIV2K_valid_HR/
└── DIV2K_valid_LR_x8/
```

### Run Deep Image Prior

```bash
conda activate advai #if it's deactivated
python src/dip.py
```

DIP saves prediction PNGs and TensorBoard logs under `outputs/dip/` by default. Use `--output-dir` to choose a specific run directory.

Use `python src/dip.py --channels 64 --device cuda` for a 64-channel run that requires a GPU. The script uses `outputs/torch_cache` when that directory exists and enables PyTorch's expandable CUDA memory segments by default. Settings already supplied in your environment take precedence.

Use `--data-dir` to select an alternate dataset with the same validation
folder names and file naming. For example, to test 128 channels on a
512×512 HR crop with its aligned 64×64 LR crop:

```bash
python src/dip.py --data-dir data/crops_512 --image-id 801 --channels 128 --device cuda
```

For custom ×8 crops, choose the crop coordinates in the LR image and
multiply all four coordinates by 8 for the HR crop. Choose HR dimensions
that are multiples of 32 and at least 64 pixels for the five-scale network. Use the same
`--data-dir` with `src/evaluate.py --bicubic` to score a crop's baseline.

Add `--input-noise-std 0.05` to try Gaussian perturbation of the network input. Each step adds fresh noise around the same fixed input. The default is `0`, and TensorBoard records the chosen value under run settings.
To increase noise from `0.01` to `0.02` starting at step 501, use
`--input-noise-std 0.01 --noise-step-after 500 --noise-std-after-step 0.02`.

Use `--activation relu` to try regular ReLU in the hidden layers. The
default is `leaky_relu`.

For a 2,000-step run that lowers the learning rate halfway through, use
`--lr 0.01 --lr-drop-after 1000 --lr-after-drop 0.005`. The lower rate
applies from step 1,001.

Add `--detach` to start a run in `tmux` on the workstation and return to the prompt. The script prints a command to reattach and view progress or the final status. Press Ctrl+B, then D, to detach again. The run can survive a terminal disconnect while the workstation and tmux server stay running.

### Run pretrained SR3 on a DIV2K crop

Download `I640000_E37_gen.pth` from the [16×16 → 128×128 checkpoint folder](https://drive.google.com/drive/folders/12jh0K8XoM1FqpeByXvugHHAF3oAZ8KRu?usp=sharing)
and place it in `../checkpoints/` relative to this coursework repo
(`advai/checkpoints/` in the lab workspace). Use `--checkpoint PATH` for a
different location. Keep the downloaded weights local. The generator
checkpoint is sufficient for inference.

From the coursework root, with the dependencies above installed:

```bash
conda activate advai
python src/sr3.py --image-id 801 --crop 32 32 --device cuda
```

This runs the original 2,000-step sampling schedule on one aligned DIV2K
validation crop. At ×8 it uses a 16×16 LR patch and a 128×128 HR reference.
With `--scale 16`, the script first downsamples the supplied ×8 image by two
using bicubic interpolation, then takes an 8×8 LR patch for the same output size.
Crop coordinates are measured in the LR image at the selected scale. To
compare the same patch across scales, use `--crop 16 16` at ×16 for the
example above. Add `--steps 2` for a quick pipeline check. This changes the
sampling schedule and is intended for debugging.

Each run creates a directory under `outputs/diffusion/` with the LR crop,
bicubic input, reference, final prediction, sampling grid, inference log,
settings and metrics JSON, and TensorBoard events. The metrics use the same
RGB PSNR, SSIM and AlexNet LPIPS implementation as DIP. This entry point runs
pretrained inference on individual crops.

The SR3 U-Net, sampler, model configuration and logging setup come from
[Janspiry's SR3 implementation](https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement/tree/01d27a7cbfa8502be1d8dbd4ee02fcbd5e44389d)
and are distributed with its [Apache 2.0 license](src/sr3_adapted/LICENSE).
The JSON config was extracted from the upstream 16×16 → 128×128 config,
and the logger was trimmed to file and console output. Cite the
[SR3 paper](https://arxiv.org/abs/2104.07636), the implementation and the
checkpoint when reporting results.

### Score a saved prediction

```bash
python src/evaluate.py outputs/dip/run_005/prediction_2000.png data/DIV2K_valid_HR/0801.png
```

Replace the example paths with your saved prediction and its matching
high-resolution reference. The images must be aligned and have the same
dimensions. The script scores the full RGB images using PSNR, SSIM, and
AlexNet LPIPS. The first LPIPS run downloads pretrained AlexNet weights
if they are missing from the PyTorch cache.

To score an 8× bicubic baseline for a DIV2K validation image, run
`python src/evaluate.py --bicubic 801`. Replace `801` with the image ID
from your DIP run. The evaluator uses the same reference crop and metrics
as DIP, so you can compare the scores to its `Metrics/` curves.
New DIP runs also score bicubic at startup. In TensorBoard, open
**Custom Scalars → DIP vs bicubic** to see each DIP metric against its
bicubic baseline.

### View results in TensorBoard

In a second terminal run 

```bash
conda activate advai
tensorboard --logdir outputs
```

Then open http://localhost:6006. TensorBoard discovers runs in both
`outputs/dip/` and `outputs/diffusion/`. Both methods use the same
`Metrics/` and `Bicubic/` tags. DIP records optimization steps and SR3
records its final sampling step. DIP logs PSNR, SSIM, and LPIPS under `Metrics/`
every 50 steps and at the final step. It saves PNGs and TensorBoard prediction
images every 200 steps. Metrics use the same 8-bit RGB values a saved PNG
would contain and the same settings as the standalone evaluator.

