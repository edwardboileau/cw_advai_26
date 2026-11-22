# Advanced Visual AI coursework

currently just dip based on the lab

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

The model's predicted PNGs and the Tensorboard logs for the run are saved automatically to outputs/

Use `python src/dip.py --channels 64 --device cuda` for a 64-channel run that requires a GPU. The script uses `outputs/torch_cache` when that directory exists and enables PyTorch's expandable CUDA memory segments by default. Settings already supplied in your environment take precedence.

### Score a saved prediction

```bash
python src/evaluate.py outputs/run_005/prediction_2000.png data/DIV2K_valid_HR/0801.png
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

Then open http://localhost:6006 to compare loss curves, timings, prediction images, and
model settings across runs. New DIP runs log PSNR, SSIM, and LPIPS under
`Metrics/` in TensorBoard at each saved checkpoint (every 50 steps). The scores
compare the saved PNG against the matching HR reference using the same settings
as the standalone evaluator.

