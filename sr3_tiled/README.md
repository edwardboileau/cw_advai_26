# Tiled SR3

`src/ed_sr3/fullframe.py` upscales an RGB image by 8× using one CUDA model
load, overlapping tiles, and linear blending. Each tile uses 64 anchored
DDIM calls with FP16 denoiser autocast.

```bash
python src/ed_sr3/fullframe.py \
  --input data/DIV2K_valid_LR_x8/0824x8.png \
  --checkpoint checkpoints/I830000_E32_gen.pth \
  --output-dir outputs/tiled-example
```

Inputs need at least 64 pixels per side. Use `--plan-only` to inspect the tile
layout without loading a model. The default limit is 32 tiles and can be
changed with `--max-tiles`. The output directory must be new. It receives
`prediction.png` and progress metadata in `state.json`.
