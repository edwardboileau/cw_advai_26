# Tiled fast SR3 (opt-in, CUDA)

Run from the project root with the ADVAI environment active. Input is a low-resolution RGB image for x8 upscaling. This command has no HR input and does no scoring. It uses the tested FP16 denoiser snapshot with the same 2,000-level schedule and 64 anchored calls as the fast sampler. It loads the model only once, samples overlapping tiles, and blends them with linear weights.

```sh
python src/ed_sr3/fullframe.py \
  --input data/DIV2K_valid_LR_x8/0804x8.png \
  --checkpoint ../checkpoints/I830000_E32_gen.pth \
  --output-dir outputs/diffusion/tiled_example
```

Use `--plan-only` with only the input to see the tile count without using the GPU. Both dimensions must be at least 64 LR pixels. The default cap is 32 tiles; set `--max-tiles` explicitly for a larger budget. The output directory must not already exist. It contains `prediction.png` and `state.json`; progress metadata does not mean a partial prediction can resume. The command uses the shared SR3 model and DDIM sampler in `src/ed_sr3/`.

The underlying reconstruction was tested on two development images (2040×1200 and 1352×2040). Feathering improved PSNR and SSIM and lowered seam-gradient error relative to hard joins in both. Versus full-image bicubic, its PSNR was higher in both, but SSIM was lower on the portrait. Those are two illustrations, not a large full-image benchmark. On the 15-tile landscape, persistent model execution reproduced all tile pixels exactly. A same-GPU 3-tile subset took 9.6 rather than 17.0 seconds per tile, excluding the one-time model setup. Full-frame reconstruction took 150 seconds on one lab host versus 265 seconds with a fresh process for every tile on another.

The packaged command passed a one-tile exact pixel check (512×512) and a four-tile LR-only run (584×712). Full-frame comparisons are in the SR3 experiment log. No claim is made that generated fine texture reconstructs the underlying true detail.
