"""Export a completed DIP or SR3 inference run for sharing."""

import argparse
import io
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def sr3_result(run):
    settings = json.loads((run / "settings.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text(), parse_constant=lambda _: None)
    schedule_steps = settings["sampling_schedule"]["n_timestep"]
    sampler = settings.get("sampler", {})
    calls = sampler.get("denoiser_calls", schedule_steps)
    prediction_path = run / f"prediction_{calls}_calls.png"
    corrected_path = run / f"prediction_{calls}_calls_color_corrected.png"
    if not prediction_path.is_file():
        prediction_path = run / f"prediction_{schedule_steps}.png"
        corrected_path = run / f"prediction_{schedule_steps}_color_corrected.png"
    prediction = rgb(prediction_path)
    panels = [
        ("LR input", rgb(run / "lr.png")),
        ("Bicubic", rgb(run / "bicubic.png")),
        ("HR reference", rgb(run / "reference.png")),
        (f"Raw prediction ({calls} calls)", prediction),
    ]
    if corrected_path.is_file():
        panels.append(("LR colour-corrected", rgb(corrected_path)))
    grid_path = run / "sampling_process.png"
    if grid_path.is_file():
        grid = rgb(grid_path)
        width, height = prediction.size
        # The condition occupies the first cell. The samplers save
        # intermediate images at different call intervals.
        if sampler.get("type") == "ddim":
            call_numbers = range(1, calls, max(1, calls // 10))
        else:
            interval = 1 | (calls // 10)
            first_index = ((calls - 1) // interval) * interval
            call_numbers = (calls - index for index in range(first_index, 0, -interval))
        midpoints = list(enumerate(call_numbers, 1))
        if midpoints:
            count = len(midpoints)
            for offset in sorted({count // 4, count // 2, 3 * count // 4}):
                index, call = midpoints[offset]
                x = 2 + index % 4 * (width + 2)
                y = 2 + index // 4 * (height + 2)
                if x + width <= grid.width and y + height <= grid.height:
                    panels.append((f"After {call} calls",
                                   grid.crop((x, y, x + width, y + height))))
    for key in ("data_dir", "checkpoint", "base_checkpoint"):
        if isinstance(settings.get(key), str):
            settings[key] = Path(settings[key]).name
    source = run.relative_to(PROJECT / "outputs" / "diffusion") if run.is_relative_to(
        PROJECT / "outputs" / "diffusion"
    ) else Path(run.parent.name, run.name)
    name = "_".join(source.parts) if run.name.startswith("run_") else run.name
    return panels, {"settings": settings, "metrics": metrics, "source_run": source.as_posix()}, name


def dip_result(run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(run), size_guidance={"scalars": 0, "images": 1})
    events.Reload()
    predictions = sorted(
        (int(path.stem.removeprefix("prediction_")), path)
        for path in run.glob("prediction_*.png")
        if path.stem.removeprefix("prediction_").isdigit()
    )
    if not predictions:
        raise ValueError("no DIP predictions found")
    step, path = predictions[-1]
    settings = {}
    if "Run/settings/text_summary" in events.Tags()["tensors"]:
        summary = events.Tensors("Run/settings/text_summary")[0].tensor_proto.string_val[0]
        for line in summary.decode().splitlines():
            if line == "Optimizer:":
                break
            key, separator, value = line.partition(": ")
            if separator:
                settings[key] = Path(value).name if key == "Data directory" else value
    if "Steps" in settings and int(settings["Steps"]) != step:
        raise ValueError(f"DIP final prediction at step {settings['Steps']} is missing")

    def input_image(tag):
        if tag not in events.Tags()["images"]:
            raise ValueError(f"DIP TensorBoard log is missing {tag}")
        with Image.open(io.BytesIO(events.Images(tag)[0].encoded_image_string)) as image:
            return image.convert("RGB")

    lr = input_image("Images/LR")
    hr = input_image("Images/HR_reference")
    panels = [
        ("LR input", lr),
        ("Bicubic", lr.resize(hr.size, Image.Resampling.BICUBIC)),
        ("HR reference", hr),
        (f"Prediction ({step})", rgb(path)),
    ]
    earlier = predictions[:-1]
    if earlier:
        count = len(earlier)
        for index in sorted({count // 4, count // 2, 3 * count // 4}):
            saved_step, saved_path = earlier[index]
            panels.append((f"Step {saved_step}", rgb(saved_path)))
    metrics = {"prediction": {}, "bicubic": {}}
    for tag in events.Tags()["scalars"]:
        group, _, metric = tag.partition("/")
        if group == "Metrics":
            matches = [event.value for event in events.Scalars(tag) if event.step == step]
            if matches:
                metrics["prediction"][metric] = matches[-1]
        elif group == "Bicubic":
            metrics["bicubic"][metric] = events.Scalars(tag)[-1].value
    metrics = {
        group: {name: value if math.isfinite(value) else None for name, value in scores.items()}
        for group, scores in metrics.items()
    }
    name = f"{settings.get('Image', run.parent.name)}_{run.name}"
    return panels, {"settings": settings, "metrics": metrics, "prediction_step": step}, name


def comparison(panels):
    width, height = panels[2][1].size
    font_size = max(12, min(width, height) // 24)
    font = ImageFont.load_default(size=font_size)
    gap, label_height = max(8, font_size // 2), font_size * 2
    row_height = height + label_height + gap
    canvas = Image.new("RGB", (4 * (width + gap) + gap,
                               ((len(panels) + 3) // 4) * row_height + gap), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(panels):
        x = gap + index % 4 * (width + gap)
        y = gap + index // 4 * row_height
        draw.text((x, y + gap // 2), label, font=font, fill="black")
        resampling = Image.Resampling.NEAREST if label == "LR input" else Image.Resampling.LANCZOS
        if image.size != (width, height):
            image = image.resize((width, height), resampling)
        canvas.paste(image, (x, y + label_height))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing a completed run")
    parser.add_argument("--output-dir", type=Path, help="override the new result directory")
    args = parser.parse_args()
    run = args.run.resolve()
    method = "sr3" if (run / "sampling_process.png").is_file() or (
        (run / "settings.json").is_file() and (run / "reference.png").is_file()
    ) else "dip"
    try:
        exporter = sr3_result if method == "sr3" else dip_result
        panels, metadata, name = exporter(run)
        output = args.output_dir or PROJECT / "results" / method / name
        output.mkdir(parents=True)
        comparison(panels).save(output / "comparison.png", optimize=True)
        record = {"method": method, "source_run": run.name, **metadata}
        (output / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not export {run}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
