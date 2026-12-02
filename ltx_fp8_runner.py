"""Run the official LTX 2B FP8 inference in its isolated CUDA environment."""

import argparse
import shutil
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("LTX FP8 needs a CUDA GPU; choose Wan on this machine.")
    from ltx_video.inference import InferenceConfig, infer

    with tempfile.TemporaryDirectory(prefix="imgls-ltx-") as temporary_dir:
        config = InferenceConfig(
            prompt=args.prompt,
            pipeline_config=args.config,
            output_path=temporary_dir,
            width=args.width,
            height=args.height,
            num_frames=args.frames,
            frame_rate=24,
            conditioning_media_paths=[str(args.image.resolve())] if args.image else None,
            conditioning_start_frames=[0] if args.image else None,
        )
        infer(config)
        outputs = list(Path(temporary_dir).glob("*.mp4"))
        if len(outputs) != 1:
            raise RuntimeError(f"Expected one LTX video, found {len(outputs)} in {temporary_dir}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(outputs[0]), args.output)
        print(f"Saved video to {args.output}", flush=True)


if __name__ == "__main__":
    main()
