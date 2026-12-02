#!/usr/bin/env python3

import os
import importlib.util
import platform
import shutil
import subprocess
import sys
import re
import threading
import math
import tempfile
from decimal import Decimal, InvalidOperation
from queue import Empty, Queue
from datetime import datetime
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_DIR = Path(__file__).resolve().parent
MFLUX_MODEL_DIR = PROJECT_DIR / "weights" / "flux3-klein-q4"
QWEN_MODEL_DIR = PROJECT_DIR / "weights" / "qwen-image-2.1"
WAN_MODEL_DIR = PROJECT_DIR / "weights" / "wan2.2-ti2v-5b-q4"
SD_RUNTIME_DIR = PROJECT_DIR / "runtime" / "stable-diffusion"
LTX_MLX_MODEL_DIR = PROJECT_DIR / "weights" / "ltx-mlx-2b"
LTX_FP8_VENV = PROJECT_DIR / "runtime" / "ltx-fp8-venv"
LTX_FP8_CONFIG = PROJECT_DIR / "runtime" / "ltx-fp8-config.yaml"
LTX_MLX_REQUIRED = (
    "ltxv-2b-0.9.8-distilled.safetensors",
    "text_encoder/config.json",
    "text_encoder/model-00001-of-00004.safetensors",
    "text_encoder/model-00002-of-00004.safetensors",
    "text_encoder/model-00003-of-00004.safetensors",
    "text_encoder/model-00004-of-00004.safetensors",
    "tokenizer/spiece.model",
)
WAN_MODEL_FILES = (
    "Wan2.2-TI2V-5B-Q4_K_S.gguf",
    "wan2.2_vae.safetensors",
    "umt5-xxl-encoder-Q4_K_M.gguf",
)
VIDEO_SIZES = {"1": (1280, 704), "2": (704, 1280)}
OUTPUT_VIDEO_SIZES = {"1": (1280, 720), "2": (720, 1280)}
VIDEO_PROFILES = {
    "fast": {"frames": 33, "steps": 8},
    "thinking": {"frames": 121, "steps": 20},
}
LTX_MLX_FAST_FRAMES = 17
VIDEO_FPS = 24


def wan_ready():
    return all((WAN_MODEL_DIR / filename).is_file() for filename in WAN_MODEL_FILES)


def ltx_mlx_ready():
    return importlib.util.find_spec("ltx_mlx") is not None and all(
        (LTX_MLX_MODEL_DIR / filename).is_file() for filename in LTX_MLX_REQUIRED
    )


def ltx_fp8_python():
    return LTX_FP8_VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def ltx_fp8_ready():
    return ltx_fp8_python().is_file() and LTX_FP8_CONFIG.is_file()


def find_sd_cli():
    configured = os.environ.get("IMGLS_SD_CLI")
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return str(path)
        raise FileNotFoundError(f"IMGLS_SD_CLI does not point to a file: {path}")
    executable = "sd-cli.exe" if sys.platform == "win32" else "sd-cli"
    bundled = SD_RUNTIME_DIR / executable
    if bundled.is_file():
        return str(bundled)
    return shutil.which(executable)


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


def finish_video(output_path, orientation):
    """Encode model-native frames to exact 720p 16:9 or 9:16 MP4."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is needed to finish the 720p video. Run setup.py to install it.")
    width, height = OUTPUT_VIDEO_SIZES[orientation]
    final_path = output_path.with_suffix(".mp4")
    temporary_path = output_path.with_name(f"{output_path.stem}_720p.mp4")
    print("Finishing 720p video...", flush=True)
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(output_path),
         "-vf", f"scale={width}:{height}:flags=lanczos", "-an", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(temporary_path)],
        check=True,
    )
    if not temporary_path.is_file():
        raise RuntimeError("Video encoder finished without creating the 720p MP4.")
    temporary_path.replace(final_path)
    if output_path != final_path:
        output_path.unlink()
    return final_path


def generate_video(prompt, orientation, initial_image=None, mode="thinking", output_dir=None, frames=None):
    if not wan_ready():
        raise FileNotFoundError("Wan video weights are missing. Run setup.py and choose Wan video.")
    sd_cli = find_sd_cli()
    if not sd_cli:
        raise FileNotFoundError("sd-cli was not found. Run setup.py and choose Wan video to install the runtime.")
    width, height = VIDEO_SIZES[orientation]
    profile = VIDEO_PROFILES[mode]
    output_dir = Path(output_dir) if output_dir else Path("videos")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"wan_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.webm"
    command = [
        sd_cli, "-M", "vid_gen",
        "--diffusion-model", str(WAN_MODEL_DIR / WAN_MODEL_FILES[0]),
        "--vae", str(WAN_MODEL_DIR / WAN_MODEL_FILES[1]),
        "--t5xxl", str(WAN_MODEL_DIR / WAN_MODEL_FILES[2]),
        "-p", prompt,
        "-W", str(width), "-H", str(height),
        "--video-frames", str(frames or profile["frames"]), "--fps", str(VIDEO_FPS),
        "--steps", str(profile["steps"]), "--cfg-scale", "6.0",
        "--sampling-method", "euler", "--flow-shift", "3.0",
        "--flash-attn", "on", "--batched-cfg", "off",
        "--vae-tiling", "--temporal-tiling",
        "-o", str(output_path),
    ]
    if initial_image:
        image_path = Path(initial_image).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Initial image not found: {image_path}")
        command.extend(["-i", str(image_path)])
    run_video_command(command)
    if not output_path.is_file():
        raise RuntimeError(f"Video generation finished without creating {output_path}")
    return finish_video(output_path, orientation)


def generate_ltx_mlx_video(prompt, orientation, initial_image=None, output_dir=None, frames=None):
    if not ltx_mlx_ready():
        raise FileNotFoundError("MLX LTX 2B is not installed. Run setup.py and choose MLX LTX 2B video.")
    width, height = VIDEO_SIZES[orientation]
    output_dir = Path(output_dir) if output_dir else Path("videos")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"ltx_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4"
    command = [
        sys.executable, "-u", "-m", "ltx_mlx.cli",
        "--prompt", prompt,
        "--model-dir", str(LTX_MLX_MODEL_DIR),
        "--height", str(height), "--width", str(width),
        "--frames", str(frames or LTX_MLX_FAST_FRAMES), "--steps", "4", "--fps", str(VIDEO_FPS),
        "--output", str(output_path),
    ]
    if initial_image:
        image_path = Path(initial_image).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Starting image not found: {image_path}")
        command.extend(["--image", str(image_path)])
    run_video_command(command)
    if not output_path.is_file():
        raise RuntimeError(f"LTX finished without creating {output_path}")
    return finish_video(output_path, orientation)


def generate_ltx_fp8_video(prompt, orientation, initial_image=None, output_dir=None, frames=None):
    if not ltx_fp8_ready():
        raise FileNotFoundError("LTX 2B FP8 is not installed. Run setup.py and choose LTX 2B FP8 video.")
    width, height = VIDEO_SIZES[orientation]
    output_dir = Path(output_dir).resolve() if output_dir else Path("videos").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"ltx_fp8_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4"
    command = [
        str(ltx_fp8_python()), "-u", str(PROJECT_DIR / "ltx_fp8_runner.py"),
        "--config", str(LTX_FP8_CONFIG), "--prompt", prompt,
        "--width", str(width), "--height", str(height),
        "--frames", str(frames or 33), "--output", str(output_path),
    ]
    if initial_image:
        image_path = Path(initial_image).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Starting image not found: {image_path}")
        command.extend(["--image", str(image_path)])
    run_video_command(command)
    if not output_path.is_file():
        raise RuntimeError(f"LTX FP8 finished without creating {output_path}")
    return finish_video(output_path, orientation)


def run_video_command(command):
    """Show a steady one-line status while retaining useful runtime errors."""
    events = Queue()
    recent_output = bytearray()
    state = {"phase": "Loading video model", "progress": "", "last_print": ""}

    def read_output(pipe):
        while chunk := os.read(pipe.fileno(), 4096):
            events.put(chunk)
        events.put(None)

    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        reader = threading.Thread(target=read_output, args=(process.stdout,), daemon=True)
        reader.start()
        pending = ""
        finished = False
        spinner = "|/-\\"
        tick = 0
        while not finished:
            try:
                chunk = events.get(timeout=0.15)
            except Empty:
                chunk = b""
            if chunk is None:
                finished = True
            elif chunk:
                recent_output.extend(chunk)
                if len(recent_output) > 32768:
                    del recent_output[:-32768]
                pending += chunk.decode(errors="replace").replace("\r", "\n")
                pieces = pending.split("\n")
                pending = pieces.pop()
                for line in pieces:
                    if "sampling started" in line:
                        state["phase"] = "Generating frames"
                    elif "sampling completed" in line or re.search(r"\bvae decode\b", line.lower()):
                        state["phase"] = "Decoding video"
                        state["progress"] = ""
                    elif "save result video" in line or "saved to" in line.lower():
                        state["phase"] = "Saving video"
                        state["progress"] = ""
                    elif "loading" in line.lower() and "model" in line.lower():
                        state["phase"] = "Loading video model"
                    elif "denois" in line.lower() or "generat" in line.lower():
                        state["phase"] = "Generating frames"
                    elif re.search(r"\bvae decode\b|\bdecoding\b", line.lower()):
                        state["phase"] = "Decoding video"
                        state["progress"] = ""
                    match = re.search(r"\b(\d+)/(\d+)\b", line)
                    if match and state["phase"] == "Generating frames":
                        state["progress"] = f" {match.group(1)}/{match.group(2)} steps"
                    if "[E]" in line:
                        print(f"\n{line.strip()}", flush=True)
            status = f"{spinner[tick % len(spinner)]} {state['phase']}{state['progress']}"
            if sys.stdout.isatty():
                print(f"\r\033[K{status}", end="", flush=True)
            elif status[2:] != state["last_print"] and (not state["last_print"] or chunk):
                print(status[2:], flush=True)
                state["last_print"] = status[2:]
            tick += 1
        return_code = process.wait()
        reader.join(timeout=1)
    if sys.stdout.isatty():
        print("\r\033[K", end="", flush=True)
    if return_code:
        lines = recent_output.decode(errors="replace").replace("\r", "\n").splitlines()
        errors = [line for line in lines if "[E]" in line]
        detail = " | ".join(errors[-3:]) if errors else " | ".join(
            line.strip() for line in lines[-8:] if line.strip()
        ) or "No error details were printed by the video runtime."
        raise RuntimeError(f"Video runtime exited with status {return_code}: {detail}")


def load_mflux_generator():
    from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein

    flux = Flux3Klein(
        model_path=str(MFLUX_MODEL_DIR),
        quantize=4,
    )

    def generate(promptinput, heightinput, widthinput, mode="thinking"):
        return flux.generate_image(
            seed=42,
            prompt=promptinput,
            num_inference_steps=8 if mode == "fast" else 16,
            height=heightinput,
            width=widthinput,
        )

    return generate


def load_qwen_generator():
    import torch
    from diffusers import QwenImage21Pipeline

    if torch.cuda.is_available():
        device = "cuda"
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        torch_dtype = torch.float16
    else:
        device = "cpu"
        torch_dtype = torch.bfloat16

    pipe = QwenImage21Pipeline.from_pretrained(
        str(QWEN_MODEL_DIR),
        torch_dtype=torch_dtype,
        local_files_only=True,
    )
    if device in {"cuda", "mps"}:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)

    def generate(promptinput, heightinput, widthinput, mode="thinking"):
        return pipe(
            prompt=promptinput,
            width=widthinput,
            height=heightinput,
            num_inference_steps=20 if mode == "fast" else 40,
            generator=torch.Generator(device=device).manual_seed(42),
        ).images[0]

    return generate


def qwen_memory_warning():
    """Return a reason to skip this full-precision model on a small Mac."""
    if sys.platform != "darwin":
        return None
    try:
        physical_memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None
    weights_size = sum(
        file.stat().st_size
        for file in QWEN_MODEL_DIR.rglob("*.safetensors")
    )
    if weights_size > physical_memory * 0.8:
        return (
            f"Qwen-Image-2.1 needs more memory than this Mac has "
            f"({weights_size / 1024**3:.1f} GiB of weights; "
            f"{physical_memory / 1024**3:.0f} GiB physical memory). "
            "Use the quantized MFLUX image model instead."
        )
    return None


def load_generator():
    if sys.platform == "darwin" and platform.machine() in {"arm64", "aarch64"}:
        mflux_ready = (
            MFLUX_MODEL_DIR.is_dir() and importlib.util.find_spec("mflux") is not None
        )
        qwen_ready = (
            QWEN_MODEL_DIR.is_dir() and importlib.util.find_spec("diffusers") is not None
        )
        qwen_warning = qwen_memory_warning() if qwen_ready else None

        if mflux_ready and qwen_ready:
            if qwen_warning:
                print(qwen_warning)
                print("Using MFLUX for image generation.")
                return load_mflux_generator()
            model_choice = input("Model: MFLUX = 1, Qwen = 2: ").strip()
            while model_choice not in {"1", "2"}:
                model_choice = input("Model: MFLUX = 1, Qwen = 2: ").strip()
            return load_mflux_generator() if model_choice == "1" else load_qwen_generator()
        if mflux_ready:
            return load_mflux_generator()
        if qwen_ready:
            if qwen_warning:
                raise RuntimeError(qwen_warning)
            return load_qwen_generator()
        raise FileNotFoundError("Run setup.py to install and download a model.")

    if sys.platform in {"win32", "linux"}:
        if not QWEN_MODEL_DIR.is_dir():
            raise FileNotFoundError("Run setup.py to install and download Qwen-Image-2.1.")
        return load_qwen_generator()

    raise RuntimeError("Supported platforms are macOS on Apple silicon, Windows, and Linux.")


def choose_speed(kind):
    while True:
        choice = input(f"{kind} mode: Fast (1) or Thinking (2)? ").strip()
        if choice in {"1", "2"}:
            return "fast" if choice == "1" else "thinking"
        print("Choose 1 or 2.")


def automatic_video_seconds(prompt, mode):
    """Choose a practical length from how much action the prompt describes."""
    action_cues = len(re.findall(r"[,;.]|\b(?:then|after|while|and)\b", prompt.lower()))
    base = 3 if mode == "fast" else 5
    return min(12, base + min(4, action_cues) + len(prompt.split()) // 20)


def parse_video_seconds(value):
    parts = value.split(":")
    if len(parts) > 3 or any(not part.strip() for part in parts):
        raise ValueError("Enter seconds, mm:ss, or hh:mm:ss.")
    try:
        seconds = sum(Decimal(part.strip()) * (60 ** index)
                      for index, part in enumerate(reversed(parts)))
    except InvalidOperation as error:
        raise ValueError("Enter seconds, mm:ss, or hh:mm:ss.") from error
    if not seconds.is_finite() or seconds <= 0 or any(
        Decimal(part.strip()) < 0 for part in parts
    ):
        raise ValueError("Video length must be a positive number.")
    if len(parts) > 1 and any(Decimal(part.strip()) >= 60 for part in parts[1:]):
        raise ValueError("Minutes and seconds after a colon must be below 60.")
    return seconds


def choose_video_seconds(prompt, mode):
    while True:
        answer = input("Video length (seconds, mm:ss, hh:mm:ss, or A for Auto/app picks): ").strip()
        if answer.lower() in {"a", "auto"}:
            seconds = Decimal(automatic_video_seconds(prompt, mode))
            print(f"Auto chose {seconds} seconds for this prompt.")
            return seconds
        try:
            return parse_video_seconds(answer)
        except ValueError as error:
            print(error)


def video_clip_frames(backend, mode):
    if backend == "ltx_mlx":
        return LTX_MLX_FAST_FRAMES
    if backend == "ltx_fp8":
        return 33
    return 33 if mode == "fast" else 121


def extract_last_frame(video_path, output_path, frame_number):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is needed to continue a video. Run setup.py to install it.")
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path),
         "-vf", f"select=eq(n\\,{frame_number - 1})", "-frames:v", "1", "-update", "1",
         str(output_path)],
        check=True,
    )
    if not output_path.is_file():
        raise RuntimeError(f"Could not extract the last frame of {video_path}.")


def join_video_clips(clips, clip_frames, target_frames, output_path):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is needed to join video clips. Run setup.py to install it.")
    list_path = clips[0].parent / "segments.ffconcat"
    list_path.write_text("ffconcat version 1.0\n" + "".join(
        f"file '{clip.name}'\n" for clip in clips
    ), encoding="utf-8")
    keep_unique_frames = (
        f"select=eq(n\\,0)+not(eq(mod(n\\,{clip_frames})\\,0)),"
        f"setpts=N/({VIDEO_FPS}*TB)"
    )
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-safe", "0",
         "-f", "concat", "-i", str(list_path), "-vf", keep_unique_frames,
         "-frames:v", str(target_frames), "-r", str(VIDEO_FPS), "-an",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-pix_fmt", "yuv420p", str(output_path)],
        check=True,
    )
    if not output_path.is_file():
        raise RuntimeError("Video assembly finished without creating an MP4.")


def generate_video_length(prompt, orientation, initial_image, mode, backend, seconds):
    """Render fixed-size model clips and continue from each clip's final frame."""
    target_frames = max(1, math.ceil(seconds * VIDEO_FPS))
    max_clip_frames = video_clip_frames(backend, mode)
    clip_frames = min(max_clip_frames, max(9, 1 + 8 * ((target_frames + 6) // 8)))
    clips_needed = max(1, (target_frames + clip_frames - 3) // (clip_frames - 1))
    output_dir = Path("videos").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    segment_dir = Path(tempfile.mkdtemp(prefix="imgls_segments_", dir=output_dir))
    output_path = output_dir / f"video_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4"
    clips = []
    next_image = initial_image
    try:
        for index in range(clips_needed):
            print(f"Clip {index + 1}/{clips_needed} ({clip_frames} frames)", flush=True)
            if backend == "ltx_mlx":
                clip = generate_ltx_mlx_video(prompt, orientation, next_image, segment_dir, clip_frames)
            elif backend == "ltx_fp8":
                clip = generate_ltx_fp8_video(prompt, orientation, next_image, segment_dir, clip_frames)
            else:
                clip = generate_video(prompt, orientation, next_image, mode, segment_dir, clip_frames)
            clips.append(clip)
            if index + 1 < clips_needed:
                next_image = segment_dir / f"last_frame_{index + 1:04d}.png"
                extract_last_frame(clip, next_image, clip_frames)
        print("Joining clips and setting the requested length...", flush=True)
        join_video_clips(clips, clip_frames, target_frames, output_path)
    except (FileNotFoundError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"{error} Completed clips remain in {segment_dir}") from error
    shutil.rmtree(segment_dir)
    return output_path


def run_video_flow(initial_image=None, suggested_prompt=""):
    mode = choose_speed("Video")
    backend = "wan"
    if mode == "fast" and sys.platform == "darwin" and platform.machine() in {"arm64", "aarch64"}:
        while True:
            backend_choice = input("Fast video model: MLX LTX 2B (1) or Wan (2)? ").strip()
            if backend_choice in {"1", "2"}:
                backend = "ltx_mlx" if backend_choice == "1" else "wan"
                break
            print("Choose 1 or 2.")
    elif mode == "fast" and sys.platform in {"win32", "linux"}:
        while True:
            backend_choice = input("Fast video model: LTX 2B FP8 (1) or Wan (2)? ").strip()
            if backend_choice in {"1", "2"}:
                backend = "ltx_fp8" if backend_choice == "1" else "wan"
                break
            print("Choose 1 or 2.")
    while True:
        orientation = input("720p aspect ratio: 16:9 landscape (1) or 9:16 portrait (2)? ").strip()
        if orientation in VIDEO_SIZES:
            break
        print("Choose 1 or 2.")
    prompt = input("Video prompt: ").strip() or suggested_prompt
    if not prompt:
        print("A prompt is required.")
        return
    if initial_image is None:
        initial_image = input("Starting image path (leave blank for text-to-video): ").strip() or None
    seconds = choose_video_seconds(prompt, mode)
    frames = max(1, math.ceil(seconds * VIDEO_FPS))
    print(f"Generating {frames} frames (about {seconds.normalize()} seconds) at {VIDEO_FPS} fps with {backend} ({mode}).")
    try:
        output_path = generate_video_length(prompt, orientation, initial_image, mode, backend, seconds)
    except (FileNotFoundError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"Video generation failed: {error}")
        return
    print(f"Video saved: {output_path.resolve()}")


def main():
    print("Booting Up Imagenless AI")
    generate = None
    while True:
        choice = input("Generate image (1), video (2), text chat (3), or exit (E)? ").strip().upper()
        if choice == "E":
            print("Leaving Application")
            return
        if choice == "2":
            run_video_flow()
            continue
        if choice == "3":
            from text_chat import run_chat
            run_chat()
            continue
        if choice != "1":
            print("Choose 1, 2, 3, or E.")
            continue

        image_mode = choose_speed("Image")
        if generate is None:
            from PIL import Image
            generate = load_generator()
        prompt = input("Prompt: ").strip()
        if not prompt:
            print("A prompt is required.")
            continue
        square = input("Square 1024×1024? [Y/n]: ").strip().lower() != "n"
        transparent = input("Transparency [y/N]: ").strip().lower() == "y"
        if square:
            height, width = 1024, 1024
        else:
            try:
                height = int(input("Height: "))
                width = int(input("Width: "))
                if height <= 0 or width <= 0:
                    raise ValueError
            except ValueError:
                print("Height and width must be positive numbers.")
                continue
        final_prompt = (
            "This is an RGBA image with a transparent background. " + prompt
            if transparent else prompt
        )
        print(f"Generating image in {image_mode} mode...")
        image = generate(final_prompt, height, width, image_mode)
        output_dir = Path("images")
        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / f"image_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
        image.save(image_path)
        Image.open(image_path).show()
        if input("Save image? [Y/n]: ").strip().lower() == "n":
            image_path.unlink()
            print("Image deleted.")
            continue
        print(f"Image saved: {image_path.resolve()}")
        if input("Turn this image into a video? [y/N]: ").strip().lower() == "y":
            run_video_flow(image_path, prompt)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        from text_chat import MODEL_NAMES, MODELS, create_modelfile, custom_models, installed, ollama_models, OLLAMA_TAGS, reach_model, run_chat
        from site_client import signin, signout, whoami, update
        args = sys.argv[1:]
        try:
            if args == ["models"]:
                local_ollama = ollama_models()
                for index, (name, repo, _) in enumerate(MODELS):
                    ready = installed(index) or OLLAMA_TAGS[index] in local_ollama
                    print(f"{MODEL_NAMES[index]:18} {'installed' if ready else 'available':10} {repo}")
                for name, definition in custom_models().items():
                    print(f"{name:18} custom     FROM {definition['from']}")
            elif len(args) == 2 and args[0] == "reach":
                reach_model(args[1])
            elif len(args) == 2 and args[0] == "open":
                run_chat(args[1])
            elif args == ["signin"]:
                signin()
            elif args == ["whoami"]:
                whoami()
            elif args == ["signout"]:
                signout()
            elif args == ["update"]:
                update()
            elif len(args) == 4 and args[0] == "create" and args[2] == "-f":
                create_modelfile(args[1], args[3])
            else:
                print("Usage: imgls [signin | whoami | signout | update | models | reach MODEL | open MODEL | create NAME -f Modelfile]")
                sys.exit(2)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            sys.exit(1)
    else:
        main()
