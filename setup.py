"""Optional. Run `python setup.py`."""

import importlib.util
import os
import platform
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
from text_chat import MODELS as TEXT_MODELS, OLLAMA_TAGS, ollama_models, local_dir as text_local_dir, installed as text_installed
MAIN_SCRIPT = PROJECT_DIR / "main.py"
MFLUX_MODEL_REPO = "mflux-community/flux-3-image-klein-mflux-q4"
MFLUX_MODEL_DIR = PROJECT_DIR / "weights" / "flux3-klein-q4"
MFLUX_MODEL_FILES = (
    "manifest.json",
    "text_encoder/0.safetensors",
    "transformer/0.safetensors",
    "transformer/1.safetensors",
    "vae/0.safetensors",
)
QWEN_MODEL_REPO = "Qwen/Qwen-Image-2.1"
QWEN_MODEL_DIR = PROJECT_DIR / "weights" / "qwen-image-2.1"
QWEN_MODEL_FILES = (
    "model_index.json",
    "processor/tokenizer.json",
    "scheduler/scheduler_config.json",
    "text_encoder/model-00001-of-00004.safetensors",
    "text_encoder/model-00002-of-00004.safetensors",
    "text_encoder/model-00003-of-00004.safetensors",
    "text_encoder/model-00004-of-00004.safetensors",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
)
QWEN_ALLOW_PATTERNS = (
    "model_index.json",
    "processor/**",
    "scheduler/**",
    "text_encoder/**",
    "transformer/**",
    "vae/**",
)
WAN_MODEL_DIR = PROJECT_DIR / "weights" / "wan2.2-ti2v-5b-q4"
WAN_MODEL_REPO = "off-grid-ai/Wan2.2-TI2V-5B-GGUF"
WAN_COMPANION_REPO = "off-grid-ai/Video-Companions-GGUF"
WAN_MODEL_FILES = (
    "Wan2.2-TI2V-5B-Q4_K_S.gguf",
    "wan2.2_vae.safetensors",
    "umt5-xxl-encoder-Q4_K_M.gguf",
)
SD_RUNTIME_DIR = PROJECT_DIR / "runtime" / "stable-diffusion"
SD_RELEASE_API = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
LTX_MLX_SOURCE = PROJECT_DIR / "runtime" / "ltx-mlx-source"
LTX_MLX_MODEL_DIR = PROJECT_DIR / "weights" / "ltx-mlx-2b"
LTX_MLX_REPO = "Lightricks/LTX-Video"
LTX_MLX_FILES = (
    "ltxv-2b-0.9.8-distilled.safetensors",
    "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/model-00001-of-00004.safetensors",
    "text_encoder/model-00002-of-00004.safetensors",
    "text_encoder/model-00003-of-00004.safetensors",
    "text_encoder/model-00004-of-00004.safetensors",
    "tokenizer/spiece.model",
)
LTX_FP8_SOURCE = PROJECT_DIR / "runtime" / "ltx-fp8-source"
LTX_FP8_KERNEL_SOURCE = PROJECT_DIR / "runtime" / "ltx-q8-kernels"
LTX_FP8_VENV = PROJECT_DIR / "runtime" / "ltx-fp8-venv"
LTX_FP8_MODEL_DIR = PROJECT_DIR / "weights" / "ltx-fp8-2b"
LTX_FP8_TEXT_DIR = PROJECT_DIR / "weights" / "ltx-fp8-text"
LTX_FP8_CONFIG = PROJECT_DIR / "runtime" / "ltx-fp8-config.yaml"
LTX_FP8_FILES = (
    "ltxv-2b-0.9.8-distilled-fp8.safetensors",
    "ltxv-spatial-upscaler-0.9.8.safetensors",
)


def confirm(prompt: str) -> bool:
    return input(f"{prompt} [y/N]: ").strip().lower() in {"y", "yes"}


def model_files_missing(model_dir: Path, required_files: tuple[str, ...]) -> list[str]:
    return [
        filename
        for filename in required_files
        if not (model_dir / filename).is_file()
    ]


def mflux_hub_conflict() -> bool:
    if importlib.util.find_spec("mflux") is None:
        return False
    try:
        return int(version("huggingface-hub").split(".", 1)[0]) >= 2
    except PackageNotFoundError:
        return False


def install_mflux_dependencies() -> bool:
    missing_modules = [
        name
        for name in ("mflux", "huggingface_hub")
        if importlib.util.find_spec(name) is None
    ]
    if mflux_hub_conflict():
        missing_modules.append("huggingface-hub<2.0 (required by mflux)")
    if missing_modules:
        packages = ", ".join(missing_modules)
        if not confirm(f"Install mflux and its dependencies (missing: {packages})?"):
            print("Dependency installation skipped.")
            return False
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-U",
                "mflux",
                "huggingface_hub>=1.1.6,<2.0",
            ],
            check=True,
        )
    else:
        print("mflux and huggingface_hub are already installed.")
    return True


def install_qwen_dependencies() -> bool:
    missing_modules = [
        name
        for name in ("torch", "transformers", "diffusers", "accelerate", "huggingface_hub")
        if importlib.util.find_spec(name) is None
    ]
    if importlib.util.find_spec("PIL") is None:
        missing_modules.append("pillow")
    if mflux_hub_conflict():
        missing_modules.append("huggingface-hub<2.0 (required by mflux)")
    if not missing_modules:
        try:
            from diffusers import QwenImage21Pipeline  # noqa: F401
        except ImportError:
            missing_modules.append("Qwen-Image-2.1 support in diffusers")

    if missing_modules:
        packages = ", ".join(missing_modules)
        if not confirm(f"Install Qwen-Image-2.1 dependencies (missing: {packages})?"):
            print("Dependency installation skipped.")
            return False
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-U",
                "torch>=2.4.0",
                "transformers>=5.17",
                "diffusers>=0.43.0",
                "accelerate",
                "huggingface_hub>=1.1.6,<2.0",
                "pillow",
            ],
            check=True,
        )
    else:
        print("Qwen-Image-2.1 dependencies are already installed.")
    return True


def install_model(
    repo_id: str,
    model_dir: Path,
    required_files: tuple[str, ...],
    download_size: str,
    allow_patterns: tuple[str, ...] | None = None,
) -> bool:
    missing_files = model_files_missing(model_dir, required_files)
    if not missing_files:
        print(f"Model weights are ready in {model_dir}.")
        return True

    if not confirm(f"Download the {repo_id} model ({download_size}) to {model_dir}?"):
        print("Model download skipped.")
        return False

    from huggingface_hub import snapshot_download

    if allow_patterns is None:
        snapshot_download(repo_id=repo_id, local_dir=str(model_dir))
    else:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(model_dir),
            allow_patterns=list(allow_patterns),
        )

    missing_files = model_files_missing(model_dir, required_files)
    if missing_files:
        missing = ", ".join(missing_files)
        raise FileNotFoundError(f"Model download is incomplete; missing: {missing}")

    print(f"Model weights are ready in {model_dir}.")
    return True


def install_video_encoder() -> None:
    if importlib.util.find_spec("imageio_ffmpeg") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "imageio-ffmpeg"], check=True)


def setup_mflux() -> bool:
    if not install_mflux_dependencies():
        return False
    return install_model(
        MFLUX_MODEL_REPO,
        MFLUX_MODEL_DIR,
        MFLUX_MODEL_FILES,
        "about 5.3 GB",
    )


def setup_qwen() -> bool:
    if not install_qwen_dependencies():
        return False
    return install_model(
        QWEN_MODEL_REPO,
        QWEN_MODEL_DIR,
        QWEN_MODEL_FILES,
        "about 34 GB",
        QWEN_ALLOW_PATTERNS,
    )


def setup_text() -> bool:
    print("\nText models:")
    available_ollama = ollama_models()
    for index, (name, repo, _) in enumerate(TEXT_MODELS, 1):
        ready = text_installed(index - 1) or OLLAMA_TAGS[index - 1] in available_ollama
        print(f"  {index}. {name} ({repo}) {'[installed]' if ready else ''}")
    choice = input("Choose model numbers separated by commas (or Enter to skip): ").strip()
    if not choice:
        return False
    try:
        selected = sorted({int(item.strip()) - 1 for item in choice.split(",")})
        if not selected or selected[0] < 0 or selected[-1] >= len(TEXT_MODELS):
            raise ValueError
    except ValueError:
        print("Invalid text model selection.")
        return False
    if shutil.which("ollama"):
        ready = False
        for index in selected:
            tag = OLLAMA_TAGS[index]
            if tag in available_ollama:
                print(f"{tag} is already installed.")
                ready = True
            elif confirm(f"Download quantized {tag} with Ollama for local chat?"):
                subprocess.run(["ollama", "pull", tag], check=True)
                ready = True
        return ready
    if not confirm("Install or update torch, transformers, accelerate, and huggingface_hub for local text inference?"):
        return False
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-U",
        "torch", "transformers", "accelerate", "huggingface_hub>=1.1.6,<2.0",
    ], check=True)
    from huggingface_hub import snapshot_download

    ready = False
    for index in selected:
        name, repo, _ = TEXT_MODELS[index]
        if text_installed(index):
            print(f"{name} is already installed.")
            ready = True
            continue
        if not confirm(f"Download {name} to {text_local_dir(index)}? Check available disk space first"):
            continue
        snapshot_download(
            repo_id=repo, local_dir=str(text_local_dir(index)),
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"],
        )
        if not text_installed(index):
            raise FileNotFoundError(f"Download of {name} is incomplete.")
        ready = True
        print(f"{name} is ready.")
    return ready


def setup_wan() -> bool:
    install_video_encoder()
    if importlib.util.find_spec("huggingface_hub") is None:
        if not confirm("Install huggingface_hub for the Wan video weights?"):
            return False
        subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub>=1.1.6,<2.0"], check=True)
    if importlib.util.find_spec("requests") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "requests"], check=True)

    missing = model_files_missing(WAN_MODEL_DIR, WAN_MODEL_FILES)
    if not missing:
        print(f"Wan video weights are ready in {WAN_MODEL_DIR}.")
    else:
        if not confirm(f"Download quantized Wan video weights (about 8 GB) to {WAN_MODEL_DIR}?"):
            return False

        from huggingface_hub import hf_hub_download

        for filename in WAN_MODEL_FILES:
            if (WAN_MODEL_DIR / filename).is_file():
                continue
            repo_id = WAN_COMPANION_REPO if filename.startswith("umt5") else WAN_MODEL_REPO
            hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(WAN_MODEL_DIR))
        print(f"Wan video weights are ready in {WAN_MODEL_DIR}.")
    return install_sd_runtime()


def setup_ltx_mlx() -> bool:
    if sys.platform != "darwin" or platform.machine().lower() not in {"arm64", "aarch64"}:
        raise RuntimeError("MLX LTX 2B requires Apple silicon macOS.")
    if not LTX_MLX_SOURCE.is_dir():
        LTX_MLX_SOURCE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/baisampayans/ltx-mlx.git", str(LTX_MLX_SOURCE)],
            check=True,
        )
    if importlib.util.find_spec("ltx_mlx") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(LTX_MLX_SOURCE)], check=True)
    install_video_encoder()
    if importlib.util.find_spec("huggingface_hub") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub>=1.1.6,<2.0"], check=True)
    missing = model_files_missing(LTX_MLX_MODEL_DIR, LTX_MLX_FILES)
    if missing:
        if not confirm(f"Download LTX 2B and its text encoder (about 16 GB) to {LTX_MLX_MODEL_DIR}?"):
            return False
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=LTX_MLX_REPO,
            local_dir=str(LTX_MLX_MODEL_DIR),
            allow_patterns=[
                "ltxv-2b-0.9.8-distilled.safetensors",
                "text_encoder/*",
                "tokenizer/*",
            ],
        )
    missing = model_files_missing(LTX_MLX_MODEL_DIR, LTX_MLX_FILES)
    if missing:
        raise FileNotFoundError(f"LTX MLX download is incomplete: {', '.join(missing)}")
    print(f"MLX LTX 2B is ready in {LTX_MLX_MODEL_DIR}.")
    return True


def setup_ltx_fp8() -> bool:
    if sys.platform not in {"win32", "linux"} or not shutil.which("nvidia-smi"):
        raise RuntimeError("LTX 2B FP8 requires an NVIDIA CUDA GPU on Windows or Linux.")
    if sys.version_info >= (3, 14):
        raise RuntimeError("Install Python 3.10–3.13 to set up the official LTX FP8 runtime.")
    if not confirm("Install the official LTX 2B FP8 CUDA runtime and download its weights (about 14 GB)?"):
        return False
    install_video_encoder()
    LTX_FP8_SOURCE.parent.mkdir(parents=True, exist_ok=True)
    if not LTX_FP8_SOURCE.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Lightricks/LTX-Video.git", str(LTX_FP8_SOURCE)], check=True)
    if not LTX_FP8_KERNEL_SOURCE.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "--recurse-submodules", "https://github.com/Lightricks/LTX-Video-Q8-Kernels.git", str(LTX_FP8_KERNEL_SOURCE)], check=True)
    venv_python = LTX_FP8_VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not venv_python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(LTX_FP8_VENV)], check=True)
    subprocess.run([str(venv_python), "-m", "pip", "install", "-U", "pip", "packaging", "wheel", "ninja", "setuptools"], check=True)
    subprocess.run([str(venv_python), "-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"], check=True)
    subprocess.run([str(venv_python), "-m", "pip", "install", "-e", f"{LTX_FP8_SOURCE}[inference]"], check=True)
    subprocess.run([str(venv_python), "-m", "pip", "install", "--no-build-isolation", str(LTX_FP8_KERNEL_SOURCE)], check=True)
    if importlib.util.find_spec("huggingface_hub") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub>=1.1.6,<2.0"], check=True)
    from huggingface_hub import hf_hub_download, snapshot_download
    LTX_FP8_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename in LTX_FP8_FILES:
        if not (LTX_FP8_MODEL_DIR / filename).is_file():
            hf_hub_download(repo_id="Lightricks/LTX-Video", filename=filename, local_dir=str(LTX_FP8_MODEL_DIR))
    snapshot_download(
        repo_id="PixArt-alpha/PixArt-XL-2-1024-MS",
        local_dir=str(LTX_FP8_TEXT_DIR),
        allow_patterns=["text_encoder/*", "tokenizer/*"],
    )
    config = (LTX_FP8_SOURCE / "configs" / "ltxv-2b-0.9.8-distilled-fp8.yaml").read_text()
    config = config.replace('"ltxv-2b-0.9.8-distilled-fp8.safetensors"', f'"{(LTX_FP8_MODEL_DIR / LTX_FP8_FILES[0]).as_posix()}"')
    config = config.replace('"ltxv-spatial-upscaler-0.9.8.safetensors"', f'"{(LTX_FP8_MODEL_DIR / LTX_FP8_FILES[1]).as_posix()}"')
    config = config.replace('"PixArt-alpha/PixArt-XL-2-1024-MS"', f'"{LTX_FP8_TEXT_DIR.as_posix()}"')
    config = config.replace("prompt_enhancement_words_threshold: 120", "prompt_enhancement_words_threshold: 0")
    LTX_FP8_CONFIG.write_text(config)
    print("LTX 2B FP8 is ready. Its first run may compile CUDA kernels.")
    return True


def sd_release_asset(assets: list[dict]) -> dict:
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine in {"arm64", "aarch64"}:
        suffix = "-arm64.zip"
        marker = "-Darwin-"
    elif sys.platform == "win32" and machine in {"amd64", "x86_64"}:
        suffix = "-win-cpu-x64.zip"
        marker = "sd-"
    elif sys.platform == "linux" and machine in {"amd64", "x86_64"}:
        suffix = "-x86_64.zip"
        marker = "-Linux-"
    else:
        raise RuntimeError("No prebuilt sd-cli is available for this platform; see stable-diffusion.cpp build instructions.")
    matches = [
        asset for asset in assets
        if marker in asset["name"] and asset["name"].endswith(suffix)
    ]
    if not matches:
        raise RuntimeError("The latest stable-diffusion.cpp release has no matching sd-cli asset for this platform.")
    return matches[0]


def install_sd_runtime() -> bool:
    executable = SD_RUNTIME_DIR / ("sd-cli.exe" if sys.platform == "win32" else "sd-cli")
    if executable.is_file():
        subprocess.run([str(executable), "--version"], check=True)
        print(f"Video runtime is ready at {executable}.")
        return True

    import requests

    response = requests.get(SD_RELEASE_API, timeout=30)
    response.raise_for_status()
    release = response.json()
    asset = sd_release_asset(release["assets"])
    print(f"Downloading official stable-diffusion.cpp runtime: {asset['name']}")

    SD_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as archive_file:
        with requests.get(asset["browser_download_url"], stream=True, timeout=60) as download:
            download.raise_for_status()
            for chunk in download.iter_content(chunk_size=1024 * 1024):
                archive_file.write(chunk)
        archive_file.seek(0)
        with zipfile.ZipFile(archive_file) as archive:
            for entry in archive.infolist():
                destination = (SD_RUNTIME_DIR / entry.filename).resolve()
                if not destination.is_relative_to(SD_RUNTIME_DIR.resolve()):
                    raise RuntimeError(f"Unsafe path in sd-cli archive: {entry.filename}")
                if entry.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, destination.open("wb") as target:
                    while chunk := source.read(1024 * 1024):
                        target.write(chunk)
    if not executable.is_file():
        raise RuntimeError(f"Downloaded runtime did not contain {executable.name}.")
    if sys.platform != "win32":
        executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    subprocess.run([str(executable), "--version"], check=True)
    print(f"Video runtime is ready at {executable}.")
    return True


def launcher_path() -> Path:
    if sys.platform == "win32":
        return Path(sysconfig.get_path("scripts")) / "imgls.cmd"
    return Path.home() / ".local" / "bin" / "imgls"


def install_terminal_command() -> None:
    target = launcher_path()
    windows_launcher = sys.platform == "win32"
    launcher_contents = (
        f'@echo off\r\n"{sys.executable}" "{MAIN_SCRIPT}" %*\r\n'
        if windows_launcher
        else None
    )

    if windows_launcher:
        if target.is_file() and target.read_text(encoding="utf-8") == launcher_contents:
            print(f"`imgls` is already installed at {target}.")
            return
    elif target.is_symlink() and target.resolve() == MAIN_SCRIPT:
        print(f"`imgls` is already linked to {MAIN_SCRIPT}.")
        return

    if (target.exists() or target.is_symlink()) and not confirm(
        f"Replace the existing {target}?"
    ):
        print("Terminal command installation skipped.")
        return
    if not confirm(f"Add the `imgls` command at {target}?"):
        print("Terminal command installation skipped.")
        return

    if windows_launcher:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(launcher_contents, encoding="utf-8")
    else:
        MAIN_SCRIPT.chmod(
            MAIN_SCRIPT.stat().st_mode
            | stat.S_IXUSR
            | stat.S_IXGRP
            | stat.S_IXOTH
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(MAIN_SCRIPT)

    if str(target.parent) not in os.environ.get("PATH", "").split(os.pathsep):
        print(f"Add {target.parent} to PATH to run `imgls` from any directory.")
    print("Imagenless is installed. You can now run `imgls` in your terminal.")


def main() -> None:
    if sys.version_info < (3, 10):
        raise RuntimeError("Imagenless requires Python 3.10 or later.")

    if importlib.util.find_spec("requests") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "requests>=2.32"], check=True)

    if sys.platform == "darwin" and platform.machine() in {"arm64", "aarch64"}:
        model_choice = input("Install: MFLUX image = 1, Qwen image = 2, both images = 3, Wan video = 4, MLX LTX 2B video = 5, all = 6, text = 7: ").strip()
        while model_choice not in {"1", "2", "3", "4", "5", "6", "7"}:
            model_choice = input("Choose 1 through 7: ").strip()
        setup_ready = False
        if model_choice in {"1", "3", "6"}:
            setup_ready = setup_mflux() or setup_ready
        if model_choice in {"2", "3", "6"}:
            setup_ready = setup_qwen() or setup_ready
        if model_choice in {"4", "6"}:
            setup_ready = setup_wan() or setup_ready
        if model_choice in {"5", "6"}:
            setup_ready = setup_ltx_mlx() or setup_ready
        if model_choice in {"6", "7"}:
            setup_ready = setup_text() or setup_ready
    elif sys.platform in {"win32", "linux"}:
        model_choice = input("Install: Qwen image = 1, Wan video = 2, LTX 2B FP8 video = 3, all = 4, text = 5: ").strip()
        while model_choice not in {"1", "2", "3", "4", "5"}:
            model_choice = input("Choose 1 through 5: ").strip()
        setup_ready = False
        if model_choice in {"1", "4"}:
            setup_ready = setup_qwen() or setup_ready
        if model_choice in {"2", "4"}:
            setup_ready = setup_wan() or setup_ready
        if model_choice in {"3", "4"}:
            setup_ready = setup_ltx_fp8() or setup_ready
        if model_choice in {"4", "5"}:
            setup_ready = setup_text() or setup_ready
    else:
        raise RuntimeError(
            "Supported platforms are macOS on Apple silicon, Windows, and Linux."
        )

    if setup_ready:
        install_terminal_command()


if __name__ == "__main__":
    main()
