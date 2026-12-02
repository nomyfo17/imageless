"""Curated image and video model names for the Imagenless CLI."""
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
ALIASES_FILE = PROJECT_DIR / "weights" / "creative-models.json"
MODELS = {
    "flux3-klein-q4": ("image", "MFLUX_MODEL_DIR", "MFLUX_MODEL_FILES", "setup_mflux"),
    "qwen-image-2.1": ("image", "QWEN_MODEL_DIR", "QWEN_MODEL_FILES", "setup_qwen"),
    "wan2.2-ti2v-5b-q4": ("video", "WAN_MODEL_DIR", "WAN_MODEL_FILES", "setup_wan"),
    "ltx-mlx-2b": ("video", "LTX_MLX_MODEL_DIR", "LTX_MLX_FILES", "setup_ltx_mlx"),
    "ltx-fp8-2b": ("video", "LTX_FP8_MODEL_DIR", "LTX_FP8_FILES", "setup_ltx_fp8"),
}


def aliases():
    try:
        return json.loads(ALIASES_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def definition(name):
    return MODELS.get(name) or MODELS.get(aliases().get(name, ""))


def installed(name):
    spec = definition(name)
    if not spec:
        return False
    import setup
    folder = getattr(setup, spec[1])
    files = getattr(setup, spec[2])
    if name == "ltx-fp8-2b" or aliases().get(name) == "ltx-fp8-2b":
        return setup.LTX_FP8_CONFIG.is_file() and all((folder / file).is_file() for file in files)
    return all((folder / file).is_file() for file in files)


def reach(name):
    """Install a curated creative model or a community alias. Return False for text."""
    base = name
    if name not in MODELS:
        from site_client import model, download_model_file
        record = model(name)
        if record.get("category") not in {"image", "video"}:
            return False
        base = record.get("from")
        if base not in MODELS or MODELS[base][0] != record["category"]:
            raise RuntimeError("The published creative model has an unsupported base.")
        for artifact in record.get("artifacts", []):
            destination = PROJECT_DIR / "weights" / "shared" / name / artifact["fileName"]
            if not destination.is_file() or destination.stat().st_size != artifact["size"]:
                download_model_file(name, artifact["kind"], destination)
        current = aliases()
        current[name] = base
        ALIASES_FILE.parent.mkdir(parents=True, exist_ok=True)
        ALIASES_FILE.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        if record.get("artifacts"):
            print("Published files downloaded. Generation uses the listed base runtime; custom weights may need their own compatible runtime.")
    import setup
    if installed(base):
        print(f"{base} is installed.")
        return True
    if not getattr(setup, MODELS[base][3])():
        raise RuntimeError("Model installation was cancelled or incomplete.")
    if not installed(base):
        raise RuntimeError("Model installation is incomplete.")
    return True


def open_model(name):
    spec = definition(name)
    if not spec:
        return False
    if not installed(name):
        raise RuntimeError(f"{name} is not installed. Run `imgls reach {name}` first.")
    from main import main, run_video_flow
    base = aliases().get(name, name)
    if name != base:
        print(f"Opening {name} with its {base} base runtime. Uploaded custom weights are not loaded automatically.")
    if spec[0] == "image":
        main(preferred_model=base)
    else:
        run_video_flow(preferred_model=base)
    return True
