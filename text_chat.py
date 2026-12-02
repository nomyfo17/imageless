"""Local text chat and explicitly approved coding tools."""

import json
import os
import re
import subprocess
import sys
import shutil
from pathlib import Path
from urllib.request import Request, urlopen


PROJECT_DIR = Path(__file__).resolve().parent
MODELS = (
    ("Gemma 4 E4B", "google/gemma-4-E4B", "chat"),
    ("CodeGemma 7B (base completion)", "google/codegemma-7b", "completion"),
    ("CodeGemma 2B (base completion)", "google/codegemma-2b", "completion"),
    ("Gemma 4 12B", "google/gemma-4-12B", "chat"),
    ("Qwen 3.5 9B", "Qwen/Qwen3.5-9B", "chat"),
    ("Qwen 3.5 4B", "Qwen/Qwen3.5-4B", "chat"),
)
MODEL_DIR = PROJECT_DIR / "weights" / "text"
CUSTOM_MODELS_FILE = MODEL_DIR / "custom-models.json"
MODEL_NAMES = ("gemma-4-e4b", "codegemma-7b", "codegemma-2b", "gemma-4-12b", "qwen3.5-9b", "qwen3.5-4b")
OLLAMA_TAGS = ("gemma4:e4b", "codegemma:7b", "codegemma:2b", "gemma4:12b", "qwen3.5:9b", "qwen3.5:4b")
MAX_FILE_BYTES = 256_000
MAX_TOOL_OUTPUT = 12_000
SYSTEM = """You are a coding assistant working in a user-selected local folder. Be concise.
Available tools: list_files(path), read_file(path), write_file(path, content),
create_folder(path), terminal(command). Paths are relative to the workspace.
To request ONE tool, reply with ONLY a JSON object like
{"tool":"read_file","path":"README.md"}.
For terminal, use {"tool":"terminal","command":"pwd"}.
Otherwise answer in normal text. Never claim a tool ran unless its result is shown.
The user approves every tool action before it executes. After a tool result,
continue with another tool request or your final answer."""


def local_dir(index):
    return MODEL_DIR / MODELS[index][1].replace("/", "--")


def installed(index):
    folder = local_dir(index)
    if not (folder / "config.json").is_file():
        return False
    index_file = folder / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            shards = set(json.loads(index_file.read_text(encoding="utf-8"))["weight_map"].values())
            return bool(shards) and all((folder / shard).is_file() for shard in shards)
        except (KeyError, ValueError, OSError):
            return False
    return (folder / "model.safetensors").is_file()


def ollama_models():
    if not shutil.which("ollama"):
        return set()
    try:
        output = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10, check=True).stdout
        return {line.split()[0] for line in output.splitlines()[1:] if line.split()}
    except (OSError, subprocess.SubprocessError):
        return set()


def usable(index, ollama_names=None):
    names = ollama_models() if ollama_names is None else ollama_names
    return installed(index) or OLLAMA_TAGS[index] in names


def select_model():
    names = ollama_models()
    available = [index for index in range(len(MODELS)) if usable(index, names)]
    if not available:
        print("No text models installed. Use `imgls reach <model-name>` or run setup.py.")
        return None
    print("\nInstalled text models:")
    for number, index in enumerate(available, 1):
        print(f"  {number}. {MODELS[index][0]} ({MODEL_NAMES[index]})")
    while True:
        answer = input("Model (number, or Enter to cancel): ").strip()
        if not answer:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(available):
            return available[int(answer) - 1]
        else:
            print("Choose a model number.")


def custom_models():
    if not CUSTOM_MODELS_FILE.is_file():
        return {}
    return json.loads(CUSTOM_MODELS_FILE.read_text(encoding="utf-8"))


def resolve_model(name):
    if name in MODEL_NAMES:
        return MODEL_NAMES.index(name), SYSTEM
    custom = custom_models().get(name)
    if custom:
        return MODEL_NAMES.index(custom["from"]), SYSTEM + "\n" + custom.get("system", "")
    raise ValueError(f"Unknown model: {name}. See `imgls models`.")


def reach_model(name):
    if name not in MODEL_NAMES:
        from site_client import model, download_model_file
        if name not in custom_models():
            record = model(name)
            register_modelfile(name, record["modelfile"])
        else:
            record = None
        if record:
            for artifact in record.get("artifacts", []):
                suffix = ".gguf" if artifact["kind"] == "gguf" else Path(artifact["fileName"]).suffix
                destination = MODEL_DIR / "shared" / (name + suffix)
                if not destination.is_file() or destination.stat().st_size != artifact["size"]:
                    download_model_file(name, artifact["kind"], destination)
            if any(a["kind"] == "gguf" for a in record.get("artifacts", [])):
                print(f"{name} GGUF is ready for local chat.")
                return
    index, _ = resolve_model(name)
    if shutil.which("ollama"):
        tag = OLLAMA_TAGS[index]
        if tag in ollama_models():
            print(f"{tag} is installed and ready for local chat.")
            return
        print(f"Installing quantized {tag} through Ollama...")
        subprocess.run(["ollama", "pull", tag], check=True)
        return
    if installed(index):
        print(f"{MODEL_NAMES[index]} is installed.")
        return
    try:
        import torch  # noqa: F401
        from transformers import AutoProcessor, AutoModelForMultimodalLM  # noqa: F401
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError("Install text dependencies first with `python setup.py`.") from error
    repo = MODELS[index][1]
    folder = local_dir(index)
    print(f"Downloading {repo} to {folder}...")
    snapshot_download(
        repo_id=repo, local_dir=str(folder),
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"],
    )
    if not installed(index):
        raise RuntimeError("Model download is incomplete.")
    print(f"{MODEL_NAMES[index]} is ready.")


def register_modelfile(name, modelfile):
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", name):
        raise ValueError("Model name must use lowercase letters, numbers, dots, underscores, or hyphens.")
    if name in MODEL_NAMES:
        raise ValueError("Choose a name different from a built-in model.")
    lines = modelfile.splitlines()
    definition = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition(" ")
        value = value.strip().strip('"')
        if not separator or key.upper() not in {"FROM", "SYSTEM"} or not value:
            raise ValueError(f"Unsupported Modelfile line: {line}")
        definition[key.lower()] = value
    base = definition.get("from")
    if base not in MODEL_NAMES:
        raise ValueError("FROM must name a model shown by `imgls models`.")
    records = custom_models()
    records[name] = definition
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CUSTOM_MODELS_FILE.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def create_modelfile(name, source):
    register_modelfile(name, Path(source).read_text(encoding="utf-8"))
    print(f"Created {name}. Run `imgls reach {name}` to install its base model, then `imgls open {name}`.")


class LocalTextModel:
    def __init__(self, index):
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer

        self.torch = torch
        self.kind = MODELS[index][2]
        folder = str(local_dir(index))
        print(f"Loading {MODELS[index][0]}...")
        if not torch.backends.mps.is_available() and not torch.cuda.is_available():
            try:
                memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
                weights = sum(path.stat().st_size for path in Path(folder).glob("*.safetensors"))
                if weights > memory * 0.65:
                    raise RuntimeError(
                        f"Full-precision weights need more RAM than this machine can safely provide. "
                        f"Run `imgls reach {MODEL_NAMES[index]}` to install quantized weights."
                    )
            except (AttributeError, ValueError):
                pass
        if self.kind == "completion":
            self.processor = AutoTokenizer.from_pretrained(folder, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, dtype="auto", device_map="auto")
        else:
            self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
            self.model = AutoModelForMultimodalLM.from_pretrained(
                folder, local_files_only=True, dtype="auto", device_map="auto"
            )
        self.model.eval()
        if any(parameter.device.type == "meta" for parameter in self.model.parameters()):
            raise RuntimeError("The full-precision model did not fit in memory. Run `imgls reach " + MODEL_NAMES[index] + "` to install a quantized local model.")

    def _encode(self, messages):
        # Some base checkpoints have no processor chat template, even when
        # Transformers exposes apply_chat_template on the processor. Format
        # text with the tokenizer only when it has an actual template.
        tokenizer = self.processor if self.kind == "completion" else self.processor.tokenizer
        transcript = None
        if self.kind != "completion" and getattr(tokenizer, "chat_template", None):
            try:
                transcript = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            except ValueError:
                pass
        if transcript is None:
            transcript = "\n\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in messages
            ) + "\n\nASSISTANT:"
        if self.kind == "completion":
            return self.processor(transcript, return_tensors="pt").to(self.model.device)
        return self.processor(text=transcript, return_tensors="pt").to(self.model.device)

    def reply(self, messages):
        encoded = self._encode(messages)
        length = encoded["input_ids"].shape[-1]
        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded, max_new_tokens=768,
                pad_token_id=self.processor.tokenizer.eos_token_id
                if hasattr(self.processor, "tokenizer") else self.processor.eos_token_id,
            )
        result = self.processor.decode(output[0][length:], skip_special_tokens=True).strip()
        return result


class OllamaTextModel:
    def __init__(self, tag):
        self.tag = tag

    def reply(self, messages):
        payload = json.dumps({"model": self.tag, "messages": messages, "stream": False, "options": {"num_predict": 768}}).encode("utf-8")
        request = Request("http://127.0.0.1:11434/api/chat", data=payload, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=300) as response:
                data = json.load(response)
        except OSError as error:
            raise RuntimeError(f"Ollama is unavailable: {error}") from error
        return data["message"]["content"].strip()


def parse_tool(text):
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) and "tool" in value else None


def workspace_path(root, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A relative path is required.")
    path = Path(value)
    if path.is_absolute():
        raise ValueError("Use a path relative to the workspace.")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Path escapes the workspace.")
    return resolved


def run_tool(root, call):
    name = call.get("tool")
    if name not in {"list_files", "read_file", "write_file", "create_folder", "terminal"}:
        return "Unknown tool."
    detail = call.get("command") if name == "terminal" else call.get("path", ".")
    print(f"Tool request: {name} {detail}")
    if name == "write_file":
        content = call.get("content")
        if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_FILE_BYTES:
            return "Write rejected: content must be text under 256 KB."
        print(f"Write size: {len(content.encode('utf-8'))} bytes")
    if input("Allow this action? [y/N]: ").strip().lower() not in {"y", "yes"}:
        return "User declined this tool action."
    try:
        if name == "terminal":
            command = call.get("command")
            if not isinstance(command, str) or not command.strip():
                return "A command is required."
            result = subprocess.run(
                command, shell=True, cwd=root, text=True, capture_output=True,
                timeout=60, stdin=subprocess.DEVNULL,
            )
            return f"Exit code: {result.returncode}\n{(result.stdout + result.stderr)[:MAX_TOOL_OUTPUT]}"
        path = workspace_path(root, call.get("path", "."))
        if name == "list_files":
            if not path.is_dir():
                return "Not a folder."
            return "\n".join(sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir()))[:MAX_TOOL_OUTPUT]
        if name == "read_file":
            if path.stat().st_size > MAX_FILE_BYTES:
                return "File exceeds 256 KB."
            return path.read_text(encoding="utf-8")[:MAX_TOOL_OUTPUT]
        if name == "create_folder":
            path.mkdir(parents=True, exist_ok=True)
            return f"Created {path.relative_to(root)}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {path.relative_to(root)}"
    except (OSError, UnicodeError, ValueError, subprocess.TimeoutExpired) as error:
        return f"Tool failed: {error}"


def run_chat(name=None):
    if name:
        index, system = resolve_model(name)
        shared_gguf = MODEL_DIR / "shared" / (name + ".gguf")
        if not usable(index) and not shared_gguf.is_file():
            print(f"{MODEL_NAMES[index]} is not installed. Run `imgls reach {name}`.")
            return
    else:
        index = select_model()
        system = SYSTEM
    if index is None:
        return
    chosen = input(f"Workspace folder [{Path.cwd()}]: ").strip()
    root = Path(chosen).expanduser().resolve() if chosen else Path.cwd().resolve()
    if not root.is_dir():
        print("Workspace folder does not exist. Create it first or choose another folder.")
        return
    try:
        tag = OLLAMA_TAGS[index]
        if name and name not in MODEL_NAMES and (MODEL_DIR / "shared" / (name + ".gguf")).is_file():
            gguf = MODEL_DIR / "shared" / (name + ".gguf")
            if not shutil.which("ollama"):
                raise RuntimeError("Install Ollama to open a GGUF model, then retry.")
            tag = "imgls-" + name
            if tag not in ollama_models():
                with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False) as file:
                    file.write(f'FROM {gguf.resolve()}\nSYSTEM """{system.replace(chr(34) * 3, chr(39) * 3)}"""\n')
                    modelfile_path = file.name
                try:
                    subprocess.run(["ollama", "create", tag, "-f", modelfile_path], check=True)
                finally:
                    Path(modelfile_path).unlink(missing_ok=True)
            model = OllamaTextModel(tag)
            print(f"Using local GGUF model {tag}.")
        elif tag in ollama_models():
            model = OllamaTextModel(tag)
            print(f"Using local Ollama model {tag}.")
        else:
            model = LocalTextModel(index)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Model could not load: {error}")
        return
    if MODELS[index][2] == "completion":
        print("This base CodeGemma checkpoint is optimized for completion; chat and tool requests may be unreliable.")
    messages = [{"role": "system", "content": system}]
    print("Chat ready. Enter /exit to return to the main menu.")
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt == "/exit":
            return
        if not prompt:
            continue
        messages.append({"role": "user", "content": prompt})
        for _ in range(6):
            try:
                response = model.reply(messages)
            except (RuntimeError, ValueError) as error:
                print(f"Generation failed: {error}")
                break
            if not response:
                print("Model returned no text.")
                break
            call = parse_tool(response)
            messages.append({"role": "assistant", "content": response})
            if call is None:
                print(f"Assistant: {response}")
                break
            result = run_tool(root, call)
            print(f"Tool: {result[:MAX_TOOL_OUTPUT]}")
            messages.append({"role": "user", "content": f"Tool result: {result[:MAX_TOOL_OUTPUT]}"})
        else:
            print("Tool limit reached for this turn. Send another message to continue.")
