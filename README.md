# Imagenless

Run `python setup.py` to install the image, video, or text models you want. Then run `python main.py` or the installed `imgls` command. The app supports Apple silicon macOS, Windows, and Linux. Model files stay in this project and generation runs locally after setup.

## Text chat and coding tools

Choose **text chat (3)** in the main menu, select an installed model, and choose an existing workspace folder. Setup offers [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B), [CodeGemma 7B](https://huggingface.co/google/codegemma-7b), [CodeGemma 2B](https://huggingface.co/google/codegemma-2b), [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B), [Qwen 3.5 9B](https://huggingface.co/Qwen/Qwen3.5-9B), and [Qwen 3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B). Select one or several model numbers during setup. Downloads can require substantial disk space and RAM; model size and hardware determine whether inference succeeds. The two linked CodeGemma models are base completion checkpoints, so chat and tool requests can be unreliable compared with instruction tuned models.

The assistant can request file listing, reading, writing, folder creation, and terminal commands inside the chosen workspace. Each requested action is shown and requires a **y** confirmation before it runs. Terminal commands run with that folder as their working directory and can affect other paths if you approve such a command. Type `/exit` to leave chat. If a download requires Hugging Face authentication or license acceptance, complete that on Hugging Face and run `huggingface-cli login` before retrying setup.

### Model commands and shared Modelfiles

After setup installs the `imgls` command, use `imgls models` to list names, `imgls reach qwen3.5-4b` to install weights, and `imgls open qwen3.5-4b` to start a chat. The interactive text selector shows installed models only. Quantized text and GGUF chat require a compatible local runtime. The [Imagenless models page](https://imagenless.vercel.app/models) has copyable text, image, and video commands. For example, `imgls reach flux3-klein-q4` and `imgls open flux3-klein-q4` install and open image generation on Apple silicon; `imgls reach wan2.2-ti2v-5b-q4` and `imgls open wan2.2-ti2v-5b-q4` do the same for video.

Create a local Modelfile with a listed base model:

```text
FROM qwen3.5-4b
SYSTEM You are a concise coding assistant.
```

Run `imgls create my-model -f Modelfile`, followed by `imgls reach my-model` and `imgls open my-model`. To publish, use the site's [Publish page](https://imagenless.vercel.app/publish) to upload a text, image, or video Modelfile, GGUF weights, and an optional additional model file. `imgls reach my-model` downloads a published definition and its files over HTTPS. Creative aliases open their listed base runtime; uploaded custom weights need a compatible runtime and are not loaded automatically.

Use `imgls signin` for a network sign-in code, approve it in your browser, and run `imgls whoami` to check the account. `imgls signout` removes the CLI token. Run `imgls update` to fetch the latest CLI source files from the site without replacing your weights or local account token.

## Modes

Image mode asks for **Fast** or **Thinking** before each prompt. On Mac, Fast uses 8 MFLUX steps and Thinking uses 16. On Windows and Linux, Fast uses 20 Qwen steps and Thinking uses 40. Fewer steps usually finish sooner, with a possible quality tradeoff.

After an image is saved, the app offers **Turn this image into a video?**. The saved image becomes frame-zero conditioning for the chosen video model. You can also select video directly and provide an existing image path.

Video mode asks for **Fast** or **Thinking**. Fast offers a model choice: **MLX LTX 2B or Wan** on Apple silicon, and **LTX 2B FP8 or Wan** on Windows/Linux with NVIDIA CUDA. Thinking uses Wan. Fast Wan renders 33 frames in 8 steps; Thinking Wan renders 121 frames in 20 steps. Mac MLX LTX renders 17 frames in 4 steps; CUDA FP8 LTX renders 33 frames. The video progress line animates while the model loads, generates frames, decodes, and saves.

Video length can be entered in seconds (`12.5`), minutes and seconds (`1:30`), or hours, minutes, and seconds (`1:02:03`). Choose **Auto** to let the app pick a length from the prompt and speed mode. The length is rounded up to the next frame at 24 fps. For longer videos, the app generates multiple clips, uses the last frame of each as the starting image for the next, then joins them into one MP4. A long request can take substantial time and disk space. If generation fails, completed clips remain in a `videos/imgls_segments_*` folder for recovery.

## LTX 2B video

On Apple silicon, setup option **MLX LTX 2B video** installs the [MLX LTX port](https://github.com/baisampayans/ltx-mlx) and downloads the 2B distilled checkpoint and T5 encoder from [Lightricks](https://huggingface.co/Lightricks/LTX-Video). This is a full precision MLX path; the official FP8 kernels require NVIDIA CUDA. The model plus encoder use about 16 GB of disk. Real text-to-video and image-to-video tests completed on a 16 GB Mac. At 704×1280 and four steps, 17 frames completed but 25 frames exhausted Metal memory during decoding, so Mac Fast uses 17 frames.

On CUDA Windows/Linux, setup option **LTX 2B FP8 video** creates a separate Python environment, installs the [official LTX inference code](https://github.com/Lightricks/LTX-Video) and [Q8 kernels](https://github.com/Lightricks/LTX-Video-Q8-Kernels), and downloads the distilled FP8 checkpoint, upscaler, and PixArt text encoder. This path requires a compatible NVIDIA GPU, CUDA toolkit 12.8 or later, a C++ compiler, and Python 3.10–3.13. It has not been tested on a CUDA machine here. LTX outputs silent `.mp4` files in `videos/`.

## Wan video runtime

The video path uses a Q4 GGUF conversion of [Wan2.2 TI2V 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), its Wan 2.2 VAE, and a quantized UMT5 text encoder. Setup downloads the three files (about 8 GB) from [Off Grid AI's conversion](https://huggingface.co/off-grid-ai/Wan2.2-TI2V-5B-GGUF) and [companion repository](https://huggingface.co/off-grid-ai/Video-Companions-GGUF). Generation runs offline after setup.

Setup also downloads the matching official [stable-diffusion.cpp release](https://github.com/leejet/stable-diffusion.cpp/releases) into `runtime/stable-diffusion/`. The app locates this bundled `sd-cli` from any working directory; no separate `PATH` entry is needed. The available prebuilt selection is Metal on Apple silicon macOS and CPU on x64 Windows and Linux. CPU video generation can be very slow. To use another GPU backend, [build `sd-cli`](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/build.md) and set `IMGLS_SD_CLI` to its full path.

In the app, select **video**, enter a prompt, and choose **16:9 landscape** or **9:16 portrait**. Generation uses model-compatible 1280×704 or 704×1280 frames, then encodes the saved video to exact 1280×720 or 720×1280. You may enter a starting image path for image-to-video or leave it blank for text-to-video. Videos are saved as silent `.mp4` files in `videos/`.

The model is large even in Q4 form. Available RAM/VRAM, backend support, and generation time vary by machine. The app enables flash attention, unbatched guidance, and VAE tiling to reduce peak memory use. Full 121-frame 720p clips can still take a long time on a 16 GB Mac. The official model card describes 24 GB VRAM for its original single-GPU 720p inference path. This integration has not been benchmarked on every platform.
