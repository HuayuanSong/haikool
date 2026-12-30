# HaiKool

[Open HaiKool on Hugging Face Spaces](https://huggingface.co/spaces/huathedev/haikool-haiku-poem-image-generator)

Write a scene, choose an image style, and generate an illustrated haiku. You can also browse three examples, reuse a prompt, or choose **Surprise me**. Copy the finished poem or download the illustration as a WebP image.

## How it works

HaiKool pairs Qwen3 with Stable Diffusion XL Base 1.0. The web app coordinates both steps with Gradio. No paid inference API or Hugging Face token is required.

```mermaid
flowchart TD
    examples["Bundled examples"] -->|Optional prompt| ui
    ui["Browser · scene and image style"]
    subgraph space["HaiKool · CPU · OpenVINO"]
        writer["Qwen3 1.7B · INT4"]
        backup["Hyper-SD · fallback"]
    end
    ui -->|Scene| writer
    writer -->|Three-line poem| ui
    writer -->|Poem and style cue| sdxl["Stable Diffusion XL Base 1.0 · hysts/SDXL"]
    sdxl -->|960 × 640 image| result["Illustrated haiku"]
    ui -.->|If SDXL fails or times out| backup
    backup -->|576 × 384 image| result
    ui -->|Poem| result
```

| Stage | Model | Role |
| --- | --- | --- |
| Poetry | [OpenVINO Qwen3-1.7B INT4](https://huggingface.co/OpenVINO/Qwen3-1.7B-int4-ov) | Write a short English poem in three lines. The prompt asks for a 5–7–5 syllable pattern, which is not guaranteed. |
| Illustration | [Stable Diffusion XL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | Render the poem with the original optional Japanese or oil painting style suffix via [hysts/SDXL](https://huggingface.co/spaces/hysts/SDXL). The model runs for 25 steps without the refiner. |
| Fallback | [Hyper-SD SDXL one-step INT8](https://huggingface.co/rupeshs/hyper-sd-sdxl-1-step-openvino-int8) | Combine the original scene, poem and style to render a 576 × 384 image using the [TAESDXL decoder](https://huggingface.co/rupeshs/taesdxl-openvino). |

The SDXL prompt contains the generated poem, which can include details from the scene. Only the Japanese and oil painting styles add a cue. When available, HaiKool uses [Hugging Face’s visitor quota header](https://huggingface.co/docs/hub/spaces-api-endpoints#calling-spaces-from-another-space) to start the rendering job. Otherwise the browser starts it directly. The browser waits up to 24 seconds for the image. If SDXL is unavailable or times out, HaiKool tries Hyper-SD with the same poem. The result identifies fallback images. The single-call Gradio endpoint `/generate_haiku_and_image` continues to run entirely on HaiKool with Hyper-SD.

The browser waits up to one minute after submission. If both renderers fail, you can still copy the poem. The scene stays in the editor. A timeout ends the browser wait and a running model step may finish afterwards. Cold starts can take longer. The examples remain available during startup and never replace a failed generation.

## Run locally

Use Python 3.12. The first run downloads roughly 6 GB of public model files to your Hugging Face cache. Both models stay in memory, and memory use varies by CPU. The deployment targets x86-64 Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open the local address printed by Gradio. Run `python -m unittest -v test_generation` for offline tests that do not load model weights.

The application code is licensed under Apache 2.0. Model weights remain subject to their own licenses. The bundled DM Sans and Newsreader fonts include their SIL Open Font License files in `assets/fonts/`.
