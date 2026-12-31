# HaiKool

[Open HaiKool on Hugging Face Spaces](https://huggingface.co/spaces/huathedev/haikool-haiku-poem-image-generator)

Describe a scene, choose **5–7–5** or **7–13–7** syllables per line, and pick an illustration style. You can also browse three examples, reuse a prompt, or choose **Surprise me**. Copy the finished poem or download the illustration as a WebP image.

**15-second demo** · Watch HaiKool turn a sunrise scene on a lake into a 5–7–5 haiku and a Japanese-style illustration. The demo uses Qwen3 and Hyper-SD, with generation sped up.

https://github.com/user-attachments/assets/93b54c8e-cffe-455f-ab0b-8db5ca712b62

## How it works

HaiKool pairs Qwen3 with Stable Diffusion XL Base 1.0. The web app coordinates both steps with Gradio. No paid inference API or Hugging Face token is required.

```mermaid
flowchart TD
    examples["Bundled examples"] -->|Optional prompt| ui
    ui["Browser · scene, syllables and image style"]
    subgraph space["HaiKool · CPU · OpenVINO"]
        writer["Qwen3 1.7B · constrained beam search"]
        lexicon["CMUdict · English pronunciations"]
        check["Check all three syllable counts"]
        lexicon --> writer
        lexicon --> check
        backup["Hyper-SD · fallback"]
    end
    ui -->|Scene and selected pattern| writer --> check
    check -->|Verified poem| ui
    check -->|Poem and style cue| sdxl["Stable Diffusion XL Base 1.0 · hysts/SDXL"]
    sdxl -->|960 × 640 image| result["Illustrated haiku"]
    ui -.->|If SDXL fails or times out| backup
    backup -->|576 × 384 image| result
    ui -->|Poem| result
```

| Stage | Model | Role |
| --- | --- | --- |
| Poetry | [OpenVINO Qwen3-1.7B INT4](https://huggingface.co/OpenVINO/Qwen3-1.7B-int4-ov) | Generate a three-line English poem using [syllable-constrained decoding](meter.py). |
| Illustration | [Stable Diffusion XL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | Render the poem with the original optional Japanese or oil painting style suffix via [hysts/SDXL](https://huggingface.co/spaces/hysts/SDXL). The model runs for 25 steps without the refiner. |
| Fallback | [Hyper-SD SDXL one-step INT8](https://huggingface.co/rupeshs/hyper-sd-sdxl-1-step-openvino-int8) | Combine the original scene, poem and style to render a 576 × 384 image using the [TAESDXL decoder](https://huggingface.co/rupeshs/taesdxl-openvino). |

The writer tracks the remaining syllables as it considers possible words. It uses [CMUdict](https://github.com/cmusphinx/cmudict) pronunciations and an [English spelling dictionary](https://pypi.org/project/pyspellchecker/). Words with unknown counts or conflicting syllable counts are excluded. Before illustration, HaiKool independently recounts each line and requires an exact match to the selected pattern. A failed check triggers one retry, then an error. Counts follow dictionary pronunciations and can differ from a reader’s accent. The examples have separate versions for each pattern.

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

Open the local address printed by Gradio. Run `python -m unittest -v test_generation test_meter` for offline tests that do not load model weights.

The application code is licensed under Apache 2.0. Model weights remain subject to their own licenses. The bundled DM Sans and Newsreader fonts include their SIL Open Font License files in `assets/fonts/`.
