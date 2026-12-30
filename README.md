# HaiKool

[Open HaiKool on Hugging Face Spaces](https://huggingface.co/spaces/huathedev/haikool-haiku-poem-image-generator)

Write a scene, choose an image style, and generate an illustrated haiku. You can also browse three examples, reuse a prompt, or choose **Surprise me**. Copy the finished poem or download the illustration as a WebP image.

## How it works

The Space runs both models on CPU using OpenVINO. The browser sends the scene and style to Gradio. The app does not use a paid inference API or require a Hugging Face token.

```mermaid
flowchart TD
    reader["Browser · scene and image style"]
    examples["Bundled examples"] -->|Optional starting prompt| reader
    subgraph space["Hugging Face Space · CPU"]
        ui["Gradio · HTML, CSS and JavaScript"]
        queue["One active request at a time"]
        writer["Qwen3 1.7B · INT4"]
        poem["Three-line poem"]
        artist["SDXL-Lightning · two steps"]
        result["Illustrated haiku"]
        ui --> queue
        queue -->|Scene| writer --> poem
        queue -->|Scene and style| artist
        poem -->|Visual details| artist
        artist -->|Image| result
        poem --> result
        result --> ui
    end
    reader -->|Create haiku or Enter| ui
    ui -->|Poem and image| reader
```

| Stage | Model | Role |
| --- | --- | --- |
| Poetry | [OpenVINO Qwen3-1.7B INT4](https://huggingface.co/OpenVINO/Qwen3-1.7B-int4-ov) | Write a short English poem in three lines. The prompt asks for a 5–7–5 syllable pattern, which is not guaranteed. |
| Illustration | [SDXL-Lightning two-step INT8](https://huggingface.co/rupeshs/SDXL-Lightning-2steps-openvino-int8) | Combine the original scene, poem and style to render a 672 × 448 image using the [TAESDXL decoder](https://huggingface.co/rupeshs/taesdxl-openvino). |

The examples are pre-made artwork. They are separate from generation and never substitute for failed requests. If an illustration fails, the app keeps the new poem available to copy. The app checks availability before enabling generation. Waking a sleeping Space, downloading weights and loading models can take longer than a minute. You can explore the examples while it starts. Only one generation runs at a time.

After submission, the interface waits up to one minute. If a timeout occurs, the scene stays in the editor. Closing the request does not interrupt a model step already running on the server.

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
