import json
import os
from base64 import b64encode
from html import escape
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import gradio as gr

from generation import availability, compose, create, illustrate_local, warm_up
from meter import PATTERNS


class HaikuGenerator:
    @staticmethod
    def generate_haiku_and_image(prompt, style):
        if availability() != "ready":
            raise gr.Error("The generator is warming up or in use.")
        return create(prompt, style)

    @staticmethod
    def compose_haiku(prompt, style, pattern, request: gr.Request):
        poem, job = compose(prompt, style, request.headers.get("x-ip-token"), pattern)
        # Gradio 4's simple SSE endpoint cannot serialize gr.JSON outputs.
        return poem, json.dumps(job)

    def gradio_interface(self):
        root = Path(__file__).resolve().parent
        page = (root / "page.html").read_text(encoding="utf-8")

        def embed_svg(name):
            data = (root / "assets" / name).read_bytes()
            return "data:image/svg+xml;base64," + b64encode(data).decode("ascii")

        page = page.replace("./file=assets/sun.svg", embed_svg("sun.svg"))
        css = (root / "design.css").read_text(encoding="utf-8")
        css = css.replace("./file=assets/paper.svg", embed_svg("paper.svg"))
        samples = (root / "assets/examples.json").read_text(encoding="utf-8")
        page = page.replace("{{examples}}", escape(samples, quote=True))
        with gr.Blocks(
            title="HaiKool · Illustrated haiku",
            theme=gr.themes.Base(font="sans-serif", font_mono="monospace"),
            css=css,
            # Gradio embeds an expression and rejects a trailing semicolon.
            js=(root / "studio.js")
            .read_text(encoding="utf-8")
            .strip()
            .removesuffix(";"),
            analytics_enabled=False,
            delete_cache=(3600, 3600),
        ) as demo:
            gr.HTML(page, elem_id="haikool-app")
            # The custom controls and the public API share the same Gradio queue.
            with gr.Column(visible=False):
                prompt = gr.Textbox(label="Prompt")
                style = gr.Dropdown(
                    label="Select Image Style",
                    choices=["default", "Japanese", "oil painting"],
                    value="default",
                )
                pattern = gr.Radio(
                    choices=list(PATTERNS), value="5-7-5", label="Syllables per line"
                )
                generate_button = gr.Button("Generate Haiku and Image")
                haiku_output = gr.Textbox(label="Generated Haiku", interactive=False)
                image_output = gr.Image()
                job = gr.Textbox(label="Illustration job")
                write_button = gr.Button("Write haiku")
                draw_button = gr.Button("Illustrate on this Space")
                check = gr.Button("Check availability")
                status = gr.Textbox(label="Status")

            check.click(
                availability,
                inputs=[],
                outputs=[status],
                queue=False,
                api_name="availability",
            )

            write_button.click(
                self.compose_haiku,
                inputs=[prompt, style, pattern],
                outputs=[haiku_output, job],
                api_name="compose",
                concurrency_limit=None,
            )
            draw_button.click(
                illustrate_local,
                inputs=[prompt, haiku_output, style],
                outputs=[image_output],
                api_name="illustrate_local",
                concurrency_limit=None,
            )
            for event in (generate_button.click, prompt.submit):
                event(
                    self.generate_haiku_and_image,
                    inputs=[prompt, style],
                    outputs=[haiku_output, image_output],
                    concurrency_id="haikool",
                    concurrency_limit=None,
                )

        demo.queue(max_size=1)
        # Let Gradio finish its localhost probe before CPU-intensive model loading.
        demo.launch(allowed_paths=[str(root / "assets")], prevent_thread_lock=True)
        warm_up()
        demo.block_thread()


if __name__ == "__main__":
    HaikuGenerator().gradio_interface()
