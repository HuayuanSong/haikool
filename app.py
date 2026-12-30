import os
from base64 import b64encode
from html import escape
from pathlib import Path
from threading import Thread

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import gradio as gr

from generation import availability, create, warm_up


class HaikuGenerator:
    @staticmethod
    def generate_haiku_and_image(prompt, style):
        if availability() != "ready":
            raise gr.Error("The generator is warming up or in use.")
        return create(prompt, style)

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
            js=str(root / "studio.js"),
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
                generate_button = gr.Button("Generate Haiku and Image")
                haiku_output = gr.Textbox(label="Generated Haiku", interactive=False)
                image_output = gr.Image()
                check = gr.Button("Check availability")
                status = gr.Textbox(label="Status")

            check.click(
                availability,
                inputs=[],
                outputs=[status],
                queue=False,
                api_name="availability",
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
        Thread(target=warm_up, daemon=True).start()
        demo.launch(allowed_paths=[str(root / "assets")])


if __name__ == "__main__":
    HaikuGenerator().gradio_interface()
