# -*- coding: utf-8 -*-
import gradio as gr
from huggingface_hub import InferenceClient

def generate_image(api_key, prompt, model_name, provider):
    if not api_key:
        error_html = """
        <div style="background-color: rgba(239, 68, 68, 0.1); border: 1px solid rgb(239, 68, 68); padding: 12px; border-radius: 8px; color: rgb(220, 38, 38); font-weight: 500; margin-top: 15px;">
            &#9888; Error: Please enter Hugging Face API Key
        </div>
        """
        return None, error_html

    if not prompt:
        error_html = """
        <div style="background-color: rgba(239, 68, 68, 0.1); border: 1px solid rgb(239, 68, 68); padding: 12px; border-radius: 8px; color: rgb(220, 38, 38); font-weight: 500; margin-top: 15px;">
            &#9888; Error: Please enter a prompt
        </div>
        """
        return None, error_html

    try:
        provider_arg = None if provider == "auto" else provider
        client = InferenceClient(
            provider=provider_arg,
            api_key=api_key
        )

        image = client.text_to_image(
            prompt,
            model=model_name
        )

        success_html = """
        <div style="background-color: rgba(34, 197, 94, 0.1); border: 1px solid rgb(34, 197, 94); padding: 12px; border-radius: 8px; color: rgb(21, 128, 61); font-weight: 500; margin-top: 15px;">
            &#9989; Created successfully!
        </div>
        """
        return image, success_html

    except Exception as e:
        # Avoid direct non-ascii characters in formatting the error message
        err_msg = str(e).encode('ascii', 'xmlcharrefreplace').decode('ascii')
        error_html = f"""
        <div style="background-color: rgba(239, 68, 68, 0.1); border: 1px solid rgb(239, 68, 68); padding: 12px; border-radius: 8px; color: rgb(220, 38, 38); font-weight: 500; margin-top: 15px; word-break: break-word;">
            &#9888; Error: {err_msg}
        </div>
        """
        return None, error_html


# Custom theme overrides
custom_theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="purple",
    neutral_hue="slate",
).set(
    button_primary_background_fill="linear-gradient(90deg, #6366f1 0%, #a855f7 100%)",
    button_primary_background_fill_hover="linear-gradient(90deg, #4f46e5 0%, #9333ea 100%)",
    button_primary_text_color="#ffffff",
    block_title_text_weight="600",
    block_label_text_weight="500",
)

custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: 40px auto !important;
    padding: 24px !important;
    border-radius: 20px !important;
    background: rgba(255, 255, 255, 0.8) !important;
    backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(226, 232, 240, 0.8) !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.04) !important;
}
.dark .gradio-container {
    background: rgba(15, 23, 42, 0.8) !important;
    border-color: rgba(51, 65, 85, 0.8) !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2) !important;
}
.header-container {
    text-align: center;
    margin-bottom: 30px;
    padding: 20px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.05) 0%, rgba(168, 85, 247, 0.05) 100%);
}
.header-title {
    font-size: 2.5rem !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #6366f1, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px !important;
}
.header-desc {
    color: #64748b;
    font-size: 1.1rem;
}
.dark .header-desc {
    color: #94a3b8;
}
"""

with gr.Blocks(title="AI Image Generator") as demo:

    gr.HTML(
        """
        <div class="header-container">
            <div class="header-title">AI Image Generator</div>
            <div class="header-desc">Generate stunning, high-fidelity images using Hugging Face FLUX.1-dev Model</div>
        </div>
        """
    )

    with gr.Row():

        with gr.Column(scale=1):

            api_key = gr.Textbox(
                label="Hugging Face API Key",
                type="password",
                placeholder="Enter hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
                info="Create a token in Settings -> Tokens (Read Permission)"
            )

            model_name = gr.Dropdown(
                label="Model",
                choices=[
                    "black-forest-labs/FLUX.1-dev",
                    "black-forest-labs/FLUX.1-schnell",
                    "stabilityai/stable-diffusion-xl-base-1.0"
                ],
                value="black-forest-labs/FLUX.1-dev",
                info="Select the image generation model"
            )

            provider = gr.Dropdown(
                label="Provider",
                choices=["fal-ai", "replicate", "nscale", "together", "novita", "auto"],
                value="fal-ai",
                info="Inference provider (select 'auto' to let Hugging Face route the request)"
            )

            prompt = gr.Textbox(
                label="Image Prompt",
                lines=5,
                placeholder="Describe the image you want to generate in detail (e.g. 'A futuristic city with flying cars, neon lights, digital art style')...",
                info="Be descriptive for better quality output"
            )

            generate_btn = gr.Button(
                "Generate Image",
                variant="primary"
            )

            status_box = gr.HTML(value="")

        with gr.Column(scale=1):

            output_image = gr.Image(
                label="Generated Image",
                type="pil"
            )

    generate_btn.click(
        fn=generate_image,
        inputs=[api_key, prompt, model_name, provider],
        outputs=[output_image, status_box],
        show_progress="full"
    )

if __name__ == "__main__":
    demo.launch(theme=custom_theme, css=custom_css)
