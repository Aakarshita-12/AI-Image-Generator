import gradio as gr
from diffusers import StableDiffusionPipeline
import torch

# Load model (CPU version for deployment)
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32
)

# Function to generate image
def generate(prompt, steps, negative_prompt):
    steps = int(steps)

    image = pipe(
        prompt,
        num_inference_steps=steps,
        negative_prompt=negative_prompt
    ).images[0]

    return image

# Gradio UI
app = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Enter your prompt"),
        gr.Slider(minimum=10, maximum=50, value=20, step=1, label="Quality (Steps)"),
        gr.Textbox(label="Negative Prompt (what to avoid)")
    ],
    outputs="image",
    title="AI Image Generator",
    description="Generate images with more control"
)

app.launch()v