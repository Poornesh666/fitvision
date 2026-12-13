import os
import gradio as gr
import uvicorn
from app.main import app as fastapi_app

try:
    import spaces
    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):
        return fn

@gpu_decorator
def check_engine() -> str:
    return "FitVision Keras & MediaPipe Engine Ready"

with gr.Blocks(title="FitVision Engine") as demo:
    gr.Markdown("## FitVision Engine Active\nOpen `/dashboard` to use the full FitVision web app.")
    btn = gr.Button("Verify Engine")
    out = gr.Textbox(label="Status")
    btn.click(check_engine, outputs=out)

app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )