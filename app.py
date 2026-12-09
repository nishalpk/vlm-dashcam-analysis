"""Hugging Face Spaces entry point for the Dashcam Incident Explainer."""

# ZeroGPU must install its CUDA shim before Gradio, PyTorch, Ultralytics, or app imports.
try:
    import spaces
except ImportError:
    spaces = None

_SPACES_GPU = getattr(spaces, "GPU", None) if spaces is not None else None

import os

import gradio as gr

from src.phase4.app import CSS, build_ui


if _SPACES_GPU is not None:
    @_SPACES_GPU(duration=60)
    def run_minicpm_vlm_on_gpu(frames, temperatures):
        """Run all requested MiniCPM passes within one ZeroGPU allocation."""
        from src.phase3.minicpm_gpu import run_minicpm_passes
        from src.phase3.vlm_narrator import SYSTEM_PROMPT

        return run_minicpm_passes(frames, temperatures, SYSTEM_PROMPT)

    @_SPACES_GPU(duration=5)
    def check_gpu_runtime():
        """Check CUDA only inside a ZeroGPU allocation; normal analysis stays on CPU."""
        try:
            import torch

            return f"CUDA available inside this ZeroGPU call: {torch.cuda.is_available()}"
        except Exception as exc:
            return f"GPU runtime check failed: {exc}"
else:
    run_minicpm_vlm_on_gpu = None
    check_gpu_runtime = None


demo = build_ui(
    zerogpu_handler=check_gpu_runtime,
    minicpm_runner=run_minicpm_vlm_on_gpu,
)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        share=False,
        show_error=True,
        css=CSS,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.gray,
            secondary_hue=gr.themes.colors.gray,
            neutral_hue=gr.themes.colors.gray,
        ),
    )
