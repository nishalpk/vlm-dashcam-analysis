"""Hugging Face Spaces entry point for the Dashcam Incident Explainer."""

from __future__ import annotations

import os

try:
    # Import this before Ultralytics/PyTorch so ZeroGPU can install its CUDA shim.
    import spaces
except ImportError:
    spaces = None

import gradio as gr

from src.phase4.app import CSS, build_ui


if spaces is not None:
    @spaces.GPU(duration=1)
    def _zerogpu_registration_handler():
        """Never-invoked registration callback for CPU-only ZeroGPU Spaces."""
        return "ZeroGPU callback registered; this app does not request GPU work."
else:
    _zerogpu_registration_handler = None


demo = build_ui(zerogpu_handler=_zerogpu_registration_handler)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        share=False,
        show_error=True,
        css=CSS,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.green,
            neutral_hue=gr.themes.colors.slate,
            font=gr.themes.GoogleFont("Space Grotesk"),
        ),
    )
