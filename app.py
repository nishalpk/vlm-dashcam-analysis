"""Hugging Face Spaces entry point for the Dashcam Incident Explainer."""

from __future__ import annotations

import os

import gradio as gr

from src.phase4.app import CSS, build_ui


demo = build_ui()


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
