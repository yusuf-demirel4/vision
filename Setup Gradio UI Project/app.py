import gradio as gr


def process_video(video_path: str, prompt: str) -> tuple[str, str]:
    """
    Process the input video based on the tracking prompt.

    Args:
        video_path: Path to the uploaded video file.
        prompt: Natural language tracking command from the user.

    Returns:
        Tuple of (output_video_path, stats_text).
    """
    if video_path is None:
        return None, "No video provided."

    stats = f"Received prompt: '{prompt}'\nProcessing not yet implemented — returning original video."
    return video_path, stats


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Video Object Tracker") as demo:
        gr.Markdown("## Video Object Tracker\nUpload a video and enter a tracking command.")

        with gr.Row():
            with gr.Column():
                input_video = gr.Video(label="Input Video")
                prompt = gr.Textbox(
                    label="Target Tracking Command",
                    placeholder="e.g. Track the person in the red jacket",
                )
                run_btn = gr.Button("Run", variant="primary")

            with gr.Column():
                output_video = gr.Video(label="Processed Output")
                stats_box = gr.Textbox(label="Stats", lines=5, interactive=False)

        run_btn.click(
            fn=process_video,
            inputs=[input_video, prompt],
            outputs=[output_video, stats_box],
        )

    return demo


if __name__ == "__main__":
    demo = build_interface()
    demo.launch()
