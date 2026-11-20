import gradio as gr
def analyse_audio(audio_path):
    if audio_path is None:
        return "Please upload an audio file."
    return "Audio recieved successfully."
with gr.Blocks(title="Audio Deepfake Detection") as demo:
    gr.Markdown("# Audio Deepfake Detection")
    audio_input =gr.Audio(
        sources=["upload"],
        type="filepath",
        label="Upload audio"
    )
    analyse_button = gr.Button("Analyse Audio")
    result_output = gr.Textbox(
        label="DetectionResult",
        interactive=False
    )
    analyse_button.click(
        fn=analyse_audio,
        inputs=audio_input,
        outputs=result_output
    )
if __name__ == "__main__":
    demo.launch()