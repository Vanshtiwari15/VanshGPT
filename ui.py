import requests
import gradio as gr

API_URL = "http://127.0.0.1:8000/generate"


def chat_with_model(prompt, max_new_tokens):
    if not prompt.strip():
        return ""

    payload = {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens
    }

    try:
        r = requests.post(API_URL, json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["output"]
    except Exception as e:
        return f"Error: {e}"


with gr.Blocks(title="VanshGPT") as demo:
    gr.Markdown("# 🧠 VanshGPT")
    gr.Markdown("Custom GPT + RAG (FastAPI backend)")

    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(
                label="Your Question",
                placeholder="Ask something from the book...",
                lines=5
            )
            max_tokens = gr.Slider(
                minimum=20,
                maximum=300,
                value=120,
                step=10,
                label="Max New Tokens"
            )
            submit = gr.Button("Generate")

        with gr.Column():
            output = gr.Textbox(
                label="Answer",
                lines=15
            )

    submit.click(
        fn=chat_with_model,
        inputs=[prompt, max_tokens],
        outputs=output
    )

demo.launch()