
from dotenv import load_dotenv
from src.factory import get_provider
import gradio as gr

from src.providers.base import EXPERTISE

load_dotenv(override=True)

# provider = get_provider("openai")
# result = provider.generate("what is yoour name")
# print(result)

def chat(message, history, selectedProvider, selectedSysPrompt, streaming=False):
    provider = get_provider(selectedProvider)
    messages = history + [{"role": "user", "content": message}]

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})

    if not streaming:
        result = provider.generate(messages, selectedSysPrompt)
        history[-1]["content"] = result
        yield "", history
    else:
        for partial in provider.generate_stream(messages, selectedSysPrompt):
            history[-1]["content"] = partial
            yield "", history

with gr.Blocks() as demo:
    gr.Markdown("## Chat with Options")

    with gr.Row():
        option1 = gr.Dropdown(
            choices=['openai', 'llama'],
            value="openai",
            label="Select provider"
        )

        option2 = gr.Dropdown(
            choices=EXPERTISE.keys(),
            value="general",
            label="Select system prompt"
        )
    with gr.Row():
         option3 = gr.Dropdown(
            choices=[("streaming", True), ("not streaming", False)],
            value=False,
            label="Response Style"
        )

    chatbot = gr.Chatbot()
    msg = gr.Textbox(placeholder="Type your message...")

    msg.submit(
        chat,
        inputs=[msg, chatbot, option1, option2, option3],
        outputs=[msg, chatbot]
    )

demo.launch()


# from src.audio import trascribe

# text = trascribe("Recording.wav")
# print(text)
