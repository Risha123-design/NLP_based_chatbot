import os
import gradio as gr
from dotenv import load_dotenv
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain
from openai import OpenAIError
from openai._exceptions import RateLimitError




load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
print(openai_api_key)


llm = ChatOpenAI(
    temperature=0.7,
    openai_api_key=openai_api_key,
    model_name="gpt-3.5-turbo"
)


memory = ConversationBufferMemory()


conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)



def chatbot(user_input, history):
    try:
        response = conversation.predict(input=user_input)
    except RateLimitError:
        response = "⚠️ OpenAI API quota exceeded. Please check your billing or try again later."
    except OpenAIError as e:
        response = f"⚠️ OpenAI error: {str(e)}"
    except Exception as e:
        response = f"⚠️ Unexpected error: {str(e)}"

   
    history.append([user_input, response])
    return history, history



with gr.Blocks() as demo:
    gr.Markdown("<h1><center>💬 LangChain + OpenAI Chatbot</center></h1>")

    chatbot_ui = gr.Chatbot()
    msg = gr.Textbox(placeholder="Type your message here...")
    clear_btn = gr.Button("Clear Chat")

    state = gr.State([])

    msg.submit(chatbot, [msg, state], [chatbot_ui, state])
    clear_btn.click(lambda: ([], []), None, [chatbot_ui, state])


if __name__ == "__main__":
    demo.launch()
