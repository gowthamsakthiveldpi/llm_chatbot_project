from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Streamlit page setup
st.set_page_config(
    page_title="Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("💬 Generative AI Chatbot")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0
)

# Show previous chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_prompt = st.chat_input("Ask Chatbot...")

if user_prompt:

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_prompt)

    st.session_state.chat_history.append({
        "role": "user",
        "content": user_prompt
    })

    # Prepare conversation messages
    messages = [
        SystemMessage(content="You are a helpful assistant.")
    ]

    for message in st.session_state.chat_history:
        if message["role"] == "user":
            messages.append(
                HumanMessage(content=message["content"])
            )
        else:
            messages.append(
                AIMessage(content=message["content"])
            )

    # Generate AI response
    try:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):

                response = llm.invoke(messages)

                assistant_response = response.content

                st.markdown(assistant_response)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": assistant_response
        })

    except Exception as e:
        st.error(f"Something went wrong: {e}")