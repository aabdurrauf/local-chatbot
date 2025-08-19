import re
import ollama
import streamlit as st

st.title('SinergyGPT - Akıllı Asistan')

if 'messages' not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    st.chat_message(message['role']).markdown(message['content'])

# User input
prompt = st.chat_input('Soru sor...')

if prompt:
    st.chat_message('user').markdown(prompt)
    st.session_state.messages.append({'role': 'user', 'content': prompt})

    response = ollama.chat(model="deepseek-r1:8b", messages=[
        # {"role": "system", "contenct": "Sen sadece Türkçe konuşabilirsin. Sadece Türkçe cevap verebilirsin."},
        {"role": "system", "content": "Sen sadece Türkçe konuşabilirsin. Sadece Türkçe cevap verebilirsin. Context of previous messages: " 
         + " ".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages])},
        {"role": "user", "content": prompt}
    ])["message"]["content"]

    # Extract thinking part
    thinking_match = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
    thinking = thinking_match.group(1).strip() if thinking_match else ""

    # Extract final answer part
    answer = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

    st.chat_message('assistant').markdown(thinking)
    st.chat_message('assistant').markdown(answer)
    st.session_state.messages.append({'role': 'assistant', 'content': response})