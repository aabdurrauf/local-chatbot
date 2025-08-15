from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
import re

model = OllamaLLM(model="deepseek-r1:8b")
template = """Sen sadece Türkçe konuşabilen bir asistansın. Kullanıcının verdiği soruya sadece Türkçe olarak cevap vermelisin.
Soru: {question}

Önceki mesajlar: {context}"""
prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

st.title('SinergyGPT - Akıllı Asistan')

if 'messages' not in st.session_state:
    st.session_state.messages = []
    
for message in st.session_state.messages:
    st.chat_message(message['role']).markdown(message['content'])

prompt = st.chat_input('Pass your prompt here')

if prompt:
    st.chat_message('user').markdown(prompt)
    st.session_state.messages.append({'role':'user', 'content':prompt})
    
    response = chain.invoke({"question": prompt, "context": " ".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages])})
    
    # Extract thinking part
    thinking_match = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
    thinking = thinking_match.group(1).strip() if thinking_match else ""

    # Extract final answer part
    answer = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

    st.chat_message('assistant').markdown(thinking)
    st.chat_message('assistant').markdown(answer)
    st.session_state.messages.append({'role': 'assistant', 'content': response})

