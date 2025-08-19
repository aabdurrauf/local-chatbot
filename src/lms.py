from openai import OpenAI
import streamlit as st

# Point to the local server
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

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
    # print(st.session_state.messages)

    completion = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
                {"role": "system", "content": "Sen sadece Türkçe konuşabilirsin. Sadece Türkçe cevap verebilirsin.\n" 
                + "Context of previous messages: " + " ".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages])},
                {"role": "user", "content": prompt},
            ],
    temperature=0.7,
    )

    response = completion.choices[0].message.content
    st.chat_message('assistant').markdown(response)
    st.session_state.messages.append({'role': 'assistant', 'content': response})

    # print(completion.choices[0].message)