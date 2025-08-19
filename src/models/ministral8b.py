from openai import OpenAI
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

class MinistraL8B:
    def __init__(self):
        # LM Studio usually runs on http://localhost:1234 by default
        self.client = OpenAI(base_url=os.getenv("BASE_URL"), 
                             api_key="lm-studio")
        self.chat_history = []

    def add_message(self, role, content):
        self.chat_history.append({"role": role, "content": content})

    def get_response(self, prompt: str, messages: list = None):
        # Combine previous chat history + new user messages
        all_messages = self.chat_history.copy()

        # Add prompt as a system instruction (if any)
        if prompt:
            all_messages.insert(0, {"role": "system", "content": prompt})

        # Add new messages from LangChain or direct input
        if messages:
            for msg in messages:
                if isinstance(msg, HumanMessage):
                    all_messages.append({"role": "user", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    all_messages.append({"role": "assistant", "content": msg.content})
                elif isinstance(msg, dict):
                    all_messages.append(msg)

        # Call LM Studio (OpenAI-compatible API)
        response = self.client.chat.completions.create(
            model="gpt-4",  # replace with LM Studio loaded model, e.g. "local-model"
            messages=all_messages,
            temperature=0.7,
        )

        reply = response.choices[0].message["content"]

        # Store the assistant's reply in chat history
        self.add_message("assistant", reply)

        return reply
