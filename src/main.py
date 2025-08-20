import uuid
# from chatbot.gptoss import get_chatbot
from chatbot.gptoss import get_response


session_id = str(uuid.uuid4())
print(session_id)

query = input("Soru sor...\n")

while query != 'q' and query != 'quit':
    response = get_response(session_id, query)
    print("\nAI:", response)

    query = input("\nSoru sor...\n")

print("Hoşça Kalın!")
