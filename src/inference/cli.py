import requests
import time
import os

URL = "http://127.0.0.1:8000/generate"
HISTORY_FILE = "chat_history.txt"


def stream_print(text, delay=0.01):
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


print("VanshGPT CLI")
print("Commands: /exit  /clear  /save")

history = []

while True:
    user_input = input("\nYou: ").strip()

    if user_input == "/exit":
        break

    if user_input == "/clear":
        clear_screen()
        continue

    if user_input == "/save":
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            for h in history:
                f.write(h + "\n\n")
        print("Chat saved to chat_history.txt")
        continue

    payload = {
        "prompt": user_input,
        "max_new_tokens": 120
    }

    r = requests.post(URL, json=payload)
    output = r.json()["output"]

    history.append("You: " + user_input)
    history.append("VanshGPT: " + output)

    print("\nVanshGPT:")
    stream_print(output)