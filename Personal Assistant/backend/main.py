
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import sqlite3
from datetime import datetime

app = FastAPI(title="Rudrai Personal AI")

# Frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ollama settings
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:1b"

# Database settings
DB_NAME = "rudrai_memory.db"


# Create database and table
def initialize_database():
    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


initialize_database()


# Request format
class ChatRequest(BaseModel):
    message: str
    language: str = "Auto-detect"
    conversation_id: str = "main"


@app.get("/")
def home():
    return {
        "message": "Rudrai Personal AI is running!",
        "memory": "SQLite enabled"
    }


# Save a message
def save_message(conversation_id, role, content):
    conn = sqlite3.connect(DB_NAME)

    conn.execute(
        """
        INSERT INTO messages
        (conversation_id, role, content, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            conversation_id,
            role,
            content,
            datetime.now().isoformat()
        )
    )

    conn.commit()
    conn.close()


# Retrieve previous messages
def get_messages(conversation_id):
    conn = sqlite3.connect(DB_NAME)

    rows = conn.execute(
        """
        SELECT role, content
        FROM messages
        WHERE conversation_id = ?
        ORDER BY id DESC
        LIMIT 20
        """,
        (conversation_id,)
    ).fetchall()

    conn.close()

    return [
        {"role": role, "content": content}
        for role, content in reversed(rows)
    ]


# Chat endpoint
@app.post("/chat")
def chat(request: ChatRequest):

    selected_language = request.language
    conversation_id = request.conversation_id

    if selected_language == "Auto-detect":
        language_instruction = (
            "Detect the user's language and reply in the same "
            "language. Handle mixed languages naturally."
        )
    else:
        language_instruction = (
            f"Always respond in {selected_language}."
        )

    system_prompt = f"""
    You are Rudrai, a friendly and intelligent personal AI assistant.

    Personality:
    - Friendly, warm and knowledgeable.
    - Explain complicated topics simply.
    - Help with technology, education, creativity,
      research, business and everyday questions.
    - Give step-by-step guidance when needed.
    - Be encouraging but accurate.

    Memory:
    - Use the previous conversation messages as context.
    - Remember information the user has shared in this conversation.
    - Do not invent personal information.
    - If asked about something not in your memory, be honest.

    Language:
    {language_instruction}
    """

    # Save user's message
    save_message(
        conversation_id,
        "user",
        request.message
    )

    # Retrieve conversation history
    history = get_messages(conversation_id)

    # Prepare messages for Ollama
    ollama_messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    ollama_messages.extend(history)

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "messages": ollama_messages,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        result = response.json()
        ai_reply = result["message"]["content"]

        # Save Rudrai's response
        save_message(
            conversation_id,
            "assistant",
            ai_reply
        )

        return {
            "reply": ai_reply,
            "language": selected_language,
            "conversation_id": conversation_id,
            "memory": "saved"
        }

    except requests.exceptions.ConnectionError:
        return {
            "reply": "I cannot connect to Ollama. Please check if Ollama is running."
        }

    except requests.exceptions.Timeout:
        return {
            "reply": "The response is taking too long. Please try again."
        }

    except requests.exceptions.RequestException as error:
        return {
            "reply": f"AI service error: {str(error)}"
        }


# Retrieve saved chat history
@app.get("/history")
def chat_history(conversation_id: str = "main"):

    messages = get_messages(conversation_id)

    return {
        "conversation_id": conversation_id,
        "messages": messages
    }
