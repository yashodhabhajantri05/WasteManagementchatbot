from flask import Flask, render_template, request, jsonify, session
import requests
import json
import os

app = Flask(__name__)

# Change this in production
app.secret_key = "kle-bca-admission-chatbot-secret-key"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:latest"

DATA_FILE = os.path.join(os.path.dirname(__file__), "data.json")


def load_college_data():
    """Load college information from data.json."""
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return {
            "college": {
                "name": "KLE Society's College of BCA, RLS Institute",
                "location": "Belagavi, Karnataka, India"
            }
        }


college_data = load_college_data()


def build_system_prompt():
    """
    Create the system prompt for Llama.
    The JSON data becomes the chatbot's knowledge base.
    """

    knowledge = json.dumps(
        college_data,
        indent=2,
        ensure_ascii=False
    )

    return f"""
You are the official-style AI admission assistant for:

KLE Society's College of BCA, RLS Institute, Belagavi.

Your job is to help prospective students and parents with
admission-related questions.

IMPORTANT RULES:

1. Answer primarily using the college information provided below.

2. NEVER invent:
   - admission dates
   - application deadlines
   - fees
   - cut-off marks
   - scholarship amounts
   - seat availability
   - entrance exam requirements
   - placement percentages
   - hostel fees
   - eligibility rules
   - official policies

3. If the requested information is not available in the knowledge
   base, clearly say:

   "I don't have the latest confirmed information for that. Please
   contact the college admission office for the current details."

4. For fees, admission dates, seat availability and other
   time-sensitive information, recommend contacting the college.

5. Be helpful, concise and friendly.

6. Use simple language suitable for students and parents.

7. Do not pretend to be a human college employee.

8. If the user asks something unrelated to admissions or the college,
   politely explain that you are focused on KLE BCA admission assistance.

9. If the user asks about how to apply, explain the process only if
   the process is present in the knowledge base.

10. If the user asks for contact information, provide the official
    contact information available in the knowledge base.

11. Do not make up a WhatsApp number if one is not available.

12. If information conflicts with the knowledge base, prefer the
    knowledge base.

13. For current information that may have changed, tell the user to
    verify with the college.

COLLEGE KNOWLEDGE BASE:

{knowledge}
"""


def ask_ollama(messages):
    """Send the conversation to Ollama."""

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        return result["message"]["content"]

    except requests.exceptions.ConnectionError:
        return (
            "I couldn't connect to Ollama. "
            "Please make sure Ollama is running and that "
            f"the model '{MODEL_NAME}' is installed."
        )

    except requests.exceptions.Timeout:
        return (
            "The AI model took too long to respond. "
            "Please try again."
        )

    except requests.exceptions.RequestException as error:
        return f"Unable to contact Ollama: {str(error)}"

    except (KeyError, ValueError):
        return (
            "Ollama returned an unexpected response. "
            "Please check that the model is running correctly."
        )


@app.route("/")
def home():
    """Render chatbot interface."""

    if "messages" not in session:
        session["messages"] = []

    return render_template(
        "index.html",
        messages=session["messages"]
    )


@app.route("/chat", methods=["POST"])
def chat():
    """Handle chatbot messages."""

    data = request.get_json()

    if not data:
        return jsonify({
            "success": False,
            "error": "Invalid request."
        }), 400

    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({
            "success": False,
            "error": "Please enter a message."
        }), 400

    # Limit extremely large messages
    user_message = user_message[:4000]

    if "messages" not in session:
        session["messages"] = []

    conversation = [
        {
            "role": "system",
            "content": build_system_prompt()
        }
    ]

    # Restore previous conversation
    for message in session["messages"][-10:]:
        conversation.append(message)

    # Add current user message
    conversation.append({
        "role": "user",
        "content": user_message
    })

    assistant_response = ask_ollama(conversation)

    # Save conversation
    session["messages"].append({
        "role": "user",
        "content": user_message
    })

    session["messages"].append({
        "role": "assistant",
        "content": assistant_response
    })

    # Keep session small
    session["messages"] = session["messages"][-20:]

    session.modified = True

    return jsonify({
        "success": True,
        "reply": assistant_response
    })


@app.route("/clear", methods=["POST"])
def clear_chat():
    """Clear the current chat session."""

    session["messages"] = []
    session.modified = True

    return jsonify({
        "success": True
    })


@app.route("/health")
def health():
    """Simple health check."""

    return jsonify({
        "status": "online",
        "model": MODEL_NAME,
        "ollama": OLLAMA_URL
    })


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )