# 🤖 Emotion + Intent Conversational AI

A full-stack AI application that detects **user intent**, **emotion**, and generates **empathetic responses** using LLMs.

Built with:

* ⚡ FastAPI (backend API)
* 🎨 Streamlit (frontend UI)
* 🧠 HuggingFace Transformers (NLP models)
* 🚀 Groq LLM (response generation)
* 📦 uv (fast Python package manager)

---

## ✨ Features

* 🧠 Intent Detection (zero-shot classification)
* ❤️ Emotion Detection
* 💬 Context-aware conversation (memory support)
* 🤖 LLM-generated empathetic responses
* ⚡ Real-time API + Streamlit chat UI

---

## 📁 Project Structure

```
.
├── main.py              # FastAPI backend
├── streamlit_app.py    # Streamlit frontend
├── .env               # Environment variables
├── README.md
```

---

## ⚙️ Requirements

* Python **3.10 or 3.11** (⚠️ 3.14 not recommended)
* [uv](https://github.com/astral-sh/uv) installed

---

## 🚀 Setup Instructions (Using uv)

### 1. Clone the repository

```
git clone <your-repo-url>
cd <your-project-folder>
```

---

### 2. Create virtual environment

```
uv venv
```

Activate it:

**Windows**

```
.venv\Scripts\activate
```

**Mac/Linux**

```
source .venv/bin/activate
```

---

### 3. Install dependencies

```
uv pip install fastapi uvicorn streamlit requests python-dotenv torch transformers langchain-groq
```

---

### 4. Create `.env` file

```
GROQ_API_KEY=your_groq_api_key_here
```

---

## ▶️ Running the Application

### Step 1: Start FastAPI backend

```
uvicorn main:app --reload
```

API will run at:

```
http://localhost:8000
```

---

### Step 2: Start Streamlit frontend

Open a new terminal:

```
streamlit run streamlit_app.py
```

App will open at:

```
http://localhost:8501
```

---

## 🔌 API Endpoint

### POST `/chat`

**Request Body**

```json
{
  "message": "I can't log into my account",
  "history": []
}
```

**Response**

```json
{
  "input": "...",
  "intent": {
    "label": "login_issue",
    "confidence": 0.95
  },
  "emotion": {
    "label": "frustration",
    "confidence": 0.91
  },
  "response": "I'm sorry you're facing this issue..."
}
```

---

## 🧠 Models Used

* `facebook/bart-large-mnli` → Intent classification
* `j-hartmann/emotion-english-distilroberta-base` → Emotion detection
* Groq LLM (`llama-3.3-70b-versatile`) → Response generation

---

## 🔥 Future Improvements

* 🔴 Real-time streaming responses
* 🧠 Persistent memory (database)
* 🌐 Deployment (Streamlit Cloud + FastAPI hosting)
* 🔐 Authentication system

---

## 📜 License

MIT License
