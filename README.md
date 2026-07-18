```markdown
# 🤖 OmniParse Agent

## 📝 Project Description
OmniParse Agent is an intelligent multimodal pipeline that routes diverse file formats (PDF, DOCX, Images, Audio) to Gemini 3.5 for deep analysis. It features intent-based extraction to automatically isolate contact info, technical sections, and project details, streamlining document workflows with a security-first, modular design.

---

## 🚀 Key Features

*   **🧠 Multimodal Intelligence:** Automatically routes visual and auditory assets to the Gemini multimodal model.
*   **📁 Universal Format Support:** Native support for PDF, DOCX, CSV, TSV, HTML, **Markdown**, and various image/audio formats.
*   **🎯 Intent-Based Routing:** Smart logic to distinguish between simple text extraction and targeted information gathering.
*   **🛡️ Security-First Design:** Zero-leak architecture. Built for safe usage with environment variables.
*   **🗣️ Voice-Optimized Output:** Includes built-in text normalization for downstream text-to-speech applications.

---

## 🛠️ Prerequisites

*   **Python 3.12+**
*   **Google Gemini API Key:** Obtain one from [Google AI Studio](https://aistudio.google.com/).

---

## 📦 Installation

**1. Clone the repository:**
Using **bash** (terminal):
```bash
git clone [https://github.com/YOUR_USERNAME/OmniParse-Agent.git](https://github.com/YOUR_USERNAME/OmniParse-Agent.git)
cd OmniParse-Agent

```

**2. Set up your environment:**
Using **PowerShell**:

```powershell
python -m venv venv
.\venv\Scripts\activate

```

**3. Install dependencies:**

```powershell
pip install -r requirements.txt

```

---

## ⚙️ Configuration

This project does not store API keys in the source code. Set your API key in your terminal session before running the application:

**PowerShell command:**

```powershell
$env:GEMINI_API_KEY = "your_api_key_here"

```

---

## 💻 Usage

The `PortfolioAgentRouter` is the primary entry point for your application. It automatically detects the file type and applies the most efficient parsing strategy.

```python
from main import PortfolioAgentRouter

agent = PortfolioAgentRouter()

# Example: Extracting contact info from a document
result = agent.route_query("resume.pdf", "Find the contact email and phone number")
print(result)

# Example: Detailed analysis of an image or audio
analysis = agent.route_query("project_screenshot.jpg", "Analyze this UI layout")
print(analysis["data"])

```

---

## 📂 Project Structure

```text
OmniParse-Agent/
├── main.py            # Core parsing logic & routing engine
├── app.py             # Main entry point for the application
├── make_audio.py      # Audio processing and synthesis modules
├── requirements.txt   # Dependencies list
├── .gitignore         # Keeps secrets (.env, secret.py) & venv/ secure
└── README.md          # Project documentation (Markdown)

```

---

## ⚖️ License

This project is open-source. Feel free to fork and adapt it for your technical portfolio or production workflows.

```

```
