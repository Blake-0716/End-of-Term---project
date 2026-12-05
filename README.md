# Smart Lecture & Meeting Notes Organizer

An end-to-end AI voice productivity assistant that transcribes bilingual Mandarin-English recordings into polished Traditional Chinese text, extracts structured lecture notes or meeting action items, synthesizes audio summaries, and supports grounded transcript Q&A.

---

## Demo Video

[![Demo Video](https://img.youtube.com/vi/YOUR_YOUTUBE_VIDEO_ID/0.jpg)](https://www.youtube.com/watch?v=YOUR_YOUTUBE_VIDEO_ID)

> **Video Link:** [https://www.youtube.com/watch?v=YOUR_YOUTUBE_VIDEO_ID](https://www.youtube.com/watch?v=YOUR_YOUTUBE_VIDEO_ID) (Unlisted on YouTube, < 3 minutes)

---

## Screenshots

### 1. Meeting Minutes Mode, Action Items Table & TTS Audio Summary
![Meeting Minutes Mode](images/screen1.png)

### 2. Lecture Notes Mode & Proofread Traditional Chinese Transcript
![Lecture Notes Mode](images/screen2.png)

### 3. Grounded Interactive Transcript Q&A
![Transcript Q&A](images/screen3.png)

---

## 1. Problem Statement & Target Users

* **Problem:** Students and project teams frequently record lectures or group meetings, yet re-listening to raw audio files to extract key concepts, task assignments, and deadlines is time-consuming. Furthermore, standard speech recognition models often output Simplified Chinese or lack proper punctuation when handling Mandarin-English code-switching.
* **Target Users:** University students organizing course lectures and exam deadlines, as well as project teams needing instant meeting minutes, clear task ownership tables, and quick Q&A lookups from recorded discussions.

---

## 2. Key Features

* **Dual-Track Speech-to-Text (ASR):** Supports both direct microphone recording and audio file uploads (`WAV`, `MP3`, `M4A`). Automatically routes audio through Whisper (`/audio/transcriptions`) with an automatic multimodal fallback (`Furen-omni`) if standard transcription endpoints are restricted.
* **Traditional Chinese Normalization & Proofreading:** Converts raw ASR output into Taiwanese Traditional Chinese using `OpenCC (s2twp)` and refines punctuation, paragraph breaks, and technical terminology via `Furen-large`. Includes an **editable transcript box** for quick manual corrections.
* **Dual-Mode Structured Extraction:**
  * **Meeting Minutes Mode:** Generates a 3-sentence executive conclusion, key discussion points, and a Markdown **Action Items Table** (`Task | Owner | Deadline`).
  * **Lecture Notes Mode:** Generates a 3-sentence topic summary, core knowledge points, and a Markdown **Assignments & Exams Table**.
* **Grounded Transcript Q&A:** Lets users ask follow-up questions strictly grounded in the verified transcript, refusing to hallucinate details not mentioned in the recording.
* **Audio Summary Playback & Markdown Export:** Synthesizes clean Taiwanese Mandarin speech (`zh-TW-HsiaoChenNeural` via `edge-tts`) for hands-free review and exports a downloadable `.md` report.

---

## 3. System Architecture & How It Works

![System Architecture](images/architecture.png)

### Tech Stack

| Component | Technology / Model | Purpose |
| :--- | :--- | :--- |
| **Web Interface** | `Gradio` (`gr.Blocks`) | Interactive UI for audio input, mode switching, editable transcript, and Q&A chatbot |
| **Speech Recognition (ASR)** | `Whisper` (`whisper-large-v3` / `Asr`) & `Furen-omni` | Dual-track audio transcription with base64 multimodal fallback |
| **Text Normalization** | `OpenCC` (`s2twp`) | Converts Simplified Chinese characters and vocabulary into Taiwanese Traditional Chinese |
| **LLM Backbone** | `Furen-large` (NKUST AIHub) | Transcript proofreading, structured note/action extraction, and grounded Q&A |
| **Text-to-Speech (TTS)** | `edge-tts` (`zh-TW-HsiaoChenNeural`) | Generates natural Taiwanese Mandarin audio playback of the structured summary |

### Key Technical Challenges & Solutions

1. **API Endpoint Restriction Fallback:** Some OpenAI-compatible gateways expose multimodal chat models (`Furen-omni`) while restricting direct `/audio/transcriptions` calls. I implemented a two-stage fallback in `transcribe_and_polish()` that first attempts standard Whisper transcription and seamlessly switches to base64 audio input via `Furen-omni` (or Groq Whisper if configured).
2. **Preventing TTS from Reading Raw Markdown:** Feeding structured Markdown tables and headers (`###`, `**`, `|`) directly into `edge-tts` causes the voice synthesizer to read punctuation symbols aloud. I built a regex pre-processor (`clean_markdown_for_tts()`) to strip formatting tokens and cap synthesis length for low-latency playback.
3. **Code-Switching Terminology Drift:** In bilingual Mandarin-English speech, technical terms can be misrecognized as phonetic homophones. Adding an **editable transcript component** between ASR proofreading and downstream Q&A allows users to fix domain terms before querying the transcript.

---

## 4. Experimental Results & Limitations

* **Empirical Test Case:** Tested on a 33-second bilingual (Mandarin + English) project kickoff recording assigning tasks for a Deep Learning final project.
* **Performance:** The pipeline accurately extracted all three team members' responsibilities and deadlines into a clean Markdown table, generated a 1-minute 7-second `zh-TW` audio summary, exported a `1.6 KB` Markdown report, and accurately answered follow-up questions in Transcript Q&A.
* **Observed Limitation (Tricky Case):** Under fast Mandarin-English code-switching without domain-specific fine-tuning, phonetic homophones caused `"Whisper"` to be transcribed as `"Weaver"` / `"Weather"` and `"Gradio"` as `"video"`. While the LLM preserved surrounding context, users should review technical proper nouns in the editable transcript box before exporting final notes.

---

## 5. Installation & Quick Start

### Prerequisites
* Python 3.10 or higher
* An OpenAI-compatible API key (NKUST AIHub `Furen-large` / `Furen-omni`, or Groq API)

### Step-by-Step Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Blake-0716/End-of-Term---project.git
   cd End-of-Term---project
   ```
2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your API credentials (never commit `.env` to GitHub):
   ```bash
   cp .env.example .env
   ```
   Example `.env` configuration:
   ```env
   LLM_API_URL=https://www.iai.nkust.edu.tw/aihub/v1/
   MODEL_NAME=Furen-large
   API_KEY=your_api_key_here
   # Optional: Groq API key for fast Whisper ASR
   # GROQ_API_KEY=your_groq_key_here
   ```

4. **Run the application:**
   ```bash
   python app.py
   ```
   Open the local URL shown in the terminal (typically `[http://127.0.0.1:7860](http://127.0.0.1:7860)`) in your browser.

---

## 6. AI Tools & Development Assistance

* **Code & Architecture Assistance:** Google Gemini was used to assist with debugging API routing fallbacks, designing the Gradio UI layout, and structuring the English documentation.
* **AI Models Integrated in App:** `Furen-large` and `Furen-omni` (NKUST AIHub), `Whisper` (OpenAI / Groq), and `edge-tts` (`zh-TW-HsiaoChenNeural`).

---

## 7. References & Model Credits

* **Gradio:** [https://www.gradio.app/](https://www.gradio.app/)
* **OpenAI Whisper:** Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* ([https://github.com/openai/whisper](https://github.com/openai/whisper))
* **OpenCC (Open Chinese Convert):** [https://github.com/BYVoid/OpenCC](https://github.com/BYVoid/OpenCC)
* **Edge-TTS:** [https://github.com/rany2/edge-tts](https://github.com/rany2/edge-tts)
* **Course Reference:** NKUST Deep Learning Final Project Guidelines (`dr-chenglung/term-project-guide`)