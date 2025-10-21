# Meeting Notes & Action Item Extractor

This project converts meeting audio into structured meeting notes and action items using OpenAI's Whisper (speech-to-text) and an LLM for summarization / task extraction.

## Features
- Upload audio (mp3/wav) via a Streamlit web UI
- Transcription using OpenAI Whisper API (or local model if preferred)
- Summarization and action-item extraction using OpenAI Chat completions
- Downloadable notes and action items

## Requirements
- Python 3.10+
- An OpenAI API key with access to Whisper + Chat models.

## Setup
1. Clone or unzip the project.
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux / macOS
   .venv\Scripts\activate    # Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file based on `.env.example` and set your `OPENAI_API_KEY`.

## Run
```bash
streamlit run app.py
```

## Notes and Tips
- The app uses the OpenAI Whisper endpoint for transcription (if available). You can switch to a local whisper model or other STT services if desired.
- Model names used in the code are placeholders (`gpt-4o-mini`, `whisper-1`). Use the model names that you have access to.
- Speaker diarization is not implemented in this minimal scaffold. Consider using pyannote.audio or assemblyai for diarization.

## Project Structure
```
meeting-notes-extractor/
├─ app.py
├─ requirements.txt
├─ utils/
│  ├─ transcribe.py
│  └─ llm.py
├─ .env.example
└─ README.md
```

## License
MIT
