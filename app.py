# app.py
import os
import re
import json
import shutil
import tempfile
import streamlit as st
import whisper

# Hugging Face
try:
    from transformers import pipeline
except Exception:
    from transformers.pipelines import pipeline

from pydub import AudioSegment

# Define Custom Colors
ACCENT_BLUE = "#1F77B4"  # A rich, professional blue
LIGHT_BG = "#F9FBFC"     # Very light gray for backgrounds/sidebar
SUCCESS_GREEN = "#2CA02C" # A clean success green

# --------------------------- #
# Streamlit Page Setup
# --------------------------- #
st.set_page_config(
    page_title="Meeting Notes & Action Item Extractor",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling (Kept for modern look) ---
st.markdown(
    f"""
    <style>
    /* 1. Global App & Text Colors */
    .stApp {{ background-color: #ffffff; color: #1e1e1e; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif, "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol"; }}
    h1, h2, h3, h4, h5, h6, p, div, span, label {{ color: #1e1e1e !important; }}
    
    /* 2. Sidebar Styling */
    .st-emotion-cache-1cypcdp {{
        background-color: {LIGHT_BG}; /* Subtle background */
        border-right: 1px solid #e0e0e0;
        padding-top: 1rem;
    }}

    /* 3. Primary Accent Color (Buttons, Checkboxes, etc.) */
    .stDownloadButton > button, .stButton > button {{
        background-color: {ACCENT_BLUE} !important;
        color: white !important;
        border: none !important;
        border-radius: 6px !important;
        transition: background-color 0.3s;
    }}
    .stDownloadButton > button:hover, .stButton > button:hover {{
        background-color: #175e95 !important;
    }}
    .stCheckbox label div[data-testid="stDecoration"] {{
        border-color: {ACCENT_BLUE} !important;
    }}
    .stCheckbox label div[data-testid="stDecoration"]:has(svg) {{
        background-color: {ACCENT_BLUE} !important;
    }}

    /* 4. Info/Success/Status Components */
    .stAlert.info, .stAlert.success {{ border-left: 5px solid {ACCENT_BLUE}; }}
    .stAlert.success {{ border-left: 5px solid {SUCCESS_GREEN}; }}
    .stAlert > div {{ border-radius: 8px; }}
    
    /* 5. Audio Player Look */
    .stAudio {{
        padding: 15px;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.05);
    }}
    
    /* 6. Tabs Look (Removed Tabs, but keeping Expander styling for results) */
    .stExpander {{
        border: 1px solid #e0e0e0; /* Neutral border for top-level results */
        border-radius: 8px;
        background-color: white;
        margin-bottom: 15px; /* More spacing between sections */
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }}
    /* Inner task expanders can use the light background */
    .stExpander > div > div[data-testid="stExpander-body"] .stExpander {{
        background-color: {LIGHT_BG}; 
        border-color: #dddddd;
        box-shadow: none;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("Runs **offline** using Whisper + Hugging Face models.")
    st.markdown("---")
    st.markdown("### Workflow:")
    st.markdown("1. Upload audio\n2. Transcribe (Whisper)\n3. Summarize\n4. Extract Participants / Times / Action Items")

st.title("📝 Meeting Notes & Action Item Extractor")
st.caption("Upload an audio file → Transcription → Summary → Structured Insights")
st.markdown("---")

# --------------------------- #
# Load Models (cached)
# --------------------------- #
@st.cache_resource
def load_models():
    # Transcription
    whisper_model = whisper.load_model("small")

    # Summarizer
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

    # Action-item extractor: prefer flan-t5-large; fallback to base
    try:
        extractor = pipeline("text2text-generation", model="google/flan-t5-large")
    except Exception:
        extractor = pipeline("text2text-generation", model="google/flan-t5-base")

    # Participants via NER (PERSON entities)
    ner = pipeline(
        "token-classification",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple"
    )
    return whisper_model, summarizer, extractor, ner

with st.spinner("🔄 Loading AI models..."):
    whisper_model, summarizer, extractor, ner = load_models()

# --------------------------- #
# Helpers (UNCHANGED)
# --------------------------- #
# ... (All helper functions remain exactly the same) ...
def split_audio(file_path, chunk_length_ms=30_000):
    audio = AudioSegment.from_file(file_path)
    chunks = []
    tmpdir = tempfile.mkdtemp(prefix="chunks_")
    for i in range(0, len(audio), chunk_length_ms):
        chunk = audio[i:i + chunk_length_ms]
        chunk_name = os.path.join(tmpdir, f"chunk_{i//chunk_length_ms}.wav")
        chunk.export(chunk_name, format="wav")
        chunks.append(chunk_name)
    return chunks, tmpdir

def cleanup_tmpdir(tmpdir):
    try:
        shutil.rmtree(tmpdir)
    except Exception:
        pass

def clean_name_token(token: str) -> str:
    t = token.replace("##", "").strip()
    t = re.sub(r"[^A-Za-z\s\.\-']", "", t)
    return t.strip()

def title_dedupe(items):
    seen, out = set(), []
    for x in items:
        x = x.strip()
        if not x:
            continue
        x = clean_name_token(x).title()
        if len(x) <= 1:
            continue
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def extract_participants_with_ner(text: str):
    persons = []
    try:
        ents = ner(text)
        for e in ents:
            if e.get("entity_group") == "PER":
                persons.append(e.get("word", ""))
    except Exception:
        pass
    return title_dedupe(persons)

# Robust time and date finder (regex only)
TIME_PAT = re.compile(
    r"\b(?:[01]?\d|2[0-3])(?::[0-5]\d)?\s?(?:a\.?m\.?|p\.?m\.?)\b|\b(?:[01]?\d|2[0-3]):[0-5]\d\b",
    flags=re.IGNORECASE
)
DATE_PAT = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2}(?:,\s*\d{4})?)\b",
    flags=re.IGNORECASE
)
RELATIVE_PAT = re.compile(
    r"\b(?:today|tomorrow|tmrw|tonight|this\s+(?:morning|afternoon|evening|week|month)|"
    r"next\s+(?:mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?|week|month)|"
    r"(?:mon|tue|wed|thu|fri|sat|sun)(?:day)?|end\s+of\s+day|eod|by\s+friday|by\s+eod)\b",
    flags=re.IGNORECASE
)

def extract_times_dates(text: str):
    times = [m.group(0) for m in TIME_PAT.finditer(text)]
    dates = [m.group(0) for m in DATE_PAT.finditer(text)]
    relatives = [m.group(0) for m in RELATIVE_PAT.finditer(text)]
    # normalize and dedupe (preserve order)
    def norm(seq):
        out, seen = [], set()
        for s in seq:
            s = re.sub(r"\s+", " ", s.strip()).lower()
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out
    return norm(times), norm(dates), norm(relatives)

def try_parse_json(s: str):
    """Try hard to extract a JSON array from model output."""
    if not s:
        return None
    s = s.strip()

    # If model added extra text, pull the outermost [...]:
    if "[" in s and "]" in s:
        start, end = s.find("["), s.rfind("]") + 1
        candidate = s[start:end]
    else:
        candidate = s

    for txt in (candidate, candidate.replace("'", "\"")):
        try:
            return json.loads(txt)
        except Exception:
            pass
    return None

def filter_junky_tasks(tasks):
    """Drop items that look like alphabet lists or too short."""
    cleaned = []
    for t in tasks:
        task = (t.get("task") if isinstance(t, dict) else str(t)).strip()
        # too short or just single letters / comma alphabets
        if len(task) < 4:
            continue
        if re.fullmatch(r"[a-z](?:\s*,\s*[a-z]){2,}", task, flags=re.IGNORECASE):
            continue
        if re.fullmatch(r"[a-z]", task, flags=re.IGNORECASE):
            continue
        # rebuild normalized dict
        if isinstance(t, dict):
            cleaned.append({
                "task": task,
                "assignee": t.get("assignee") or None,
                "due": t.get("due") or None
            })
        else:
            cleaned.append({"task": task, "assignee": None, "due": None})
    return cleaned


# --------------------------- #
# File Upload & Processing
# --------------------------- #
uploaded_file = st.file_uploader("🎤 Upload an audio file", type=["mp3", "wav", "m4a"])

if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/mp3")

    tmp_audio_path = "temp_audio.wav"
    with open(tmp_audio_path, "wb") as f:
        f.write(uploaded_file.read())

    # Processing Status
    with st.status("Processing Audio...", expanded=True) as status:
        
        # 1) Transcribe (Whisper)
        st.markdown("1. **Transcribing Audio (Whisper)...**")
        chunks, tmpdir = split_audio(tmp_audio_path)
        transcriptions = []
        for chunk in chunks:
            try:
                r = whisper_model.transcribe(chunk, fp16=False)
                text_piece = r.get("text") if isinstance(r, dict) else str(r)
            except Exception:
                text_piece = ""
            transcriptions.append(text_piece)
        transcript = " ".join([t for t in transcriptions if t]).strip()
        cleanup_tmpdir(tmpdir)
        st.success("✅ Transcription Complete.")

        # 2) Summarize
        st.markdown("2. **Generating Summary (BART)...**")
        try:
            summary = summarizer(transcript, max_length=180, min_length=60, do_sample=False)[0]["summary_text"]
        except Exception:
            summary = transcript[:1200]
        st.success("✅ Summary Ready.")

        # 3) Extract structured outputs
        st.markdown("3. **Extracting Participants, Times, and Action Items (FLAN-T5, NER)...**")

        participants = extract_participants_with_ner(transcript)
        times_only, dates_only, relatives = extract_times_dates(transcript)
        
        prompt_tasks = (
            "Extract ACTION ITEMS from the meeting summary.\n"
            "Return ONLY a JSON array. Each element must be an object with exactly these keys:\n"
            '  "task" (string), "assignee" (string or null), "due" (string or null)\n'
            "Rules:\n"
            "- Split multiple tasks in one sentence into separate objects.\n"
            "- Use a PERSON name from the text as assignee if present; else null (do not invent names).\n"
            "- Due may be explicit (e.g., 2025-07-10, 10:30 AM) or relative (e.g., tomorrow, Friday) if present; else null.\n"
            "- Tasks must be meaningful verb phrases (e.g., 'Prepare slides'); never output single letters or alphabet lists.\n\n"
            "Meeting summary:\n" + summary
        )
        try:
            tasks_raw = extractor(
                prompt_tasks,
                max_new_tokens=256,
                do_sample=False
            )[0]["generated_text"]
        except Exception:
            tasks_raw = "[]"

        tasks = try_parse_json(tasks_raw) or []
        if isinstance(tasks, dict):
            for v in tasks.values():
                if isinstance(v, list):
                    tasks = v
                    break
            if not isinstance(tasks, list):
                tasks = []

        normalized_tasks = filter_junky_tasks(tasks)

        st.success("✅ Extraction Complete.")
        status.update(label="Processing Complete! (Results below)", state="complete", expanded=False)

    st.markdown("---")

    # --------------------------- #
    # Results UI (Expander Layout - replacing Tabs)
    # --------------------------- #
    st.header("Results")

    # 1. Transcript Expander
    with st.expander("📜 Full Transcript", expanded=False):
        st.subheader("Transcript")
        st.markdown(f"**Word Count:** {len(transcript.split())}")
        st.text_area(
            "Read-only Transcript",
            transcript if transcript else "—",
            height=300,
            disabled=True 
        )
        st.download_button(
            label="📥 Download Transcript (.txt)",
            data=transcript,
            file_name="meeting_transcript.txt",
            mime="text/plain",
            disabled=not bool(transcript),
            use_container_width=True
        )

    # 2. Summary Expander
    with st.expander("📝 Summary", expanded=False):
        st.subheader("Meeting Summary")
        st.info(summary if summary else "—")
        st.download_button(
            label="📥 Download Summary (.txt)",
            data=summary,
            file_name="meeting_summary.txt",
            mime="text/plain",
            disabled=not bool(summary),
            use_container_width=True
        )

    # 3. Action Items Expander
    with st.expander("✅ Action Items", expanded=True): # Default to expanded for immediate focus
        st.subheader("Action Items")
        if normalized_tasks:
            for idx, it in enumerate(normalized_tasks, 1):
                # Inner Expander for individual tasks (styling via CSS)
                with st.expander(f"**Task {idx}:** {it['task'][:90].strip()}...", expanded=True): 
                    
                    st.checkbox("Mark Done", key=f"task_done_{idx}", help="Mark this action item as complete.")
                        
                    st.markdown(f"**Task:** {it['task']}")
                    st.markdown(f"**Assignee:** `{it['assignee'] or 'Not detected'}`")
                    st.markdown(f"**Due Date:** `{it['due'] or 'Not detected'}`")

            st.download_button(
                label="📥 Download Action Items (JSON)",
                data=json.dumps(normalized_tasks, indent=2),
                file_name="action_items.json",
                mime="application/json",
                use_container_width=True
            )
        else:
            st.info("No clear action items detected. Try speaking with clear verbs like 'prepare', 'send', or 'review'.")

    # 4. Meeting Insights Expander
    with st.expander("👥 Meeting Insights", expanded=False):
        st.subheader("Structured Meeting Insights")

        st.markdown("### 👥 Participants Mentioned")
        if participants:
            st.code(", ".join(participants), language="text")
        else:
            st.info("No participant names detected.")

        st.markdown("### ⏰ Times, Dates & Relative Deadlines")
        
        all_times_dates = times_only + dates_only + relatives
        if all_times_dates:
            st.code(", ".join(all_times_dates), language="text")
        else:
            st.info("No explicit times or dates detected.")
            
    try:
        os.remove(tmp_audio_path)
    except Exception:
        pass