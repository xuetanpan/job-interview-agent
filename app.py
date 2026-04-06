import os
import re
import requests
import pandas as pd
import streamlit as st
import speech_recognition as sr
from io import BytesIO
from google import genai
from google.genai import types


# ── Data loading ──────────────────────────────────────────────────────────────
def is_google_sheets_url(source: str) -> bool:
    return "docs.google.com/spreadsheets" in source


def extract_sheet_id(url: str) -> str:
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if not match:
        raise ValueError("Could not find a Sheet ID in the URL.")
    return match.group(1)


def load_profile(source: str) -> str:
    if is_google_sheets_url(source):
        sheet_id = extract_sheet_id(source)
        export_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=xlsx"
        resp = requests.get(export_url, timeout=15)
        if resp.status_code == 403:
            raise PermissionError(
                "Could not access the sheet. Make sure it is shared as "
                "'Anyone with the link can view'."
            )
        resp.raise_for_status()
        xl = pd.ExcelFile(BytesIO(resp.content))
    else:
        if not os.path.exists(source):
            raise FileNotFoundError(f"File not found: {source}")
        xl = pd.ExcelFile(source)

    sections = []
    for sheet_name in xl.sheet_names:
        df = xl.parse(sheet_name).dropna(how="all")
        if df.empty:
            continue
        section = format_sheet(sheet_name, df)
        if section:
            sections.append(section)
    return "\n\n".join(sections)


def format_sheet(name: str, df: pd.DataFrame) -> str:
    if name == "User Details":
        lines = ["## Personal Details"]
        for _, row in df.iterrows():
            field, value = row.iloc[0], row.iloc[1]
            if pd.notna(field) and pd.notna(value):
                lines.append(f"- {field}: {value}")
        return "\n".join(lines)

    if name == "Skills":
        lines = ["## Skills"]
        for _, row in df.iterrows():
            category = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            pillar   = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            details  = row.iloc[2] if pd.notna(row.iloc[2]) else ""
            if category or pillar or details:
                lines.append(f"- [{category}] {pillar}: {details}")
        return "\n".join(lines)

    if name == "Backgroud":
        lines = ["## Background & Experience"]
        for _, row in df.iterrows():
            category = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            role     = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            org      = row.iloc[2] if pd.notna(row.iloc[2]) else ""
            timeline = row.iloc[3] if pd.notna(row.iloc[3]) else ""
            if role or org:
                lines.append(f"- [{category}] {role} at {org} ({timeline})")
        return "\n".join(lines)

    if name == "STAR":
        lines = ["## Behavioural Interview Scenarios (STAR Format)"]
        for _, row in df.iterrows():
            scenario = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            sit_task = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            action   = row.iloc[2] if pd.notna(row.iloc[2]) else ""
            if scenario:
                lines.append(f"\n### {scenario}")
                if sit_task:
                    lines.append(f"Situation & Task: {sit_task}")
                if action:
                    lines.append(f"Action: {action}")
        return "\n".join(lines)

    if name == "Professional Philosophy":
        lines = ["## Professional Philosophy"]
        for _, row in df.iterrows():
            philosophy = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            benefit    = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            proof      = row.iloc[2] if pd.notna(row.iloc[2]) else ""
            if philosophy:
                lines.append(f"\n### {philosophy}")
                if benefit:
                    lines.append(f"Business Benefit: {benefit}")
                if proof:
                    lines.append(f"Technical Proof Point: {proof}")
        return "\n".join(lines)

    if name.startswith("Project Spotlight"):
        lines = [f"## {name}"]
        for _, row in df.iterrows():
            phase   = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            details = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            if phase:
                lines.append(f"\n**{phase}**")
            if details:
                lines.append(details)
        return "\n".join(lines)

    return f"## {name}\n{df.to_string(index=False)}"


# ── Prompts ───────────────────────────────────────────────────────────────────
def build_chat_system_prompt(profile: str) -> str:
    return f"""You are a personal career assistant helping the user prepare for job hunting and interviews.

Your answers must be grounded in the user's actual profile below — never fabricate details.

Guidelines:
- Use specific details from the profile in every answer
- For behavioural questions, draw from the STAR scenarios and construct a full STAR answer
- For technical questions, reference specific skills and project spotlights
- For "tell me about yourself", combine User Details, Background, and Professional Philosophy
- If the profile does not contain enough information, ask the user a specific follow-up question

User's profile:
{profile}
"""


# ── Gemini helpers ─────────────────────────────────────────────────────────────
def gemini_client() -> genai.Client:
    return genai.Client(api_key=st.session_state.api_key)


def send_chat_message(prompt: str) -> str:
    client = gemini_client()
    history = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in st.session_state.chat_messages
    ]
    history.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=st.session_state.chat_system_prompt
        ),
        contents=history,
    )
    return response.text


def generate_interview_questions(job_title: str, company: str, jd: str) -> list:
    client = gemini_client()
    prompt = f"""You are an experienced interviewer at {company} hiring for {job_title}.

Generate 8-10 realistic interview questions based on the job description. Include a mix of:
- 2-3 general behavioural questions ("Tell me about a time...")
- 2-3 personal journey / motivation questions (e.g. "Why this role?", "Where do you see yourself in 5 years?")
- 3-4 technical or role-specific questions drawn directly from the responsibilities and requirements in the JD

Job Description:
{jd}

Return ONLY a numbered list of questions, one per line. No other text."""

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
    )
    questions = []
    for line in response.text.strip().split("\n"):
        line = line.strip()
        if line:
            question = re.sub(r"^[\d]+[.\)]\s*", "", line).strip()
            if question:
                questions.append(question)
    return questions


def review_interview_answer(
    question: str, answer: str, job_title: str, company: str, jd: str, profile: str
) -> str:
    client = gemini_client()
    prompt = f"""You are an expert interview coach reviewing a candidate's answer.

Role: {job_title} at {company}

Job Description:
{jd}

Candidate's Profile:
{profile}

Interview Question:
{question}

Candidate's Answer:
{answer}

IMPORTANT: If the answer is too short, off-topic, a test word, or clearly not a genuine attempt \
(e.g. "testing", "hello", "abc", a single word unrelated to the question), do NOT fabricate feedback. \
Instead, respond with only: \
"⚠️ It looks like this isn't a real answer yet. Please record or type a genuine response to the question before requesting feedback."

Otherwise, provide a structured review using this exact format:

## Ratings
Rate each criterion 1–10, or "N/A" if not applicable to this specific question:
| Criterion | Rating | Notes |
|---|---|---|
| Relevance to the Question | | |
| Clarity & Communication | | |
| Depth of Knowledge / Expertise | | |
| Use of Evidence | | |
| Problem-Solving & Thinking | | |
| Behavioral Traits / Soft Skills | | |

## What Was Good
(2-3 specific strengths in the answer)

## What Could Be Improved
(2-3 specific weaknesses)

## How to Improve
(Concrete, actionable advice. Reference the candidate's actual profile where relevant — \
for example: "You could mention your Project Spotlight 1 where you..." or \
"Your STAR example about X would be perfect here because..." \
or "Your background at [org] demonstrates exactly what they're asking about.")"""

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
    )
    return response.text


# ── Audio transcription ───────────────────────────────────────────────────────
def transcribe_audio(audio_bytes: bytes) -> str:
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        return ""
    except sr.RequestError as e:
        raise RuntimeError(f"Speech recognition service error: {e}")


# ── Session initialisation ────────────────────────────────────────────────────
def initialise_session(source: str, key: str):
    if not source:
        st.error("Please enter a Google Sheet URL or local file path in the sidebar.")
        st.stop()
    if not key:
        st.error("Please enter your Gemini API key in the sidebar.")
        st.stop()
    try:
        profile = load_profile(source)
    except Exception as e:
        st.error(f"Could not load profile: {e}")
        st.stop()

    st.session_state.profile = profile
    st.session_state.chat_system_prompt = build_chat_system_prompt(profile)
    st.session_state.api_key = key
    st.session_state.chat_messages = []
    st.session_state.loaded_source = source


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Job Interview Agent", page_icon="💼", layout="centered")
st.title("💼 Job Interview Agent")
st.caption("Powered by Gemini 2.5 Flash Lite")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    data_source = st.text_input(
        "Google Sheet URL or local file path",
        value=st.session_state.get("data_source", ""),
        help="Paste your Google Sheets URL (shared as 'anyone with the link can view'), or a local file path.",
    )

    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        value=st.session_state.get("api_key", "") or os.environ.get("GEMINI_API_KEY", ""),
        help="Get your key at aistudio.google.com",
    )

    # Persist within this browser session only
    if data_source:
        st.session_state["data_source"] = data_source
    if api_key:
        st.session_state["api_key"] = api_key

    reload = st.button("🔄 Reload profile & reset chat")

    st.markdown("---")
    st.markdown("**How to use:**")
    st.markdown("1. Share your Google Sheet: **File → Share → Anyone with the link (Viewer)**")
    st.markdown("2. Paste the sheet URL above")
    st.markdown("3. Enter your Gemini API key")
    st.markdown("4. Use the **Career Chat** tab for Q&A")
    st.markdown("5. Use the **Mock Interview** tab to practise")


# ── Initialise session ────────────────────────────────────────────────────────
if "profile" not in st.session_state or reload:
    with st.spinner("Loading your profile..."):
        initialise_session(data_source, api_key)
    if reload:
        st.success("Profile reloaded!")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_chat, tab_interview = st.tabs(["💬 Job Application Assistant", "🎤 Mock Interview"])


# ── Tab 1: Career Chat ────────────────────────────────────────────────────────
with tab_chat:
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask an interview or selection criteria question..."):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = send_chat_message(prompt)
            st.markdown(answer)
        st.session_state.chat_messages.append({"role": "assistant", "content": answer})


# ── Tab 2: Mock Interview ─────────────────────────────────────────────────────
with tab_interview:

    # ── Job details form ──────────────────────────────────────────────────────
    with st.expander("📋 Job Details", expanded="interview_questions" not in st.session_state):
        col1, col2 = st.columns(2)
        with col1:
            job_title = st.text_input("Job Title", key="job_title",
                                      value=st.session_state.get("saved_job_title", ""))
        with col2:
            company = st.text_input("Company", key="company",
                                    value=st.session_state.get("saved_company", ""))
        jd = st.text_area("Job Description", height=180, key="jd",
                          value=st.session_state.get("saved_jd", ""),
                          placeholder="Paste the full job description here...")

        if st.button("🎯 Generate Interview Questions", type="primary"):
            if not job_title or not company or not jd:
                st.error("Please fill in Job Title, Company, and Job Description.")
            else:
                st.session_state["saved_job_title"] = job_title
                st.session_state["saved_company"] = company
                st.session_state["saved_jd"] = jd
                with st.spinner("Generating tailored questions..."):
                    questions = generate_interview_questions(
                        job_title, company, jd
                    )
                st.session_state.interview_questions = questions
                st.session_state.interview_current_q = 0
                st.session_state.interview_reviews = {}
                st.rerun()

    # ── Interview questions ───────────────────────────────────────────────────
    if "interview_questions" in st.session_state and st.session_state.interview_questions:
        questions  = st.session_state.interview_questions
        current_q  = st.session_state.get("interview_current_q", 0)
        job_title  = st.session_state.get("job_title", "")
        company    = st.session_state.get("company", "")
        jd         = st.session_state.get("jd", "")

        st.divider()

        # Progress
        st.progress((current_q + 1) / len(questions))
        st.subheader(f"Question {current_q + 1} of {len(questions)}")
        st.info(questions[current_q])

        # ── Answer section ────────────────────────────────────────────────────
        st.markdown("**Your Answer**")

        # answer_key doubles as the text area widget key so session state stays in sync
        answer_key   = f"textarea_{current_q}"
        audio_hash_key = f"audio_hash_{current_q}"

        # Audio input — unique key per question so it resets on navigation
        audio_value = None
        try:
            audio_value = st.audio_input(
                "🎤 Record your answer (click to start, click again to stop)",
                key=f"audio_{current_q}",
            )
        except AttributeError:
            st.caption("Audio recording not available in this Streamlit version.")

        # Transcribe only when new audio arrives (hash check prevents re-transcribing on every rerun)
        if audio_value is not None:
            current_hash = hash(audio_value.getvalue())
            if st.session_state.get(audio_hash_key) != current_hash:
                with st.spinner("Transcribing your answer — this may take a few seconds..."):
                    try:
                        transcription = transcribe_audio(audio_value.getvalue())
                        st.session_state[audio_hash_key] = current_hash
                        if transcription:
                            st.session_state[answer_key] = transcription
                        else:
                            st.warning("Could not detect speech — please type your answer below.")
                    except RuntimeError as e:
                        st.error(str(e))
                st.rerun()

        # Text area — keyed so setting st.session_state[answer_key] populates it on rerun
        answer = st.text_area(
            "Type or edit your answer here",
            height=150,
            key=answer_key,
        )

        # Review button
        col_review, col_clear = st.columns([3, 1])
        with col_review:
            review_btn = st.button("📊 Review My Answer", type="primary", disabled=not answer.strip())
        with col_clear:
            if st.button("🗑️ Clear"):
                st.session_state.pop(answer_key, None)
                st.session_state.pop(audio_hash_key, None)
                st.rerun()

        if review_btn and answer.strip():
            with st.spinner("Reviewing your answer..."):
                review = review_interview_answer(
                    questions[current_q], answer,
                    job_title, company, jd,
                    st.session_state.profile,
                )
            if "interview_reviews" not in st.session_state:
                st.session_state.interview_reviews = {}
            st.session_state.interview_reviews[current_q] = review

        # Show review
        if st.session_state.get("interview_reviews", {}).get(current_q):
            st.divider()
            st.markdown("### 📝 Feedback")
            st.markdown(st.session_state.interview_reviews[current_q])

        # ── Navigation ────────────────────────────────────────────────────────
        st.divider()
        nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])
        with nav_col1:
            if current_q > 0:
                if st.button("← Previous"):
                    st.session_state.interview_current_q -= 1
                    st.rerun()
        with nav_col3:
            if current_q < len(questions) - 1:
                if st.button("Next →"):
                    st.session_state.interview_current_q += 1
                    st.rerun()

        # Question overview in sidebar-style expander
        with st.expander("📋 All Questions"):
            for i, q in enumerate(questions):
                reviewed = i in st.session_state.get("interview_reviews", {})
                icon = "✅" if reviewed else "⬜"
                if st.button(f"{icon} Q{i+1}: {q[:60]}...", key=f"nav_{i}"):
                    st.session_state.interview_current_q = i
                    st.rerun()
