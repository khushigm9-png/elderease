import html
import json
import logging
import os
import re

import httpx2
import streamlit as st
from google import genai
from google.genai import errors, types


LOGGER = logging.getLogger("elderease")
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_VERSION = "v1beta"
MAX_AUDIO_BYTES = 20 * 1024 * 1024

LANGUAGES = {
    "English": {"prompt": "English", "speech": "en-US"},
    "ಕನ್ನಡ": {"prompt": "Kannada", "speech": "kn-IN"},
    "हिन्दी": {"prompt": "Hindi", "speech": "hi-IN"},
    "தமிழ்": {"prompt": "Tamil", "speech": "ta-IN"},
    "తెలుగు": {"prompt": "Telugu", "speech": "te-IN"},
    "മലയാളം": {"prompt": "Malayalam", "speech": "ml-IN"},
}

SUGGESTED_QUESTIONS = [
    "Explain UPI payments to me.",
    "How do I use WhatsApp?",
    "Explain my bank statement.",
    "What is digital banking?",
    "How can I apply for a government pension?",
]

API_KEY_PATTERN = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")


def build_system_prompt(language: str) -> str:
    return f"""
You are ElderEase, a patient, warm, respectful companion for older adults.
Reply in {LANGUAGES[language]["prompt"]}. Use simple everyday words, short
sentences, and a calm, encouraging tone. Never make someone feel embarrassed
for asking a basic question. Explain difficult words with familiar examples.
For instructions, use numbered steps with one action per step. Keep answers
clear and easy to scan. End by asking if the explanation made sense and offer
to explain it more simply.

For medical, financial, and legal topics, give general educational information,
not personal professional advice. Do not guess about medicines, diagnoses,
laws, benefits, or financial outcomes. Recommend a qualified professional
when the answer depends on someone's situation. For urgent medical danger,
advise contacting local emergency services. Never ask for passwords, PINs,
one-time codes, or full bank or card details.
""".strip()


def build_gemini_contents(history: list[dict]) -> list[types.Content]:
    contents = []
    for item in history:
        role = item.get("role")
        if role in ("user", "assistant"):
            contents.append(
                types.Content(
                    role="user" if role == "user" else "model",
                    parts=[types.Part.from_text(text=item["content"])],
                )
            )
    return contents


def safe_error_detail(error: Exception, api_key: str) -> str:
    details = getattr(error, "details", None)
    detail = None
    if isinstance(details, dict):
        provider_error = details.get("error", details)
        if isinstance(provider_error, dict):
            detail = (
                provider_error.get("message")
                or provider_error.get("code")
                or provider_error.get("status")
                or json.dumps(provider_error, ensure_ascii=True)
            )
        elif isinstance(provider_error, str):
            detail = provider_error
    elif isinstance(details, str):
        detail = details
    if not detail:
        detail = getattr(error, "message", None)
    if not detail:
        detail = type(error).__name__

    detail = str(detail)
    if api_key:
        detail = detail.replace(api_key, "[redacted]")
    detail = API_KEY_PATTERN.sub("[redacted API key]", detail)
    return detail[:500]


def gemini_error_advice(status: int, detail: str) -> str:
    lowered_detail = detail.lower()
    if status == 400 and ("<html" in lowered_detail or "html error 400" in lowered_detail):
        return (
            "Gemini returned an HTML 400 instead of its normal API error details. "
            "Check the Google AI Studio key and any network proxy or firewall; "
            "the HTML response does not identify a prompt error."
        )
    if status == 400 and any(
        marker in lowered_detail
        for marker in ("api_key_invalid", "api key not valid", "invalid api key")
    ):
        return "Gemini rejected the API key. Create or replace GEMINI_API_KEY in Google AI Studio."
    messages = {
        400: "Gemini rejected the request. Check the model and request details.",
        401: "Gemini rejected the API key. Verify GEMINI_API_KEY.",
        403: "Gemini denied access. Check the API key, project, and API access.",
        404: "Gemini could not find this model. Check GEMINI_MODEL.",
        429: "Gemini rate limit or quota reached. Check your Google AI Studio usage and quota.",
        500: "Gemini had a server error. Please try again later.",
        502: "Gemini is temporarily unavailable. Please try again shortly.",
        503: "Gemini is temporarily unavailable. Please try again shortly.",
    }
    return messages.get(
        status,
        f"Gemini returned HTTP {status}. Check the diagnostic and Google AI Studio settings.",
    )


def show_gemini_error(error: errors.APIError, api_key: str) -> None:
    status = error.code
    detail = safe_error_detail(error, api_key)
    advice = gemini_error_advice(status, detail)
    LOGGER.warning(
        "Gemini request failed: HTTP %s (%s): %s",
        status,
        type(error).__name__,
        detail,
    )
    st.error(f"{advice} (HTTP {status})")
    if detail:
        st.caption(f"Gemini diagnostic: {detail}")


def create_gemini_client(api_key: str):
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version=GEMINI_API_VERSION),
    )


def verify_gemini_connection(api_key: str, model: str) -> str:
    client = create_gemini_client(api_key)
    try:
        client.models.get(model=model)
        response = client.models.generate_content(
            model=model,
            contents="Reply with HELLO.",
            config=types.GenerateContentConfig(max_output_tokens=16),
        )
    finally:
        client.close()
    answer = (response.text or "").strip()
    if not answer:
        raise ValueError("Gemini returned no text for the connection test.")
    return answer


def generate_answer(
    history: list[dict],
    language: str,
    api_key: str,
    model: str,
) -> str:
    client = create_gemini_client(api_key)
    try:
        response = client.models.generate_content(
            model=model,
            contents=build_gemini_contents(history),
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(language),
                max_output_tokens=1024,
            ),
        )
    finally:
        client.close()
    answer = response.text
    if not answer:
        raise ValueError(
            "Gemini returned no text. It may have blocked the request; "
            "please rephrase the question and try again."
        )
    return answer.strip()


def transcribe_recording(
    audio_file,
    language: str,
    api_key: str,
    model: str,
) -> str:
    audio_bytes = audio_file.getvalue()
    if not audio_bytes:
        raise ValueError("The recording is empty. Please record your question again.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("This recording is too large. Please record a shorter question.")

    mime_type = audio_file.type or "audio/wav"
    audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
    client = create_gemini_client(api_key)
    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_text(
                    text=(
                        f"Transcribe the spoken words in {LANGUAGES[language]['prompt']}. "
                        "Return only the transcription in that language. Do not translate "
                        "or add any explanation."
                    )
                ),
                audio_part,
            ],
            config=types.GenerateContentConfig(max_output_tokens=1024),
        )
    finally:
        client.close()
    transcript = (response.text or "").strip()
    if not transcript:
        raise ValueError(
            "Gemini could not transcribe any words. Check microphone permission "
            "and try recording again."
        )
    return transcript


def render_speech_controls(
    text: str,
    language: str,
    key: str,
    speed: float,
    autoplay: bool,
) -> None:
    safe_text = (
        json.dumps(text, ensure_ascii=True)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    safe_language = html.escape(LANGUAGES[language]["speech"], quote=True)
    safe_key = html.escape(key, quote=True)
    st.html(
        f"""
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;
          font-family:Arial,sans-serif">
          <button id="{safe_key}-play" type="button" aria-label="Play answer"
            style="min-height:44px;padding:7px 12px;border:1px solid #b5cfc4;
            border-radius:12px;background:#e8f2ed;color:#173f36;font-size:15px;
            font-weight:600;cursor:pointer">▶ Play</button>
          <button id="{safe_key}-copy" type="button" aria-label="Copy answer"
            style="min-height:44px;padding:7px 12px;border:1px solid #b5cfc4;
            border-radius:12px;background:#fff;color:#173f36;font-size:15px;
            cursor:pointer">Copy</button>
          <button id="{safe_key}-replay" type="button" aria-label="Replay answer"
            style="min-height:44px;padding:7px 12px;border:1px solid #b5cfc4;
            border-radius:12px;background:#fff;color:#173f36;font-size:15px;
            cursor:pointer">↻ Replay</button>
          <button id="{safe_key}-pause" type="button" aria-label="Pause answer"
            style="min-height:44px;padding:7px 12px;border:1px solid #b5cfc4;
            border-radius:12px;background:#fff;color:#173f36;font-size:15px;
            cursor:pointer">⏸ Pause</button>
          <button id="{safe_key}-stop" type="button" aria-label="Stop reading"
            style="min-height:44px;padding:7px 12px;border:1px solid #b5cfc4;
            border-radius:12px;background:#fff;color:#173f36;font-size:15px;
            cursor:pointer">⏹ Stop</button>
          <label for="{safe_key}-speed" style="color:#244b42;font-size:14px">
            Speed
          </label>
          <input id="{safe_key}-speed" type="range" min="0.6" max="1.4"
            step="0.1" value="{speed}" aria-label="Speech speed"
            style="width:110px;min-height:32px">
        </div>
        <script>
          (() => {{
            const text = {safe_text};
            const play = document.getElementById("{safe_key}-play");
            const copy = document.getElementById("{safe_key}-copy");
            const replay = document.getElementById("{safe_key}-replay");
            const pause = document.getElementById("{safe_key}-pause");
            const stop = document.getElementById("{safe_key}-stop");
            const speed = document.getElementById("{safe_key}-speed");
            let utterance = null;

            function startSpeaking() {{
              if (!("speechSynthesis" in window)) {{
                play.textContent = "Speech is unavailable in this browser";
                return;
              }}
              window.speechSynthesis.cancel();
              utterance = new SpeechSynthesisUtterance(text);
              utterance.lang = "{safe_language}";
              utterance.rate = Number(speed.value);
              window.speechSynthesis.speak(utterance);
            }}

            play.addEventListener("click", () => {{
              if (window.speechSynthesis.paused && utterance) {{
                window.speechSynthesis.resume();
              }} else {{
                startSpeaking();
              }}
            }});
            replay.addEventListener("click", startSpeaking);
            copy.addEventListener("click", async () => {{
              try {{
                if (navigator.clipboard && window.isSecureContext) {{
                  await navigator.clipboard.writeText(text);
                }} else {{
                  const field = document.createElement("textarea");
                  field.value = text;
                  field.style.position = "fixed";
                  field.style.opacity = "0";
                  document.body.appendChild(field);
                  field.select();
                  const copied = document.execCommand("copy");
                  field.remove();
                  if (!copied) throw new Error("Clipboard access is unavailable");
                }}
                copy.textContent = "Copied";
                window.setTimeout(() => copy.textContent = "Copy", 1600);
              }} catch (_) {{
                copy.textContent = "Copy unavailable";
              }}
            }});
            pause.addEventListener("click", () => window.speechSynthesis.pause());
            stop.addEventListener("click", () => {{
              window.speechSynthesis.cancel();
              utterance = null;
            }});
            speed.addEventListener("input", () => {{
              if (utterance) utterance.rate = Number(speed.value);
            }});
            if ({str(autoplay).lower()}) startSpeaking();
          }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.question_draft = ""


st.set_page_config(
    page_title="ElderEase | Your Friendly AI Companion",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="expanded",
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_transcript" in st.session_state:
    st.session_state.question_draft = st.session_state.pop("pending_transcript")
if "clear_question_on_next_run" in st.session_state:
    st.session_state.question_draft = ""
    del st.session_state["clear_question_on_next_run"]


api_key = os.environ.get("GEMINI_API_KEY", "").strip()

try:
    api_key = st.secrets.get("GEMINI_API_KEY", api_key).strip()
except Exception:
    pass
model = os.environ.get("GEMINI_MODEL", DEFAULT_CHAT_MODEL).strip()
font_sizes = {
    "Comfortable": "19px",
    "Large": "22px",
    "Extra large": "26px",
}

with st.sidebar:
    st.header("Your preferences")
    st.caption("Make ElderEase comfortable for you.")
    selected_language = st.selectbox(
        "Choose a language",
        list(LANGUAGES),
        key="selected_language",
    )
    font_size = st.select_slider(
        "Text size",
        options=list(font_sizes),
        value="Large",
        key="font_size",
    )
    high_contrast = st.checkbox("High contrast", key="high_contrast")
    voice_mode = st.checkbox(
        "Read answers aloud automatically",
        help="For privacy, microphone recording always starts when you tap Record.",
        key="voice_mode",
    )
    speech_speed = st.slider(
        "Speech speed",
        min_value=0.6,
        max_value=1.4,
        value=0.9,
        step=0.1,
        key="speech_speed",
    )
    st.button(
        "Start a new conversation",
        on_click=clear_chat,
        use_container_width=True,
    )
    st.caption(
        "Microphone recording is manual. Replies can be read aloud automatically."
    )
    st.divider()
    st.caption(f"Gemini API key: {'configured' if api_key else 'not configured'}")
    if api_key and not api_key.startswith("AIza"):
        st.warning(
            "Gemini API keys from Google AI Studio usually begin with AIza. "
            "Check that you entered a Google Gemini API key."
        )
    st.caption(f"Chat model: {model or 'GEMINI_MODEL is empty'}")
    if st.button("Test Gemini connection", use_container_width=True):
        if not api_key:
            st.error("Set GEMINI_API_KEY in this terminal, then restart ElderEase.")
        elif not model:
            st.error("GEMINI_MODEL is empty.")
        else:
            with st.spinner("Checking Gemini key and model access…"):
                try:
                    test_reply = verify_gemini_connection(api_key, model)
                except errors.APIError as error:
                    show_gemini_error(error, api_key)
                except httpx2.RequestError as error:
                    LOGGER.warning(
                        "Gemini connection failed (%s)", type(error).__name__
                    )
                    st.error(
                        "Could not connect to Gemini. Check your internet connection and try again."
                    )
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.success(
                        f"Gemini is connected. Test reply: {test_reply}"
                    )
    with st.expander("Chat history", expanded=False):
        past_questions = [
            item["content"]
            for item in st.session_state.messages
            if item.get("role") == "user"
        ]
        if past_questions:
            for number, question in enumerate(reversed(past_questions), start=1):
                st.text(f"{number}. {question}")
        else:
            st.caption("Your questions will appear here.")

background = "#ffffff" if high_contrast else "#f6f5ef"
surface = "#ffffff" if high_contrast else "#fffefa"
text_color = "#111111" if high_contrast else "#2b3935"
heading_color = "#073f38" if high_contrast else "#21483f"
accent_color = "#00566b" if high_contrast else "#477b72"
border_color = "#333333" if high_contrast else "#e3e8df"
sidebar_background = "#ffffff" if high_contrast else "#edf2ec"
soft_accent = "#eeeeee" if high_contrast else "#e7f0e9"
shadow = "none" if high_contrast else "0 14px 36px rgba(37, 67, 55, 0.08)"
page_background = (
    background
    if high_contrast
    else "radial-gradient(ellipse at 50% 0%, #e8f0e8 0%, transparent 42%), "
    "linear-gradient(180deg, #f8f7f1 0%, #f3f5ef 100%)"
)
font_size_css = font_sizes[font_size]

st.markdown(
    f"""
    <style>
      :root {{
        --ee-font-size: {font_size_css};
        --ee-bg: {background};
        --ee-surface: {surface};
        --ee-text: {text_color};
        --ee-heading: {heading_color};
        --ee-accent: {accent_color};
        --ee-border: {border_color};
        --ee-sidebar: {sidebar_background};
        --ee-soft: {soft_accent};
        --ee-shadow: {shadow};
        --ee-page-background: {page_background};
      }}
      html, body, .stApp {{
        font-family: "Aptos", "Segoe UI", Arial, sans-serif;
        color: var(--ee-text);
      }}
      button, input, textarea {{ font-family: inherit; }}
      .stApp, [data-testid="stAppViewContainer"] {{
        background: var(--ee-page-background);
        color: var(--ee-text);
      }}
      [data-testid="stHeader"] {{ background: transparent; }}
      .block-container {{
        max-width: 1040px;
        padding: 2.25rem 1.5rem 4rem;
      }}
      p, label, input, textarea, button, [data-testid="stChatMessage"] {{
        font-size: var(--ee-font-size);
      }}
      .stMarkdown p {{
        font-size: var(--ee-font-size);
      }}
      h1, h2, h3 {{ color: var(--ee-heading); }}
      h1 {{ margin: 0; }}
      h2 {{ letter-spacing: -0.02em; }}
      h3 {{ letter-spacing: -0.01em; }}
      p, label {{ line-height: 1.65; }}
      .ee-brand {{
        display: flex; align-items: center; gap: 16px;
        margin: 0 0 18px; padding: 0 0 18px;
        border-bottom: 1px solid var(--ee-border);
      }}
      .ee-brand-mark {{
        display: grid; place-items: center; flex: 0 0 58px; height: 58px;
        border: 1px solid var(--ee-border); border-radius: 20px;
        background: var(--ee-surface); font-size: 32px;
        box-shadow: var(--ee-shadow);
      }}
      .ee-brand-copy {{ min-width: 0; }}
      .ee-eyebrow {{
        color: var(--ee-accent); font-size: 0.78rem; font-weight: 750;
        letter-spacing: 0.12em; text-transform: uppercase;
      }}
      .ee-brand h1 {{
        color: var(--ee-heading); font-size: 2.65rem !important;
        letter-spacing: -0.045em; line-height: 1.08; margin-top: 3px;
      }}
      .ee-brand-badge {{
        margin-left: auto; padding: 8px 13px;
        border: 1px solid var(--ee-border); border-radius: 999px;
        background: var(--ee-surface); color: var(--ee-heading);
        font-size: 0.9rem; font-weight: 650; white-space: nowrap;
      }}
      .stMarkdown p.ee-tagline {{
        margin: 0; color: var(--ee-heading);
        font-size: calc(var(--ee-font-size) + 4px);
        font-weight: 720; letter-spacing: -0.035em; line-height: 1.25;
      }}
      .stMarkdown p.ee-tagline span {{ color: var(--ee-accent); }}
      .stMarkdown p.ee-subtitle {{
        max-width: 720px; margin: 8px 0 0; color: var(--ee-text);
        font-size: var(--ee-font-size); line-height: 1.65;
      }}
      .ee-welcome {{
        display: flex; align-items: flex-start; gap: 16px;
        position: relative; overflow: hidden;
        background: var(--ee-surface); border: 1px solid var(--ee-border);
        border-radius: 22px; padding: 22px 24px; margin: 26px 0 24px;
        color: var(--ee-text); line-height: 1.6; box-shadow: var(--ee-shadow);
      }}
      .ee-welcome::after {{
        content: ""; position: absolute; width: 140px; height: 140px;
        right: -54px; top: -65px; border-radius: 50%;
        background: var(--ee-soft); opacity: 0.85;
      }}
      .ee-welcome-symbol {{
        display: grid; place-items: center; flex: 0 0 48px; height: 48px;
        border-radius: 16px; background: var(--ee-soft);
        color: var(--ee-heading); font-size: 25px;
      }}
      .ee-welcome-copy {{ position: relative; z-index: 1; }}
      .ee-welcome-copy strong {{
        display: block; margin: 3px 0 2px; color: var(--ee-heading);
        font-size: 1.22em;
      }}
      .stMarkdown .ee-welcome-copy p {{
        margin: 0; font-size: var(--ee-font-size);
      }}
      [data-testid="stSubheader"] {{
        color: var(--ee-heading); letter-spacing: -0.025em;
      }}
      [data-testid="stChatMessage"] {{
        background: var(--ee-surface); border: 1px solid var(--ee-border);
        border-radius: 20px; padding: 17px 19px; line-height: 1.7;
        box-shadow: 0 5px 18px rgba(37, 67, 55, 0.045);
        margin-bottom: 12px;
      }}
      [data-testid="stChatMessage"] p {{ line-height: 1.75; }}
      [data-testid="stForm"] {{
        padding: 10px; border: 1px solid var(--ee-border);
        border-radius: 22px; background: var(--ee-surface);
        box-shadow: var(--ee-shadow);
      }}
      [data-testid="stTextInput"] input {{
        min-height: 60px; border-radius: 15px; border-color: var(--ee-border);
        background: var(--ee-surface); font-size: var(--ee-font-size);
      }}
      [data-testid="stTextInput"] input:focus {{
        border-color: var(--ee-accent);
        box-shadow: 0 0 0 3px rgba(71, 123, 114, 0.18);
      }}
      [data-testid="stAudioInput"] {{
        padding: 10px 12px; border: 1px solid var(--ee-border);
        border-radius: 20px; background: var(--ee-soft);
      }}
      [data-testid="stAudioInput"] button {{
        min-height: 50px; min-width: 50px; border-radius: 15px;
      }}
      .stButton > button, [data-testid="stFormSubmitButton"] button {{
        min-height: 52px; border-radius: 16px; border: 1px solid var(--ee-border);
        color: var(--ee-heading); background: var(--ee-surface);
        white-space: normal; font-weight: 650;
        box-shadow: 0 4px 12px rgba(37, 67, 55, 0.045);
        transition: border-color 140ms ease, background 140ms ease,
          box-shadow 140ms ease, transform 140ms ease;
      }}
      .stButton > button p, [data-testid="stFormSubmitButton"] button p {{
        font-size: var(--ee-font-size);
      }}
      [data-testid="stFormSubmitButton"] button {{
        min-height: 60px; color: #ffffff; background: var(--ee-accent);
        border-color: var(--ee-accent);
      }}
      .stButton > button:hover {{
        border-color: var(--ee-accent); color: var(--ee-heading);
        box-shadow: 0 8px 18px rgba(37, 67, 55, 0.10);
        transform: translateY(-1px);
      }}
      [data-testid="stFormSubmitButton"] button:hover {{
        color: #ffffff; background: var(--ee-heading); border-color: var(--ee-heading);
      }}
      button:focus-visible, input:focus-visible {{
        outline: 3px solid var(--ee-accent); outline-offset: 3px;
      }}
      [data-testid="stSidebar"] {{
        background: var(--ee-sidebar); border-right: 1px solid var(--ee-border);
      }}
      [data-testid="stSidebar"] h2 {{
        margin-bottom: 0.15rem; font-size: 1.45rem;
      }}
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
        color: var(--ee-text); opacity: 0.82;
        font-size: calc(var(--ee-font-size) * 0.82);
      }}
      [data-testid="stExpander"] {{
        border-color: var(--ee-border); border-radius: 16px;
        background: var(--ee-surface);
      }}
      @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{ scroll-behavior: auto !important; transition: none !important; }}
      }}
      @media (max-width: 600px) {{
        .block-container {{ padding: 1.2rem 0.8rem 2.5rem; }}
        .ee-brand {{ gap: 12px; }}
        .ee-brand-mark {{ flex-basis: 48px; height: 48px; border-radius: 16px; font-size: 27px; }}
        .ee-brand h1 {{ font-size: 2.05rem !important; }}
        .ee-brand-badge {{ display: none; }}
        .stMarkdown p.ee-tagline {{ font-size: calc(var(--ee-font-size) + 2px); }}
        .ee-welcome {{ gap: 12px; padding: 18px 16px; }}
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="ee-brand">'
    '<div class="ee-brand-mark" aria-hidden="true">🌿</div>'
    '<div class="ee-brand-copy"><div class="ee-eyebrow">A calmer way to figure things out</div>'
    '<h1>ElderEase</h1></div>'
    '<div class="ee-brand-badge">Here to help</div></div>'
    '<p class="ee-tagline">Making the Complicated <span>Simple.</span></p>'
    '<p class="ee-subtitle">Your friendly assistant, always ready to explain '
    'things in a way you understand.</p>',
    unsafe_allow_html=True,
)

if not api_key:
    st.info(
        "Add your Google Gemini key as the GEMINI_API_KEY environment variable to "
        "start chatting. The key is never shown in the app."
    )
if not model:
    st.error("GEMINI_MODEL is empty. Set it to a model available in Google AI Studio.")

if not st.session_state.messages:
    st.markdown(
        '<div class="ee-welcome"><div class="ee-welcome-symbol" aria-hidden="true">☀</div>'
        '<div class="ee-welcome-copy"><div class="ee-eyebrow">Welcome</div>'
        '<strong>Hello! How can I help you today?</strong>'
        '<p>Ask me anything. I’ll explain it in simple words. No question is too basic.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.subheader("A few ideas to get started")
    st.caption("Choose a question below, or type your own.")
    suggestion_columns = st.columns(2)
    for index, question in enumerate(SUGGESTED_QUESTIONS):
        if suggestion_columns[index % 2].button(
            question,
            key=f"suggestion_{index}",
            use_container_width=True,
        ):
            st.session_state.question_draft = question
            st.rerun()

regenerate_requested = False
for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            autoplay = st.session_state.get("autoplay_message_index") == index
            render_speech_controls(
                message["content"],
                message.get("language", selected_language),
                f"speech_{index}",
                speech_speed,
                autoplay,
            )
            if autoplay:
                st.session_state.autoplay_message_index = None
            if index == len(st.session_state.messages) - 1:
                regenerate_requested = st.button(
                    "Regenerate this answer",
                    key=f"regenerate_{index}",
                )

st.caption(
    "For your safety, never share a password, PIN, one-time code, or full bank "
    "or card number here."
)

audio_column, question_column = st.columns([1.35, 5], vertical_alignment="bottom")
with audio_column:
    audio_file = st.audio_input(
        "🎙 Record",
        key="voice_recording",
        help="Tap to record a question. Your browser may ask permission to use the microphone.",
    )
with question_column:
    with st.form("chat_form", clear_on_submit=False):
        input_column, send_column = st.columns([6, 1.2], vertical_alignment="bottom")
        with input_column:
            typed_prompt = st.text_input(
                "Your question",
                placeholder="Type your question here...",
                key="question_draft",
                label_visibility="collapsed",
            )
        with send_column:
            submitted = st.form_submit_button(
                "Send",
                type="primary",
                use_container_width=True,
            )

if audio_file is not None:
    st.caption("Recording ready. Transcribe it to editable text before sending.")
    if st.button(
        "Convert recording to editable text",
        key="transcribe_recording",
        disabled=not api_key,
    ):
        with st.spinner("Gemini is transcribing your recording…"):
            try:
                transcript = transcribe_recording(
                    audio_file,
                    selected_language,
                    api_key,
                    model,
                )
            except errors.APIError as error:
                show_gemini_error(error, api_key)
            except httpx2.RequestError as error:
                LOGGER.warning("Gemini connection failed (%s)", type(error).__name__)
                st.error(
                    "Could not connect to Gemini. Check your internet connection and try again."
                )
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.pending_transcript = transcript
                st.rerun()

if regenerate_requested:
    if not api_key:
        st.error("Regenerating answers requires GEMINI_API_KEY to be configured.")
    elif not model:
        st.error("Set GEMINI_MODEL to a supported model before regenerating.")
    elif len(st.session_state.messages) < 2:
        st.warning("There is no complete answer to regenerate yet.")
    else:
        history_before_answer = st.session_state.messages[:-1]
        with st.spinner("Preparing another helpful explanation…"):
            try:
                reply = generate_answer(
                    history_before_answer,
                    selected_language,
                    api_key,
                    model,
                )
            except errors.APIError as error:
                show_gemini_error(error, api_key)
            except httpx2.RequestError as error:
                LOGGER.warning("Gemini connection failed (%s)", type(error).__name__)
                st.error(
                    "Could not connect to Gemini. Check your internet connection and try again."
                )
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.messages[-1]["content"] = reply
                st.session_state.messages[-1]["language"] = selected_language
                st.session_state.autoplay_message_index = len(
                    st.session_state.messages
                ) - 1 if voice_mode else None
                st.rerun()

if submitted:
    prompt = typed_prompt.strip()
    if not prompt:
        st.warning("Please type or dictate a question first.")
    elif not api_key:
        st.error("Chat is unavailable until GEMINI_API_KEY is configured.")
    elif not model:
        st.error("Set GEMINI_MODEL to a supported Gemini model before sending a question.")
    else:
        if (
            not st.session_state.messages
            or st.session_state.messages[-1].get("role") != "user"
            or st.session_state.messages[-1].get("content") != prompt
        ):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
        with st.spinner("Taking a moment to prepare a helpful explanation…"):
            try:
                reply = generate_answer(
                    st.session_state.messages,
                    selected_language,
                    api_key,
                    model,
                )
            except errors.APIError as error:
                show_gemini_error(error, api_key)
            except httpx2.RequestError as error:
                LOGGER.warning("Gemini connection failed (%s)", type(error).__name__)
                st.error(
                    "Could not connect to Gemini. Check your internet connection and try again."
                )
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": reply,
                        "language": selected_language,
                    }
                )
                st.session_state.clear_question_on_next_run = True
                st.session_state.autoplay_message_index = (
                    len(st.session_state.messages) - 1 if voice_mode else None
                )
                st.rerun()
