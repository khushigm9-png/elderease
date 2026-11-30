# ElderEase – Your Friendly AI Companion

ElderEase is a Streamlit chatbot that explains everyday questions in patient,
simple language. It uses Google's official `google-genai` SDK and Gemini for
chat replies and microphone transcription. English, Kannada, Hindi, Tamil,
Telugu, and Malayalam are supported.

## Project files

- `app.py` — Streamlit interface, Gemini requests, microphone transcription,
  browser speech playback, and accessibility controls.
- `test_gemini.py` — independent model-access and real-response check.
- `requirements.txt` — Python packages required by the app.
- `.streamlit/config.toml` — Streamlit theme colors.
- `.gitignore` — excludes local environments and secrets.
- `tests/test_chat.py` — tests the chat, Gemini request setup, diagnostics,
  model check, and voice transcription without making paid API calls.

## Requirements

- Python 3.11 or newer
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- A modern browser with microphone permission for voice input

The default model is `gemini-3.5-flash-lite`, listed as a stable model in
[Google's model documentation](https://ai.google.dev/gemini-api/docs/models).
The app and connection test explicitly use the documented `v1beta` Gemini
Developer API endpoints for model lookup and content generation.
The sidebar's **Test Gemini connection** button checks model access and sends
`Reply with HELLO.` to confirm that text generation works.

## Install and run on Windows

Open a PowerShell terminal in VS Code and run these commands:

```powershell
cd "C:\Users\Khushi G M\OneDrive\Desktop\elderease"
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a Gemini API key in Google AI Studio. If ElderEase is already running,
stop it in its terminal with **Ctrl+C**. In the same PowerShell window, enter
your key at the hidden prompt (the key is not echoed):

```powershell
$secureKey = Read-Host "Enter your Gemini API key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
```

Before starting the app, verify the key and model with the independent test:

```powershell
.\.venv\Scripts\python.exe test_gemini.py
```

It should confirm model availability and print Gemini's real response to
`Reply with HELLO.` If it fails, keep the key private and use the printed
status and safe diagnostic to troubleshoot.

Start the app:

```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.port 8502
```

Open [http://localhost:8502](http://localhost:8502). The key is available only
to programs started from this PowerShell window; enter it again in a new
terminal. Never put the key in `app.py`, a command you save, or a chat message.
The optional `GEMINI_MODEL` environment variable can override the default. For
example:

```powershell
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
```

## Features

- Simple, step-by-step answers with additional care around medical, financial,
  and legal topics.
- English, Kannada, Hindi, Tamil, Telugu, and Malayalam response choices.
- Microphone recording with Gemini audio transcription. The transcript appears
  in the editable question box; review it before sending.
- Browser read-aloud controls for Play, Replay, Pause, Stop, and speed.
  Available voices depend on the browser and operating system.
- Copy and regenerate controls for the latest AI answer.
- Optional automatic read-aloud after replies. Recording still requires the
  user to tap the microphone each time.
- Large and extra-large text, high contrast, suggested questions, chat history,
  and a new-conversation button.

The microphone and read-aloud features require browser support and permission.
Voice mode reads replies aloud; it does not keep the microphone open or listen
continuously. Each recording is started manually for privacy.
The assistant provides general educational information, not medical, financial,
or legal professional advice. Never enter passwords, PINs, one-time codes, or
full bank or card details.

## Run the tests

From the project directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use mocked Gemini responses. They do not require a key or make
network requests.

## Troubleshooting

- **`py` is not recognized:** install Python 3.11 or newer, then reopen the
  terminal.
- **The app says the key is not configured:** set `GEMINI_API_KEY` in the same
  PowerShell session that runs Streamlit.
- **HTTP 400:** read the safe Gemini diagnostic shown by ElderEase and check
  the model and request details. The model can be overridden with
  `GEMINI_MODEL`.
- **HTML HTTP 400:** this is not Gemini's usual structured API error, so it
  does not identify a prompt or model problem by itself. Verify the key is
  active and restricted to the Gemini API in AI Studio. If it still fails,
  check whether your network proxy or firewall is intercepting requests.
  Rerun `test_gemini.py` and use its safe status, content type, and diagnostic.
  Do not paste the key into chat or source code.
- **HTTP 401 or 403:** verify the key is active and has access to Gemini.
- **HTTP 404:** check whether the selected model is available to your account.
- **HTTP 429:** check Google AI Studio rate limits and usage quota.
- **Microphone does not record:** allow microphone permission for localhost and
  use a supported, up-to-date browser.
