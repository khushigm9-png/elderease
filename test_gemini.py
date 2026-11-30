import json
import os
import re
import sys

import httpx2
from google import genai
from google.genai import types


DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_VERSION = "v1beta"
API_KEY_PATTERN = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")


def safe_diagnostic(error: Exception, api_key: str) -> str:
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        error_details = details.get("error", details)
        if isinstance(error_details, dict):
            diagnostic = (
                error_details.get("message")
                or error_details.get("status")
                or json.dumps(error_details, ensure_ascii=True)
            )
        else:
            diagnostic = str(error_details)
    elif details:
        diagnostic = str(details)
    else:
        diagnostic = getattr(error, "message", None) or str(error)

    diagnostic = str(diagnostic)
    if api_key:
        diagnostic = diagnostic.replace(api_key, "[redacted]")
    diagnostic = API_KEY_PATTERN.sub("[redacted API key]", diagnostic)
    diagnostic = re.sub(
        r"(?i)((?:api[_-]?key|key)\s*[=:]\s*)[^\s&\"',]+",
        r"\1[redacted]",
        diagnostic,
    )
    return diagnostic[:1500]


def error_category(status: object) -> str:
    categories = {
        400: "Bad request",
        401: "Invalid or unauthenticated API key",
        403: "Access or API permission denied",
        404: "Model or endpoint not found",
        429: "Rate limit or quota exceeded",
        500: "Gemini server error",
        502: "Gemini gateway error",
        503: "Gemini temporarily unavailable",
    }
    if isinstance(status, int):
        return categories.get(status, "Gemini API error")
    return "Network or SDK error"


def report_error(stage: str, error: Exception, api_key: str) -> None:
    status = getattr(error, "code", None)
    response = getattr(error, "response", None)
    if status is None:
        status = getattr(response, "status_code", None)
    print(f"{stage} failed.")
    print(f"Error category: {error_category(status)}")
    print(f"HTTP status: {status if status is not None else 'unavailable'}")
    print(f"Error type: {type(error).__name__}")
    request = getattr(response, "request", None)
    request_url = getattr(request, "url", None)
    if request_url:
        print(f"Request endpoint: {str(request_url).split('?', 1)[0]}")
    request_headers = getattr(request, "headers", {})
    auth_headers = [
        header
        for header in ("x-goog-api-key", "authorization")
        if header in request_headers
    ]
    print(
        "Authentication header sent: "
        + (", ".join(auth_headers) if auth_headers else "no")
    )
    response_headers = getattr(response, "headers", {})
    for header in ("content-type", "server", "via", "x-goog-request-id"):
        value = response_headers.get(header)
        if value:
            print(f"Response {header}: {safe_diagnostic(str(value), api_key)}")
    print(f"Safe diagnostic: {safe_diagnostic(error, api_key)}")
    if isinstance(error, httpx2.RequestError):
        print("Check your internet connection, firewall, or proxy settings.")


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(
            "GEMINI_API_KEY is not set. Set it in this PowerShell session, "
            "then run this test again."
        )
        return 2

    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip()
    if not model:
        print("GEMINI_MODEL is empty. Set it to a supported Gemini model.")
        return 2

    print(f"Testing Google Gen AI SDK with model: {model}")
    print(f"Gemini API version: {API_VERSION}")

    client = None
    try:
        try:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(api_version=API_VERSION),
            )
        except Exception as error:
            report_error("Gemini client creation", error, api_key)
            return 1

        model_lookup_failed = False
        try:
            client.models.get(model=model)
        except Exception as error:
            report_error("Model availability check", error, api_key)
            model_lookup_failed = True
        else:
            print("Model availability check: passed.")

        try:
            response = client.models.generate_content(
                model=model,
                contents="Reply with HELLO.",
                config=types.GenerateContentConfig(max_output_tokens=16),
            )
        except Exception as error:
            report_error("Generate content test question", error, api_key)
            return 1

        answer = (response.text or "").strip()
        if not answer:
            print("Gemini returned no text for the test question.")
            return 1

        if model_lookup_failed:
            print("Model verified by successful content generation.")
        print("Test question: Reply with HELLO.")
        print(f"Gemini response: {answer}")
        return 0
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
