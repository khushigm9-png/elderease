import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx2
from google.genai import errors, types
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
TEST_API_KEY = "test-api-key-for-redaction"


class ChatInteractionTests(unittest.TestCase):
    def test_chat_input_stays_enabled_without_an_api_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            app = AppTest.from_file(str(APP_PATH)).run()

            app.text_input[0].set_value("Explain UPI payments")
            app.form_submit_button[0].click().run()

        self.assertTrue(any("GEMINI_API_KEY" in error.value for error in app.error))
        self.assertEqual(app.text_input[0].value, "Explain UPI payments")
        self.assertFalse(app.text_input[0].disabled)

    def test_chat_uses_gemini_and_keeps_conversation_history(self):
        first_answer = "UPI lets you send money using a phone."
        second_answer = "A bank account is where your money is kept."
        fake_client = Mock()
        fake_client.models.generate_content.side_effect = [
            SimpleNamespace(text=first_answer),
            SimpleNamespace(text=second_answer),
        ]

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": TEST_API_KEY, "GEMINI_MODEL": "test-model"},
        ):
            with patch("google.genai.Client", return_value=fake_client) as constructor:
                app = AppTest.from_file(str(APP_PATH)).run()
                app.text_input[0].set_value("What is UPI?")
                app.form_submit_button[0].click().run()
                app.text_input[0].set_value("What is a bank account?")
                app.form_submit_button[0].click().run()

        constructor.assert_called_with(
            api_key=TEST_API_KEY,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        self.assertEqual(fake_client.models.generate_content.call_count, 2)
        second_request = fake_client.models.generate_content.call_args_list[1].kwargs
        self.assertEqual(second_request["model"], "test-model")
        self.assertEqual(
            [content.role for content in second_request["contents"]],
            ["user", "model", "user"],
        )
        self.assertEqual(
            [
                content.parts[0].text
                for content in second_request["contents"]
            ],
            [
                "What is UPI?",
                first_answer,
                "What is a bank account?",
            ],
        )
        self.assertIn("patient", second_request["config"].system_instruction)
        self.assertTrue(any(element.value == first_answer for element in app.markdown))
        self.assertTrue(any(element.value == second_answer for element in app.markdown))
        self.assertIn("speechSynthesis", app.html[0].value)
        self.assertIn("aria-label=\"Copy answer\"", app.html[0].value)
        self.assertIn("navigator.clipboard.writeText(text)", app.html[0].value)
        self.assertIn("aria-label=\"Replay answer\"", app.html[0].value)
        self.assertIn("aria-label=\"Pause answer\"", app.html[0].value)
        self.assertIn("aria-label=\"Stop reading\"", app.html[0].value)

    def test_api_error_detail_is_visible_but_the_key_is_redacted(self):
        api_error = errors.APIError(
            400,
            {
                "error": {
                    "message": f"Invalid request: {TEST_API_KEY}",
                    "status": "INVALID_ARGUMENT",
                }
            },
        )
        fake_client = Mock()
        fake_client.models.generate_content.side_effect = api_error

        with patch.dict(os.environ, {"GEMINI_API_KEY": TEST_API_KEY}):
            with patch("google.genai.Client", return_value=fake_client):
                app = AppTest.from_file(str(APP_PATH)).run()
                app.text_input[0].set_value("What is UPI?")
                app.form_submit_button[0].click().run()

        displayed_errors = [element.value for element in app.error]
        displayed_diagnostics = [element.value for element in app.caption]
        output = " ".join(displayed_errors + displayed_diagnostics)
        self.assertIn("HTTP 400", output)
        self.assertIn("[redacted]", output)
        self.assertNotIn(TEST_API_KEY, output)

    def test_gemini_errors_are_explained_by_status(self):
        cases = [
            (400, "Invalid request", "request details"),
            (400, "API_KEY_INVALID", "API key"),
            (400, "<html><title>Error 400</title></html>", "HTML 400"),
            (401, "Unauthorized", "API key"),
            (403, "Forbidden", "access"),
            (404, "Not found", "model"),
            (429, "Quota exceeded", "quota"),
            (500, "Server error", "server error"),
        ]
        for status, detail, expected in cases:
            with self.subTest(status=status, detail=detail):
                api_error = errors.APIError(
                    status,
                    {"error": {"message": detail, "status": detail}},
                )
                fake_client = Mock()
                fake_client.models.generate_content.side_effect = api_error
                with patch.dict(os.environ, {"GEMINI_API_KEY": TEST_API_KEY}):
                    with patch("google.genai.Client", return_value=fake_client):
                        app = AppTest.from_file(str(APP_PATH)).run()
                        app.text_input[0].set_value("test")
                        app.form_submit_button[0].click().run()
                output = " ".join(error.value for error in app.error)
                self.assertIn(expected.lower(), output.lower())

    def test_language_and_accessibility_preferences_are_selectable(self):
        app = AppTest.from_file(str(APP_PATH)).run()

        app.selectbox[0].set_value("ಕನ್ನಡ").run()
        app.select_slider[0].set_value("Extra large").run()
        app.checkbox[0].set_value(True).run()

        self.assertEqual(app.session_state["selected_language"], "ಕನ್ನಡ")
        self.assertEqual(app.session_state["font_size"], "Extra large")
        self.assertTrue(app.session_state["high_contrast"])

    def test_network_failure_shows_actionable_error_without_crashing(self):
        fake_client = Mock()
        fake_client.models.generate_content.side_effect = httpx2.ConnectError(
            "connection unavailable"
        )

        with patch.dict(os.environ, {"GEMINI_API_KEY": TEST_API_KEY}):
            with patch("google.genai.Client", return_value=fake_client):
                app = AppTest.from_file(str(APP_PATH)).run()
                app.text_input[0].set_value("test")
                app.form_submit_button[0].click().run()

        output = " ".join(error.value for error in app.error)
        self.assertIn("internet connection", output)
        self.assertTrue(app.exception == [])

    def test_voice_recording_is_transcribed_by_gemini_to_editable_text(self):
        recording = Mock()
        recording.getvalue.return_value = b"sample audio"
        recording.type = "audio/wav"
        fake_client = Mock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            text="How do I pay with UPI?"
        )

        with patch.dict(os.environ, {"GEMINI_API_KEY": TEST_API_KEY}):
            with patch("streamlit.audio_input", return_value=recording):
                with patch("google.genai.Client", return_value=fake_client):
                    app = AppTest.from_file(str(APP_PATH)).run()
                    transcribe_button = next(
                        button
                        for button in app.button
                        if button.label == "Convert recording to editable text"
                    )
                    transcribe_button.click().run()

        self.assertEqual(app.text_input[0].value, "How do I pay with UPI?")
        request = fake_client.models.generate_content.call_args.kwargs
        self.assertEqual(request["model"], "gemini-3.5-flash-lite")
        self.assertEqual(request["contents"][1].inline_data.data, b"sample audio")
        self.assertEqual(request["contents"][1].inline_data.mime_type, "audio/wav")

    def test_new_conversation_clears_the_chat(self):
        fake_client = Mock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            text="A UPI payment moves money."
        )

        with patch.dict(os.environ, {"GEMINI_API_KEY": TEST_API_KEY}):
            with patch("google.genai.Client", return_value=fake_client):
                app = AppTest.from_file(str(APP_PATH)).run()
                app.text_input[0].set_value("What is UPI?")
                app.form_submit_button[0].click().run()
                new_chat_button = next(
                    button
                    for button in app.button
                    if button.label == "Start a new conversation"
                )
                new_chat_button.click().run()

        self.assertEqual(app.session_state["messages"], [])
        self.assertEqual(app.text_input[0].value, "")

    def test_latest_answer_can_be_regenerated(self):
        fake_client = Mock()
        fake_client.models.generate_content.side_effect = [
            SimpleNamespace(text="First answer."),
            SimpleNamespace(text="A clearer second answer."),
        ]

        with patch.dict(os.environ, {"GEMINI_API_KEY": TEST_API_KEY}):
            with patch("google.genai.Client", return_value=fake_client):
                app = AppTest.from_file(str(APP_PATH)).run()
                app.text_input[0].set_value("Explain UPI.")
                app.form_submit_button[0].click().run()
                next(
                    button
                    for button in app.button
                    if button.label == "Regenerate this answer"
                ).click().run()

        self.assertEqual(fake_client.models.generate_content.call_count, 2)
        self.assertEqual(
            app.session_state["messages"][-1]["content"],
            "A clearer second answer.",
        )

    def test_connection_check_confirms_configured_model(self):
        fake_client = Mock()
        fake_client.models.get.return_value = SimpleNamespace(
            name="models/gemini-3.5-flash-lite"
        )
        fake_client.models.generate_content.return_value = SimpleNamespace(
            text="HELLO"
        )

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": TEST_API_KEY, "GEMINI_MODEL": "gemini-3.5-flash-lite"},
        ):
            with patch("google.genai.Client", return_value=fake_client):
                app = AppTest.from_file(str(APP_PATH)).run()
                test_button = next(
                    button
                    for button in app.button
                    if button.label == "Test Gemini connection"
                )
                test_button.click().run()

        fake_client.models.get.assert_called_once_with(model="gemini-3.5-flash-lite")
        fake_client.models.generate_content.assert_called_once()
        self.assertTrue(
            any("Test reply: HELLO" in item.value for item in app.success)
        )


if __name__ == "__main__":
    unittest.main()
