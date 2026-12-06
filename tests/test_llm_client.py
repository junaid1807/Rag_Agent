import os
import unittest
from unittest.mock import patch

from app.llm.client import MODEL_NAME, create_chat_model


class CreateChatModelTests(unittest.TestCase):
    @patch("app.llm.client.ChatGroq")
    def test_creates_groq_model_with_configured_model(self, chat_groq):
        model = create_chat_model(api_key="  test-key  ")

        chat_groq.assert_called_once_with(
            model=MODEL_NAME,
            api_key="test-key",
            temperature=0,
            streaming=False,
        )
        self.assertIs(model, chat_groq.return_value)

    def test_requires_api_key(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY is required"):
                create_chat_model()


if __name__ == "__main__":
    unittest.main()
