import os
import unittest
from unittest.mock import patch

from app.tools.mcp.client import (
    EXPECTED_TOOL_NAMES,
    _mcp_server_environment,
    mcp_tools_session,
)


class MCPClientIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def test_server_environment_does_not_forward_model_api_keys(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-secret", "HF_HOME": "cache"}):
            server_environment = _mcp_server_environment()

        self.assertNotIn("GROQ_API_KEY", server_environment)
        self.assertEqual(server_environment["HF_HOME"], "cache")

    async def test_discovers_all_tools_from_local_mcp_server(self):
        async with mcp_tools_session() as tools:
            self.assertEqual({tool.name for tool in tools}, EXPECTED_TOOL_NAMES)


if __name__ == "__main__":
    unittest.main()
