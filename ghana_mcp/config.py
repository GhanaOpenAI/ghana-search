"""Configuration and constants for Ghana-MCP."""
import os
import socket

# Optional Gemini API key (defaults to empty since we use self-hosted EmbeddingGemma + BGE-Reranker)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

SERVER_HOST = os.environ.get("HOST", "0.0.0.0")
SERVER_PORT = int(os.environ.get("PORT", "8080"))

USER_AGENT = "Ghana-Search-Offline/2.0"
# Offline mode: no web provider timeouts/sockets needed.
MAX_SEARCH_SECONDS = 45.0
PROVIDER_TIMEOUT = 0.0
DEFAULT_TIMEOUT = 0.0

