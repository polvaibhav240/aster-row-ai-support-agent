import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Any, List


def load_env_file(env_path: Optional[Path] = None) -> None:
    """
    Loads key=value pairs from a .env file into os.environ if not already set.
    Prefers python-dotenv if available; otherwise falls back to a secure zero-dependency parser.
    Never prints, logs, or exposes secret values.
    """
    try:
        from dotenv import load_dotenv
        if env_path:
            load_dotenv(dotenv_path=env_path)
        else:
            load_dotenv()
        return
    except ImportError:
        pass

    if env_path is None:
        project_root = Path(__file__).resolve().parent.parent
        env_path = project_root / ".env"

    if not env_path.is_file():
        return

    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = val
    except Exception:
        pass


class LLMClient(ABC):
    """Abstract interface for LLM provider."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        """Generate a response given system and user prompts."""
        pass


class MockLLMClient(LLMClient):
    """
    Deterministic mock LLM client for unit tests and local evaluation
    when no API key is provided or for offline deterministic assertions.
    """

    def __init__(self, canned_responses: Optional[Dict[str, str]] = None):
        self.canned_responses = canned_responses or {}
        self.last_system_prompt: Optional[str] = None
        self.last_user_prompt: Optional[str] = None

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt

        # Check for specific canned triggers
        for trigger, response in self.canned_responses.items():
            if trigger.lower() in user_prompt.lower():
                return response

        # Default fallback synthesis based on untrusted data sections
        return "Based on our official policy, please let us know if you need further assistance."


class GoogleGenAIClient(LLMClient):
    """
    Official Google GenAI client using google-genai SDK.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        load_env_file()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self._client = None

        if self.api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        if not self._client:
            raise RuntimeError(
                "Gemini client is not initialized. Please ensure GEMINI_API_KEY is set in your environment or .env file."
            )

        try:
            from google.genai import types
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            )
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
            return response.text.strip() if response.text else ""
        except Exception as e:
            return f"Error communicating with AI model: {str(e)}"
