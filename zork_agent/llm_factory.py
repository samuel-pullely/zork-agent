"""LLM Factory for creating chat models.

Supports Google Gemini and OpenAI models via LangChain.
"""

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

# Model name mappings to actual model identifiers
_MODEL_MAP = {
    "gpt-5.4": ("openai", "gpt-5.4"),
    "gpt-5.4-nano": ("openai", "gpt-5.4-nano"),
    "gpt-4o-mini": ("openai", "gpt-4o-mini"),
    "gpt-4o": ("openai", "gpt-4o"),
    "gemini-3.1-pro-preview": ("google", "gemini-3.1-pro-preview"),
    "gemini-2.0-flash": ("google", "gemini-2.0-flash"),
    "gemini-2.5-pro": ("google", "gemini-2.5-pro"),
    "gemini-2.5-flash": ("google", "gemini-2.5-flash"),
}


class LLMFactory:
    """Factory for creating LLM instances.

    Requires either GOOGLE_API_KEY or OPENAI_API_KEY environment variable.
    """

    _OPENAI_REASONING_LEVELS = {"none", "low", "medium", "high", "xhigh"}
    _GEMINI_THINKING_LEVELS = {"minimal", "low", "medium", "high"}

    @staticmethod
    def create_llm(
        model: str,
        reasoning_effort: str | None = None,
        thinking_level: str | None = None,
    ) -> BaseChatModel:
        if model not in _MODEL_MAP:
            raise ValueError(
                f"Model '{model}' not supported. Available: {list(_MODEL_MAP.keys())}"
            )

        provider, model_id = _MODEL_MAP[model]

        if provider == "google":
            # Gemini 3 models are tuned around a higher default temperature.
            kwargs = {
                "model": model_id,
                "temperature": 1.0 if model_id.startswith("gemini-3") else 0,
            }
            if reasoning_effort:
                raise ValueError(
                    "--reasoning-effort applies to OpenAI models. "
                    "Use --thinking-level for Gemini 3 models."
                )
            if thinking_level:
                if not model_id.startswith("gemini-3"):
                    raise ValueError(
                        "--thinking-level is only supported for Gemini 3 models."
                    )
                if thinking_level not in LLMFactory._GEMINI_THINKING_LEVELS:
                    raise ValueError(
                        "Gemini 3 supports --thinking-level values: "
                        "minimal, low, medium, high"
                    )
                kwargs["thinking_level"] = thinking_level
            return ChatGoogleGenerativeAI(**kwargs)
        else:
            kwargs = {"model": model_id, "temperature": 0}
            if thinking_level:
                raise ValueError(
                    "--thinking-level applies to Gemini 3 models. "
                    "Use --reasoning-effort for OpenAI models."
                )
            if reasoning_effort:
                if reasoning_effort not in LLMFactory._OPENAI_REASONING_LEVELS:
                    raise ValueError(
                        "OpenAI supports --reasoning-effort values: "
                        "none, low, medium, high, xhigh"
                    )
                kwargs["reasoning"] = {"effort": reasoning_effort}
            return ChatOpenAI(**kwargs)


if __name__ == "__main__":
    llm = LLMFactory.create_llm("gemini-2.5-flash")
    response = llm.invoke("Hello, who are you?")
    print(response.content)
