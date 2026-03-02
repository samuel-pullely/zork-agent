"""LLM Factory for creating chat models.

Supports Google Gemini and OpenAI models via LangChain.
"""

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

# Model name mappings to actual model identifiers
_MODEL_MAP = {
    "gpt-4o-mini": ("openai", "gpt-4o-mini"),
    "gpt-4o": ("openai", "gpt-4o"),
    "gemini-2.0-flash": ("google", "gemini-2.0-flash"),
    "gemini-2.5-pro": ("google", "gemini-2.5-pro-preview-05-06"),
    "gemini-2.5-flash": ("google", "gemini-2.5-flash-preview-05-20"),
}


class LLMFactory:
    """Factory for creating LLM instances.

    Requires either GOOGLE_API_KEY or OPENAI_API_KEY environment variable.
    """

    @staticmethod
    def create_llm(model: str) -> BaseChatModel:
        if model not in _MODEL_MAP:
            raise ValueError(
                f"Model '{model}' not supported. Available: {list(_MODEL_MAP.keys())}"
            )

        provider, model_id = _MODEL_MAP[model]

        if provider == "google":
            return ChatGoogleGenerativeAI(model=model_id, temperature=0)
        else:
            return ChatOpenAI(model=model_id, temperature=0)


if __name__ == "__main__":
    llm = LLMFactory.create_llm("gemini-2.5-flash")
    response = llm.invoke("Hello, who are you?")
    print(response.content)
