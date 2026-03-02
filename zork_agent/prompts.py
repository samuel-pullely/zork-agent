from pathlib import Path


def read_prompt_md(filename: str) -> str:
    prompt_path = Path(__file__).parent / "prompts" / filename
    with open(prompt_path, "r") as f:
        return f.read().strip()


SYSTEM_PROMPT = read_prompt_md("system_prompt.md")
KNOWLEDGE_PROMPT = read_prompt_md("knowledge_prompt.md")
REFLECTION_PROMPT = read_prompt_md("reflection_prompt.md")
