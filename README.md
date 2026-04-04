# Zork Agent

A LangGraph-based agent that learns to play the classic text adventure game [Zork](https://en.wikipedia.org/wiki/Zork) ([manual](https://infodoc.plover.net/manuals/zork1.pdf)). Built at AXA Switzerland's November 2025 hackathon.

The agent uses a state graph to manage gameplay, generates reflections during play, and accumulates knowledge across multiple game sessions to improve its strategy.

## How It Works

- **State Graph**: Uses LangGraph's `StateGraph` to orchestrate gameplay flow
- **Reflection**: Every 5 moves, the agent reflects on recent gameplay to adjust strategy
- **Knowledge Accumulation**: After each game, learnings are persisted and used in subsequent runs
- **Checkpointing**: Game state is saved to SQLite for resumability

## Quick Start

```bash
# Install dependencies
uv sync

# Set your API key (Gemini)
export GOOGLE_API_KEY="your-api-key"

# Run the agent
uv run python -m zork_agent.agent --model-name gemini-2.5-flash --num-games 3

# Or run GPT-5.4 with maximum OpenAI reasoning
export OPENAI_API_KEY="your-api-key"
uv run python -m zork_agent.agent --model-name gpt-5.4 --reasoning-effort xhigh --num-games 3

# Or run Gemini 3.1 with explicit thinking level
uv run python -m zork_agent.agent --model-name gemini-3.1-pro-preview --thinking-level high --num-games 3
```

## Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model-name` | The LLM to use | `gemini-2.5-flash` |
| `--num-games` | Number of games to play | `2` |
| `--reasoning-effort` | Optional OpenAI reasoning override: `none`, `low`, `medium`, `high`, `xhigh` | provider default |
| `--thinking-level` | Optional Gemini 3 thinking override: `minimal`, `low`, `medium`, `high` | provider default |

## Supported Models

| Model | Provider |
|-------|----------|
| `gpt-5.4` | OpenAI |
| `gpt-5.4-nano` | OpenAI |
| `gemini-2.5-flash` | Google AI |
| `gemini-2.5-pro` | Google AI |
| `gemini-2.0-flash` | Google AI |
| `gemini-3.1-pro-preview` | Google AI |
| `gpt-4o-mini` | OpenAI |
| `gpt-4o` | OpenAI |

For OpenAI models, set `OPENAI_API_KEY` instead. Use `--reasoning-effort` for OpenAI models and `--thinking-level` for Gemini 3 models.

## Project Structure

```
├── zork_agent/
│   ├── agent.py        # Main agent with LangGraph state machine
│   ├── game.py         # Jericho wrapper for Zork
│   ├── state.py        # Pydantic state schema
│   ├── prompts.py      # Prompt loader
│   ├── prompts/        # System, reflection, and knowledge prompts
│   └── llm_factory.py  # LLM provider abstraction
├── game_files/         # Zork ROM file
└── .env.example        # Environment variables template
```

## Run Artifacts

Each run creates a folder at `zork_agent/runs/<model>/<timestamp>/` containing:
- `report.txt` - Full gameplay log
- `db/checkpoints.sqlite` - LangGraph state checkpoints
