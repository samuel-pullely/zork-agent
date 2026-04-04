import argparse
import logging
import os
import re
import sqlite3
import uuid
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from zork_agent.llm_factory import LLMFactory
from zork_agent.game import ZorkGame
from zork_agent.prompts import KNOWLEDGE_PROMPT, REFLECTION_PROMPT, SYSTEM_PROMPT
from zork_agent.state import AgentState


class ZorkAgent:
    def __init__(
        self,
        rom_path: str,
        model_name: str,
        run_folder: str,
        reasoning_effort: str | None = None,
        thinking_level: str | None = None,
    ):
        self.game = ZorkGame(rom_path)
        self.model_name = model_name
        self.reasoning_effort = reasoning_effort
        self.thinking_level = thinking_level
        self.llm = LLMFactory.create_llm(
            model_name,
            reasoning_effort,
            thinking_level,
        )

        db_path = os.path.join(run_folder, "db")
        os.makedirs(db_path, exist_ok=True)
        db_file = os.path.join(db_path, "checkpoints.sqlite")

        self.checkpointer = SqliteSaver(
            conn=sqlite3.connect(db_file, check_same_thread=False)
        )

        builder = StateGraph(AgentState)
        builder.add_node("model", self.model_node)
        builder.add_node("game", self.game_node)
        builder.add_node("knowledge", self.knowledge_node)
        builder.add_node("reflection", self.reflection_node)

        builder.add_edge(START, "model")
        builder.add_conditional_edges(
            "model",
            lambda state: "knowledge" if state.is_last_step else "game",
            {
                "knowledge": "knowledge",
                "game": "game",
            },
        )
        builder.add_conditional_edges(
            "game",
            self.should_continue,
            {
                "knowledge": "knowledge",
                "reflection": "reflection",
                "model": "model",
            },
        )
        builder.add_edge("reflection", "model")
        builder.add_edge("knowledge", END)

        self.graph = builder.compile(checkpointer=self.checkpointer)

    def model_node(self, state: AgentState):
        system_prompt = SYSTEM_PROMPT.format(
            existing_knowledge=state.knowledge or "<NO KNOWLEDGE AVAILABLE>",
            reflection=state.reflection or "<NO REFLECTION AVAILABLE>",
        )

        # Trim messages to avoid excessive context
        trimmed_messages = state.messages[-20:]

        messages = (
            [SystemMessage(content=system_prompt)]
            + trimmed_messages
            + [HumanMessage(content=state.observation)]
        )
        response = self.llm.invoke(messages)
        response_text = response.text
        logging.info("\n--- MODEL ---")
        logging.info(response_text)
        return {"messages": [HumanMessage(content=state.observation), response]}

    def game_node(self, state: AgentState):
        action = state.messages[-1].text
        observation = self.game.step(action)
        score = self._parse_observation(observation, "Score", state)
        moves = self._parse_observation(observation, "Moves", state)
        gameplay_steps = state.gameplay_steps + 1

        lines = observation.split("\n")
        for i, line in enumerate(lines):
            if "Score:" in line and "Moves:" in line:
                lines[i] = (
                    f"{line.rstrip()}                Gameplay Steps: {gameplay_steps}"
                )
                break
        observation = "\n".join(lines)

        logging.info("\n--- ZORK ---")
        logging.info(observation)

        reward = score - state.score
        return {
            "observation": observation,
            "score": score,
            "moves": moves,
            "reward": reward,
            "gameplay_steps": gameplay_steps,
            "has_won": self.game.has_won(),
            "has_lost": self.game.has_lost(),
        }

    def reflection_node(self, state: AgentState):
        gameplay_history = ""
        # Get last 10 messages (5 steps)
        for msg in state.messages[-10:]:
            if msg.type == "human":
                gameplay_history += f"--- ZORK ---\n{msg.text}\n\n"
            elif msg.type == "ai":
                gameplay_history += f"--- MODEL ---\n{msg.text}\n\n"

        messages = [
            HumanMessage(
                content=REFLECTION_PROMPT.format(
                    existing_knowledge=state.knowledge or "<NO KNOWLEDGE AVAILABLE>",
                    gameplay_history=gameplay_history,
                )
            )
        ]
        reflection = self.llm.invoke(messages).text
        logging.info(f"\n--- REFLECTION --- \n{reflection}")
        return {"reflection": reflection}

    def knowledge_node(self, state: AgentState):
        # Get existing knowledge
        knowledge_state = self.graph.get_state(
            {"configurable": {"thread_id": "knowledge"}}
        )
        knowledge = "<NO KNOWLEDGE AVAILABLE>"
        if knowledge_state:
            knowledge = knowledge_state.values.get(
                "knowledge", "<NO KNOWLEDGE AVAILABLE>"
            )

        gameplay_history = ""
        for msg in state.messages:
            if msg.type == "human":
                gameplay_history += f"--- ZORK ---\n{msg.text}\n\n"
            elif msg.type == "ai":
                gameplay_history += f"--- MODEL ---\n{msg.text}\n\n"

        messages = [
            HumanMessage(
                content=KNOWLEDGE_PROMPT.format(
                    existing_knowledge=knowledge, gameplay_history=gameplay_history
                )
            )
        ]

        new_knowledge = self.llm.invoke(messages).text
        logging.info(f"\n--- KNOWLEDGE --- \n{new_knowledge}")

        # Update the knowledge thread
        self.graph.update_state(
            {"configurable": {"thread_id": "knowledge"}},
            {"knowledge": new_knowledge},
        )
        return {}

    def should_continue(self, state: AgentState):
        if state.has_won or state.has_lost or state.is_last_step:
            return "knowledge"

        # Reflect every 5 steps
        if state.gameplay_steps > 0 and state.gameplay_steps % 5 == 0:
            return "reflection"

        iteration = state.iteration_count
        steps = state.gameplay_steps

        # The limit is 10 for the first game, 20 for the second, and so on.
        limit = 10 * (iteration + 1)

        if steps >= limit:
            return "knowledge"

        return "model"

    def _parse_observation(self, observation: str, key: str, state: AgentState):
        match = re.search(rf"{key}: (\d+)", observation)
        if match:
            return int(match.group(1))
        # Return the previous value if not found
        if key == "Score":
            return state.score
        elif key == "Moves":
            return state.moves
        return 0

    def play(self, thread_id: str, iteration_count: int):
        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 5000,
        }

        knowledge_state = self.graph.get_state(
            {"configurable": {"thread_id": "knowledge"}}
        )
        knowledge = ""
        if knowledge_state:
            knowledge = knowledge_state.values.get("knowledge", "")

        initial_state = AgentState(
            observation=self.game.initial_observation,
            messages=[],
            score=0,
            moves=0,
            reflection="",
            gameplay_steps=0,
            iteration_count=iteration_count,
            knowledge=knowledge,
        )
        logging.info(
            f"--- Starting Zork Agent (Thread ID: {thread_id}, Iteration: {iteration_count}) ---"
        )
        if knowledge:
            logging.info("\n--- Found Previous Knowledge ---")
            logging.info(knowledge)
        logging.info("\n--- ZORK ---")
        logging.info(self.game.initial_observation)
        try:
            final_state = self.graph.invoke(initial_state, config=config)
        except GraphRecursionError:
            logging.info("\n--- Recursion Limit Reached ---")
            final_state_snapshot = self.graph.get_state(config)
            final_state = final_state_snapshot.values if final_state_snapshot else None

        logging.info("\n--- Game Over ---")
        if final_state:
            if final_state.get("has_won"):
                logging.info("You won!")
            elif final_state.get("has_lost"):
                logging.info("You lost!")
            logging.info(f"Final Score: {final_state.get('score')}")
            logging.info(f"Official Moves: {final_state.get('moves')}")
            logging.info(f"Gameplay Steps: {final_state.get('gameplay_steps')}")
        return final_state

    def play_multiple(self, num_games: int):
        for i in range(num_games):
            logging.info(f"\n\n{'=' * 20} GAME {i + 1}/{num_games} {'=' * 20}")
            self.llm = LLMFactory.create_llm(
                self.model_name,
                self.reasoning_effort,
                self.thinking_level,
            )
            thread_id = str(uuid.uuid4())
            self.play(thread_id, i)
            self.game.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Zork agent.")
    parser.add_argument(
        "--model-name",
        type=str,
        default="gemini-2.5-flash",
        help="The name of the model to use.",
    )
    parser.add_argument(
        "--num-games", type=int, default=2, help="The number of games to play."
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["none", "low", "medium", "high", "xhigh"],
        default=None,
        help="Optional OpenAI reasoning override.",
    )
    parser.add_argument(
        "--thinking-level",
        type=str,
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Optional Gemini 3 thinking-level override.",
    )
    args = parser.parse_args()

    model_name = args.model_name

    # Create a unique run folder for each execution
    run_folder = os.path.join(
        "zork_agent",
        "runs",
        model_name,
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
    )
    os.makedirs(run_folder, exist_ok=True)

    # Configure logging
    log_file = os.path.join(run_folder, "report.txt")
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )

    agent = ZorkAgent(
        "game_files/zork1-r119-s880429.z3",
        model_name=model_name,
        run_folder=run_folder,
        reasoning_effort=args.reasoning_effort,
        thinking_level=args.thinking_level,
    )
    agent.play_multiple(args.num_games)
    logging.info(f"\nOutput saved to {log_file}")
