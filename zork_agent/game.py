import warnings

import jericho

warnings.filterwarnings("ignore", category=jericho.UnsupportedGameWarning)


class ZorkGame:
    def __init__(self, rom_path: str):
        self.env = jericho.FrotzEnv(rom_path)
        observation, _ = self.env.reset()
        self.initial_observation = observation.strip()

    def step(self, action: str):
        observation, _, _, _ = self.env.step(action)
        return observation.strip()

    def has_won(self):
        return self.env.victory()

    def has_lost(self):
        return self.env.game_over() and not self.env.victory()

    def reset(self):
        observation, _ = self.env.reset()
        self.initial_observation = observation.strip()
