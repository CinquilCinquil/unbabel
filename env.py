import gymnasium
from gymnasium import spaces

import numpy as np
from typing import Union
from utils import AgentAction
from game_env import GameEnv

from experiment_config import gym_env_config
from stable_baselines3.common.type_aliases import GymResetReturn, GymStepReturn

class CustomEnv(gymnasium.Env):
    """Custom Environment that follows gym interface"""
    metadata = {'render.modes': ['human']}

    def __init__(self, env : GameEnv):
        super(CustomEnv, self).__init__()

        self.observation_space = gym_env_config["observation_space"]
        self.action_space = gym_env_config["action_space"]
        
        self.env = env

    def step(
            self, action: AgentAction
        ) -> GymStepReturn:
        
        obs, reward, terminated, truncated = self.env.step(action)

        return obs, reward, terminated, truncated, {}

    def reset(
            self, seed: int = None, options: dict = None
        ) -> GymResetReturn:
        obs = self.env.reset()
        return (obs, {})

    def render(self, mode='human'):
        ...
