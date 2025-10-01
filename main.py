import os
import gymnasium as gym
from env import CustomEnv
from game_env import GameEnv

from experiment_config import env_config
from sb3_plus import MultiOutputPPO

game_env = GameEnv(max_steps = env_config["max_steps"])
env = CustomEnv(env=game_env)

experiment = "simple2"
model_path = f"saves/{experiment}/coolmodel.save"

model = MultiOutputPPO(policy='MIMOPolicy', env=env, verbose=1, tensorboard_log=f"logs/{experiment}/")
if not os.path.exists(model_path):
    model.save(model_path)
else:
    model = model.load(model_path, env=env)
    print("MODEL LOADED")

for i in range(1000):
    print(f"Iteration {i}")
    game_env.init_instances(model.load(model_path))

    model.learn(total_timesteps=2048 * 20, progress_bar=True, tb_log_name="MO_PPO")
    print("Saving...")
    model.save(model_path)

""" eval
obs = env.reset()

for _ in range(1000):
    action, _states = model.predict(obs)
    obs, rewards, dones, info = env.step(action)
    env.render()
"""