import numpy as np
from gymnasium import spaces

env_config = {
    "max_steps" : 256,
    "n_colors" : 3,
    "n_agents" : 9,
    "max_neighbours" : 4,
    "n_pieces" : 9,
    "n_letters" : 2,
    "grid_size" : 12,
}

# obs space
# Desired Piece
# Piece in Hand
# Neighbour x id
# Channel with Neighbour x is active
# Dialogue with Neighbour x

# action space
# action id
# target agent
# target piece
# speech

gym_env_config = {
    "agent_dialogue_history_size" : 5,
    "n_actions" : 6,
}

Speech = spaces.Box(low=-1, high=1, shape=(1, 120), dtype=np.float32)

action_dict = {
    "action" : spaces.Discrete(gym_env_config["n_actions"]),
    "agent" : spaces.Discrete(env_config["n_agents"]),
    "speech" : Speech
}

obs_dict = {
    # Add other obs
    "piece_im_holding" : spaces.Box(low=0, high=1, shape=(1, 2), dtype=np.float32),
    "desired_piece" : spaces.Box(low=0, high=1, shape=(1, 2), dtype=np.float32),
    "neighbours" : spaces.Box(low=0, high=1,
        shape=(env_config["max_neighbours"], env_config["max_neighbours"], 2), dtype=np.float32),
}

# dialogue history with each neighbour
for j in range(env_config["max_neighbours"]):
    for i in range(gym_env_config["agent_dialogue_history_size"]):
        obs_dict["speech_" + str(i + 1) + "_neighbour" + str(j + 1)] = Speech

gym_env_config["observation_space"] = spaces.Dict(obs_dict)
gym_env_config["action_space"] = spaces.Dict(action_dict)

reward_config = {
    "invalid_offer_penalty" : 0.1,
    "invalid_stop_offering_penalty" : 0.1,
    "successful_offer_reward" : 1,
    "accept_piece_reward" : 3,
    "piece_found_reward" : 20,
    "teammate_piece_found_reward" : 0.5,
}