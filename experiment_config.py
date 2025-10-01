import numpy as np
from gymnasium import spaces

env_config = {
    "max_steps" : 256,
    "speech_length" : 32,
    "speech_type" : np.int32,
    "speech_n_characters" : 5,


    "number_length" : 32,
    "number_type" : np.int32,
    "number_n_characters" : 5,
}

gym_env_config = {
    "n_actions" : 2,
}

k = env_config["number_n_characters"]//2

Speech = lambda : spaces.Box(low=-k, high=k,
                     shape=(1, env_config["speech_length"]), dtype=env_config["speech_type"])
Number = lambda : spaces.Box(low=-k, high=k,
                     shape=(1, env_config["number_length"]), dtype=env_config["number_type"])

def make_action_space_dict():
    action_space_dict = {
        "action" : spaces.Discrete(gym_env_config["n_actions"]),
        "number" : Number(),
        "speech" : Speech(),
    }

    return spaces.Dict(action_space_dict)

def make_obs_dict():
    obs_dict = {
        "my_number" : Number(),
        "neighbour_speech" : Speech(),
    }

    return spaces.Dict(obs_dict)

gym_env_config["action_space"] = make_action_space_dict()
gym_env_config["observation_space"] = make_obs_dict()

reward_config = {
    "number_partially_right" : 0.1,
    "got_number_right" : 25,
    "time_penalty" : -1,
}