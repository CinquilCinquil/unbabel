import numpy as np
import random as rnd
from typing import Dict, Union
from experiment_config import env_config, gym_env_config

#TODO: UPDATE
AgentAction = Dict[int, Union[int, np.ndarray, np.ndarray]]
AgentObs = Dict[int, np.ndarray]

def unpack_action(action : AgentAction):
    if type(action) is not dict:
        action = dict(action)
    
    discrete_action = action["action"]
    number = action["number"]
    speech = action["speech"]
    return discrete_action, number, speech

def get_hamming_matches(vec1 : np.ndarray, vec2 : np.ndarray):
    assert vec1.shape == vec2.shape
    
    _sum = 0
    for i in range(vec1.shape[1]):
        _sum += int(vec1[0][i] == vec2[0][i])
    return _sum

def get_action_id(action : AgentAction):
    return action["action"]

def get_action_queue():
    action_queue = {}
    for i in range(gym_env_config["n_actions"]):
        action_queue[i] = []
    return action_queue

def format_vec(vec : np.ndarray):
    for i in range(vec.shape[1]):
        vec[0][i] += env_config["number_n_characters"]//2
    
    return vec

def get_new_number():
    return np.array(
        [[rnd.randint(0, env_config["number_n_characters"] - 1) for i in range(env_config["number_length"])]],
          dtype=env_config["number_type"])

def get_emtpy_speech():
    return np.array([[0 for i in range(env_config["speech_length"])]], dtype=env_config["speech_type"])