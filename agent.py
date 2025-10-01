from enum import Enum
from experiment_config import reward_config, env_config
from utils import (AgentAction, AgentObs, get_emtpy_speech, 
                   unpack_action, get_new_number, get_hamming_matches, format_vec)

class AgentActions(Enum):
    SPEAK = 0
    CHOOSE_NUMBER = 1

class Agent:

    listen_history_size = 1

    def __init__(self, id, model):
        self.id = id

        self.my_number = None
        self.number_guess = None
        
        self.model = model
        self.reward = 0
        self.my_speech = get_emtpy_speech() # what i said this turn
        self.listen_history = [get_emtpy_speech() for i in range(Agent.listen_history_size)]

        self.log_data = {}

    def step(self, action : AgentAction, agents) -> float:
        discrete_action, number, speech = unpack_action(action)
        self._reset_speech()

        if AgentActions.SPEAK.value == discrete_action:
            self.speak(speech)
        elif AgentActions.CHOOSE_NUMBER.value == discrete_action:
            self.choose_a_number(number, agents)
        else:
            ... # do nothing

        if self.is_learning_agent():
            self.reward += reward_config["time_penalty"]
        
        return self._get_reward()

    def process_obs(self, env_info) -> AgentObs:
        agents = env_info

        self._process_listen_history(agents)
        
        obs_dict = {
            "my_number" : self.my_number,
            "neighbour_speech" : self.listen_history[0],
        }

        return obs_dict

    def choose_action(self, obs : AgentObs) -> AgentAction:
        """Non-learning agent way of choosing actions"""
        action, _ = self.model.predict(obs)
        return action

    def is_learning_agent(self):
        return self.model == None

    def choose_a_number(self, number, agents):
        self.number_guess = format_vec(number)

        def guessing_reward(self, agent):
            matches = get_hamming_matches(self.number_guess, agent.my_number)
            self.reward += matches * reward_config["number_partially_right"]

            self.log_data["matches"] += matches
            self.log_data["n_guesses"] += 1

            if matches == env_config["number_length"]:
                self.reward += reward_config["got_number_right"]

        if not self.is_learning_agent():
            for agent in agents:
                if agent.id != self.id:
                    guessing_reward(self, agent)

    def speak(self, speech):
        self.my_speech = format_vec(speech)
    
    def reset(self):
        for i in range(Agent.listen_history_size):
            self.listen_history[i] = get_emtpy_speech()
        self._reset_speech()
        self.reward = 0

        self.log_data["matches"] = 0
        self.log_data["n_guesses"] = 0

        self.my_number = get_new_number()

    def _reset_speech(self):
        self.my_speech = get_emtpy_speech()

    def _get_reward(self):
        reward = self.reward 
        self.reward = 0
        return reward

    def _process_listen_history(self, agents):
        for agent in agents:
            if agent.id != self.id:
                self.listen_history.append(agent.my_speech)
        
        if len(self.listen_history) > Agent.listen_history_size:
            self.listen_history.pop(0)
