from enum import Enum
from experiment_config import reward_config, env_config, gym_env_config
from utils import (AgentAction, AgentObs,
    calculate_dis, get_random_pos, get_emtpy_speech, unpack_action)

class AgentActions(Enum):
    SPEAK = 1
    OFFER_A_PIECE = 2
    ACCEPT_A_PIECE = 3
    OPEN_CHANNEL = 4
    CLOSE_CHANNEL = 5

class Agent:

    max_agent_id = env_config["n_agents"]
    max_piece_letter = env_config["n_letters"]
    listen_history_size = gym_env_config["agent_dialogue_history_size"]

    def __init__(self, id, model):
        self.id = id
        self.color = None
        self.desired_piece = None
        self.current_piece = None
        
        self.model = model
        self.reward = 0
        self.my_speech = get_emtpy_speech() # what i said this turn
        self.listen_history = [
            [get_emtpy_speech() for i in range(Agent.listen_history_size)]
            for j in range(env_config["n_neighbours"])
        ]

    def step(self, action : AgentAction, agents) -> float:
        discrete_action, agent_ind, speech = unpack_action(action)
        self._reset_speech()

        if AgentActions.OFFER_A_PIECE.value == discrete_action:
            self.offer_a_piece(...)
        elif AgentActions.ACCEPT_A_PIECE.value == discrete_action:
            self.accept_a_piece(...)
        else:
            ... # do nothing

        self._speak(speech)

        return self._get_reward()

    def process_obs(self, env_info) -> AgentObs:
        agents, pieces = env_info

        self._process_listen_history(agents)

        neighbours = []
        channels = []
        for agent in agents:
            if calculate_dis(agent.x, agent.y, self.x, self.y) <= Agent.vision_dis():
                neighbours.append(agent.id)
                channels.append(0) # TODO: this must vary (0 or 1)
        
        obs_dict = {
            "neighbours" : neighbours, #TODO: follow box shape in experiment_config.py
            "channels" : channels #TODO: add this in experiment_config.py
        }
        
        for j in range(env_config["max_neighbours"]):
            for i in range(gym_env_config["agent_dialogue_history_size"]):
                obs_dict["speech_" + str(i + 1) + "_neighbour" + str(j + 1)] = self.listen_history[j][i]

        return obs_dict

    def choose_action(self, obs : AgentObs) -> AgentAction:
        """Non-learning agent way of choosing actions"""
        action, _ = self.model.predict(obs)
        return action

    def is_learning_agent(self):
        return self.model == None

    def offer_a_piece(self, agents, agent_ind):
        ...

    def accept_a_piece(self, agents, pieces, agent_ind):
        ...

    def _speak(self, speech):
        self.my_speech = speech
    
    def reset(self, agents, color, piece):
        for i in range(Agent.listen_history_size):
            self.listen_history[i] = get_emtpy_speech()
        self._reset_speech()
        self.reward = 0

        self.x, self.y = get_random_pos(agents, Agent.grid_size)
        self.color = color
        self.piece = piece
        self.piece_in_hand = None
        self.piece_being_offered = None
        self.agent_with_offer = None

    def _reset_speech(self):
        self.my_speech = get_emtpy_speech()

    def _get_reward(self):
        reward = self.reward 
        self.reward = 0
        return reward

    def _process_listen_history(self, agents):
        #TODO: prob will change
        speech = None
        min_dis = 10000
        for agent in agents:
            if agent.id != self.id and not agent.my_speech.any():
                dis_to_agent = calculate_dis(agent.x, agent.y, self.x, self.y)
                if dis_to_agent < min_dis <= 5:
                    min_dis = dis_to_agent
                    speech = agent.my_speech

        if speech != None:
            self.listen_history.append(speech)
        
        if len(self.listen_history) > Agent.listen_history_size:
            self.listen_history.pop(0)

    @property
    def desired_piece(self):
        return [(
            self.piece.letter / Agent.max_piece_letter,
            self.piece.color / env_config["n_colors"]
        )]

    def vision_dis():
        return int(Agent.vision_grid_size/2)

class Piece:
    def __init__(self, x, y, color, letter):
        self.x = x
        self.y = y
        self.color = color
        self.letter = letter

    def make_new_piece(pieces, letter):
        x, y = get_random_pos(pieces, Agent.grid_size)
        return Piece(x, y, None, letter) # Color is set later
