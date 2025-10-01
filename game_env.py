import sys
import pygame
import random as rnd
from agent import Agent
from utils import AgentAction, AgentObs, get_action_id, get_action_queue

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BACKGROUND_COLOR = (215,230,214)
GRAY = (215 - 50,230 - 50,214 - 50)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)

# -----

class GameEnv:
    def __init__(self,
                 max_steps,
                 fps = 60):
        self.step_ = 0
        self.max_steps = max_steps
        self.fps = fps

        self.n_agents = 2

        self.agents : list[Agent] = []
        self.learning_agent_id = -1

        self.ep_reward = 0 # TODO: make into statistic

        self._init()

    def _init(self):
        pygame.init()
        pygame.font.init()

        self.grid_size = 24
        self.cell_size = 16
        self.screen_width, self.screen_height = 1.5 * self.grid_size * self.cell_size, self.grid_size * self.cell_size

        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))

        #self.clock = pygame.time.Clock()

        if sys.platform.startswith('win'):
            self.font_normal = pygame.font.Font('C:\Windows\Fonts\micross.ttf', 18)
            self.font_small = pygame.font.Font('C:\Windows\Fonts\micross.ttf', 14)
        else:
            self.font_normal = pygame.font.SysFont('dejavusans', 18, bold=True)
            self.font_small = pygame.font.SysFont('dejavusans', 14, bold=True)

        print("GAME ENV INITIALIZED")

    def init_instances(self, model):
        self.agents.clear()
        self.learning_agent_id = rnd.randint(1, self.n_agents)
        for i in range(self.n_agents):
            if i + 1 == self.learning_agent_id:
                self.agents.append(Agent(i + 1, None))
            else:
                self.agents.append(Agent(i + 1, model))

        self.reset()

    def reset(self):
        self.step_ = 0
        self.ep_reward = 0

        for i in range(self.n_agents):
            self.agents[i].reset()

        return self.learning_agent.process_obs(self.env_info)

    def step(self, learning_agent_action : AgentAction):
        obs : AgentObs = []
        reward = 0

        obs = self.learning_agent.process_obs(self.env_info)

        if self.step_ >= self.max_steps:

            for agent in self.agents:
                if not agent.is_learning_agent():
                    stat = agent.log_data["matches"]/agent.log_data["n_guesses"]
                    print("Matches/Ep: ", stat)
                    with open("data_file.txt", 'a+') as file:
                        file.write(str(stat) + "\n")

            print("END OF EPISODE", "TOTAL REWARD: ", self.ep_reward)
            return obs, 0, True, False

        # Start of Frame

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                print("USER QUIT !!!")
                exit() #TODO: something more elegant?
        
        # End of Input Event

        # Step Event
        env_info = self.env_info
        action_queue = {}

        action_queue : dict[list] = get_action_queue()

        # Choosing other agent's actions
        for agent in self.agents:
            if not agent.is_learning_agent():
                obs_ = agent.process_obs(env_info)
                action = agent.choose_action(obs_)
                action_queue[get_action_id(action)].append((agent.id, action))
            else:
                action_queue[get_action_id(learning_agent_action)].append((self.learning_agent_id, learning_agent_action))

        # Executing the actions
        for action_id in action_queue:
            for pair in action_queue[action_id]:
                agent_id, action = pair
                agent : Agent = self.agents[agent_id - 1]

                reward += agent.step(action, env_info)

        obs = self.learning_agent.process_obs(env_info)

        # End of Step Event

        # Draw Event
        self.draw()
        # End of Draw Event

        #self.clock.tick(self.fps)
        # End of Frame
        self.step_ += 1
        self.ep_reward += reward

        return obs, reward, False, False
    
    def draw(self):
        self.screen.fill(BACKGROUND_COLOR)

        # GRID
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                color = GRAY
                pygame.draw.rect(self.screen, color,
                                (i * self.cell_size, j * self.cell_size, self.cell_size, self.cell_size),
                                width = 1)
        # AGENTS  
        for agent in self.agents:

            agent_x = 3
            agent_y = 5 if agent.is_learning_agent() else 16

            pygame.draw.circle(self.screen,
                                color = RED,
                                center = (agent_x  * self.cell_size, agent_y  * self.cell_size),
                                radius = 16)

            # Agent Speech
            piece_letter = self.font_small.render(str(agent.my_speech), True, BLUE)
            piece_pos = (agent_x - 3/4) * self.cell_size, (agent_y + 3/4) * self.cell_size
            self.screen.blit(piece_letter, piece_pos)

            # Agent Number
            piece_letter = self.font_small.render(str(agent.my_number), True, BLACK)
            piece_pos = (agent_x - 3/4) * self.cell_size, (agent_y - 3/4) * self.cell_size
            self.screen.blit(piece_letter, piece_pos)

            # Agent Guess
            piece_letter = self.font_small.render(str(agent.number_guess), True, RED)
            piece_pos = (agent_x - 3/4) * self.cell_size, (agent_y - 9/4) * self.cell_size
            self.screen.blit(piece_letter, piece_pos)

        pygame.display.flip()
    
    @property
    def env_info(self):
        return (self.agents)
    
    @property
    def learning_agent(self):
        return self.agents[self.learning_agent_id - 1]

