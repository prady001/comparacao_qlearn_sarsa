# SARSA.py

import numpy as np
import random
from numpy import savetxt
import sys
import matplotlib.pyplot as plt

class SARSA:
    def __init__(
        self,
        env,
        alpha,
        gamma,
        epsilon,
        episodes,
        epsilon_min=0.05,
        epsilon_dec=0.99
    ):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_dec = epsilon_dec
        self.episodes = episodes

        # Inicializa a Q-table com zeros
        self.q_table = np.zeros((env.observation_space.n, env.action_space.n))

    def select_action(self, state):
        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        return int(np.argmax(self.q_table[state]))

    def train(self, filename, plotFile=None, return_rewards=True):
        rewards_per_episode = []
        actions_per_episode = []
        max_steps = 1000

        for episode in range(1, self.episodes + 1):
            state, _ = self.env.reset()
            action = self.select_action(state)  # Seleção da primeira ação
            total_reward = 0
            total_actions = 0
            done = False
            steps = 0

            while not done and steps < max_steps:
                next_state, reward, done, truncated, _ = self.env.step(action)
                next_action = self.select_action(next_state)  # Ação escolhida para o próximo estado

                # SARSA update
                old_q = self.q_table[state, action]
                next_q = self.q_table[next_state, next_action]
                self.q_table[state, action] = old_q + self.alpha * (reward + self.gamma * next_q - old_q)

                state = next_state
                action = next_action
                total_reward += reward
                total_actions += 1
                steps += 1

            rewards_per_episode.append(total_reward)
            actions_per_episode.append(total_actions)

            # Decaimento de epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_dec

            # Status a cada 100 episódios
            if episode % 100 == 0:
                sys.stdout.write(f"Episode {episode}/{self.episodes}\r")
                sys.stdout.flush()

        # Salva a Q-table treinada
        savetxt(filename, self.q_table, delimiter=',')

        # Se desejado, plota os gráficos
        if plotFile is not None:
            # Ações por episódio
            plt.figure(figsize=(10, 6))
            plt.plot(actions_per_episode)
            plt.xlabel('Episodes')
            plt.ylabel('# Actions')
            plt.title('# Actions vs Episodes')
            plt.savefig(plotFile + "_actions.jpg")
            plt.close()

            # Recompensas por episódio
            plt.figure(figsize=(10, 6))
            plt.plot(rewards_per_episode)
            plt.xlabel('Episodes')
            plt.ylabel('Rewards')
            plt.title('Rewards vs Episodes')
            plt.savefig(plotFile + "_rewards.jpg")
            plt.close()

            # Recompensas suavizadas
            window = 100
            smooth = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')
            plt.figure(figsize=(10, 6))
            plt.plot(smooth)
            plt.xlabel('Episodes')
            plt.ylabel('Smoothed Reward')
            plt.title(f'Smoothed Reward (window={window})')
            plt.savefig(plotFile + "_smoothed.jpg")
            plt.close()

        # Retorna a lista de recompensas, se for o caso
        if return_rewards:
            return rewards_per_episode

        # Caso não queira as recompensas, retorna a Q-table
        return self.q_table
