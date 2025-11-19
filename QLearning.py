import numpy as np
import random
from numpy import savetxt
import sys
import matplotlib.pyplot as plt

class QLearning:

    def __init__(self, env, alpha, gamma, epsilon, epsilon_min, epsilon_dec, episodes):
        self.env = env
        self.q_table = np.zeros([env.observation_space.n, env.action_space.n])
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_dec = epsilon_dec
        self.episodes = episodes

    def select_action(self, state):
        rv = random.uniform(0, 1)
        if rv < self.epsilon:
            return self.env.action_space.sample()  # Exploração
        return np.argmax(self.q_table[state])  # Exploitação (exploit)

    def train(self, filename, plotFile=None, return_rewards=False):
        actions_per_episode = []
        rewards_per_episode = []
        limite = 1000  # Máximo de passos por episódio

        for i in range(1, self.episodes + 1):
            (state, _) = self.env.reset()
            rewards = 0
            done = False
            actions = 0
            steps = 0

            while not done and steps < limite:
                action = self.select_action(state)
                next_state, reward, done, truncated, _ = self.env.step(action)

                # Atualização da Q-table
                old_value = self.q_table[state, action]
                next_max = np.max(self.q_table[next_state])
                new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
                self.q_table[state, action] = new_value

                state = next_state
                actions += 1
                rewards += reward
                steps += 1

            actions_per_episode.append(actions)
            rewards_per_episode.append(rewards)

            if i % 100 == 0:
                sys.stdout.write("Episodes: " + str(i) + '\r')
                sys.stdout.flush()

            # Decaimento de epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_dec

        # Salvar Q-table
        savetxt(filename, self.q_table, delimiter=',')

        # Plotar se solicitado
        if plotFile is not None:
            self.plotactions(plotFile, actions_per_episode)
            self.plotrewards(plotFile, rewards_per_episode)
            self.plot_smoothed_rewards(plotFile, rewards_per_episode)

        # Retornar recompensas se solicitado
        if return_rewards:
            return rewards_per_episode

        return self.q_table

    def plotactions(self, plotFile, actions_per_episode):
        plt.plot(actions_per_episode)
        plt.xlabel('Episodes')
        plt.ylabel('# Actions')
        plt.title('# Actions vs Episodes')
        plt.savefig(plotFile + ".jpg")
        plt.close()

    def plotrewards(self, plotFile, rewards_per_episode):
        plt.plot(rewards_per_episode)
        plt.xlabel('Episodes')
        plt.ylabel('Rewards')
        plt.title('Rewards vs Episodes')
        plt.savefig(plotFile + ".jpg")
        plt.close()

    def plot_smoothed_rewards(self, plotFile, rewards_per_episode, window_size=100):
        moving_avg = np.convolve(rewards_per_episode, np.ones(window_size)/window_size, mode='valid')
        plt.plot(moving_avg)
        plt.xlabel('Episodes')
        plt.ylabel('Smoothed Reward (Moving Avg)')
        plt.title(f'Smoothed Reward (window={window_size}) vs Episodes')
        plt.savefig(plotFile + "_smoothed_rewards.jpg")
        plt.close()
