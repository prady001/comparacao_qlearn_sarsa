import gymnasium as gym
import numpy as np
from QLearning import QLearning
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# Função para calcular a média móvel de uma lista de recompensas
def moving_average(data, window_size=100):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

# Algoritmo Sarsa
class Sarsa:
    def __init__(self, env, alpha=0.1, gamma=0.99, epsilon=0.1, epsilon_min=0.05, epsilon_dec=0.99, episodes=1000):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_dec = epsilon_dec
        self.episodes = episodes
        self.q_table = np.zeros([env.observation_space.n, env.action_space.n])

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return self.env.action_space.sample()  # Exploração
        else:
            return np.argmax(self.q_table[state])  # Exploitação

    def update_q_table(self, state, action, reward, next_state, next_action):
        # Atualização do Q-table conforme a fórmula do Sarsa
        self.q_table[state, action] = self.q_table[state, action] + self.alpha * (reward + self.gamma * self.q_table[next_state, next_action] - self.q_table[state, action])

    def train(self, output_file, return_rewards=False):
        rewards_list = []
        for episode in range(self.episodes):
            state, _ = self.env.reset()
            action = self.choose_action(state)
            total_rewards = 0
            done = False
            while not done:
                next_state, reward, done, truncated, info = self.env.step(action)
                next_action = self.choose_action(next_state)
                self.update_q_table(state, action, reward, next_state, next_action)
                state, action = next_state, next_action
                total_rewards += reward
            rewards_list.append(total_rewards)

            # Decaimento de epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_dec

        # Salva a Q-table treinada
        np.savetxt(output_file, self.q_table, delimiter=',')
        if return_rewards:
            return rewards_list


# Estilo para os gráficos
plt.style.use('ggplot')
sns.set_theme(style="darkgrid")

# Função para preparar os dados para os gráficos com Seaborn
def prepare_data_for_seaborn(raw_data_dict, window_size=50):
    df_list = []
    
    for param_value, rewards in raw_data_dict.items():
        smoothed = moving_average(rewards, window_size)
        episodes = np.linspace(window_size//2, len(rewards)-window_size//2, len(smoothed))

        temp_df = pd.DataFrame({
            'episode': episodes,
            'reward': smoothed,
            'parameter': str(param_value)  
        })
        df_list.append(temp_df)
    
    return pd.concat(df_list)


# Criação dos diretórios caso não existam
os.makedirs('data', exist_ok=True)
os.makedirs('results', exist_ok=True)

# Inicialização do ambiente
env = gym.make("Taxi-v3", render_mode='ansi').env

# Teste Alpha
alphas = [0.01, 0.1, 0.6, 0.9]
results_alpha = {}
raw_results_alpha = {}

for alpha in alphas:
    print(f"\nTreinando com alpha={alpha}")
    
    # Usando o QLearning
    qlearn = QLearning(env, alpha=alpha, gamma=0.99, epsilon=0.7, epsilon_min=0.05, epsilon_dec=0.99, episodes=1000)
    rewards_qlearning = qlearn.train(f'data/qtable_alpha_{alpha}.csv', None, return_rewards=True)
    raw_results_alpha[alpha] = rewards_qlearning  
    smoothed_rewards = moving_average(rewards_qlearning, window_size=50)
    results_alpha[alpha] = smoothed_rewards
    
    # Usando o Sarsa
    sarsa = Sarsa(env, alpha=alpha, gamma=0.99, epsilon=0.7, epsilon_min=0.05, epsilon_dec=0.99, episodes=1000)
    rewards_sarsa = sarsa.train(f'data/sarsa_qtable_alpha_{alpha}.csv', return_rewards=True)
    raw_results_alpha[f'sarsa_{alpha}'] = rewards_sarsa  
    smoothed_rewards_sarsa = moving_average(rewards_sarsa, window_size=50)
    results_alpha[f'sarsa_{alpha}'] = smoothed_rewards_sarsa

# Gráfico para comparação de Alpha
plt.figure(figsize=(12, 7))
for alpha, rewards in raw_results_alpha.items():
    plt.plot(rewards, alpha=0.2, label=f"{alpha} - QLearning" if "sarsa" not in str(alpha) else f"{alpha} - Sarsa")
    
    smoothed = results_alpha[alpha]
    window_size = 50
    x_smoothed = np.linspace(window_size//2, len(rewards)-window_size//2, len(smoothed))
    plt.plot(x_smoothed, smoothed, label=f"{alpha} smoothed - QLearning" if "sarsa" not in str(alpha) else f"{alpha} smoothed - Sarsa", linewidth=2.5)

plt.xlabel('Episodes', fontsize=12)
plt.ylabel('Cumulative Reward', fontsize=12)
plt.title('Alpha - Recompensa acumulada por episódio (QLearning vs Sarsa)', fontsize=14)
plt.legend(fontsize=10)
plt.tight_layout()
# Salva o gráfico
plt.savefig('results/comparacao_alpha.jpg', dpi=300)
plt.close()

# Teste Gamma
gammas = [0.8, 0.9, 0.99, 1.0]
results_gamma = {}
raw_results_gamma = {}

for gamma in gammas:
    print(f"\nTreinando com gamma={gamma}")
    
    # Usando o QLearning
    qlearn = QLearning(env, alpha=0.1, gamma=gamma, epsilon=0.7, epsilon_min=0.05, epsilon_dec=0.99, episodes=1000)
    rewards_qlearning = qlearn.train(f'data/qtable_gamma_{gamma}.csv', None, return_rewards=True)
    raw_results_gamma[gamma] = rewards_qlearning  
    smoothed_rewards = moving_average(rewards_qlearning, window_size=50)
    results_gamma[gamma] = smoothed_rewards
    
    # Usando o Sarsa
    sarsa = Sarsa(env, alpha=0.1, gamma=gamma, epsilon=0.7, epsilon_min=0.05, epsilon_dec=0.99, episodes=1000)
    rewards_sarsa = sarsa.train(f'data/sarsa_qtable_gamma_{gamma}.csv', return_rewards=True)
    raw_results_gamma[f'sarsa_{gamma}'] = rewards_sarsa  
    smoothed_rewards_sarsa = moving_average(rewards_sarsa, window_size=50)
    results_gamma[f'sarsa_{gamma}'] = smoothed_rewards_sarsa

# Gráfico para comparação de Gamma
plt.figure(figsize=(12, 7))
for gamma, rewards in raw_results_gamma.items():
    plt.plot(rewards, alpha=0.2, label=f"{gamma} - QLearning" if "sarsa" not in str(gamma) else f"{gamma} - Sarsa")
    
    smoothed = results_gamma[gamma]
    window_size = 50
    x_smoothed = np.linspace(window_size//2, len(rewards)-window_size//2, len(smoothed))
    plt.plot(x_smoothed, smoothed, label=f"{gamma} smoothed - QLearning" if "sarsa" not in str(gamma) else f"{gamma} smoothed - Sarsa", linewidth=2.5)

plt.xlabel('Episodes', fontsize=12)
plt.ylabel('Cumulative Reward', fontsize=12)
plt.title('Gamma - Recompensa acumulada por episódio (QLearning vs Sarsa)', fontsize=14)
plt.legend(fontsize=10)
plt.tight_layout()
# Salva o gráfico
plt.savefig('results/comparacao_gamma.jpg', dpi=300)
plt.close()

# Teste Epsilon
epsilons = [0.1, 0.2, 0.5, 0.9]
results_epsilon = {}
raw_results_epsilon = {}

for epsilon in epsilons:
    print(f"\nTreinando com epsilon={epsilon}")
    
    # Usando o QLearning
    qlearn = QLearning(env, alpha=0.1, gamma=0.99, epsilon=epsilon, epsilon_min=0.05, epsilon_dec=0.99, episodes=1000)
    rewards_qlearning = qlearn.train(f'data/qtable_epsilon_{epsilon}.csv', None, return_rewards=True)
    raw_results_epsilon[epsilon] = rewards_qlearning  
    smoothed_rewards = moving_average(rewards_qlearning, window_size=50)
    results_epsilon[epsilon] = smoothed_rewards
    
    # Usando o Sarsa
    sarsa = Sarsa(env, alpha=0.1, gamma=0.99, epsilon=epsilon, epsilon_min=0.05, epsilon_dec=0.99, episodes=1000)
    rewards_sarsa = sarsa.train(f'data/sarsa_qtable_epsilon_{epsilon}.csv', return_rewards=True)
    raw_results_epsilon[f'sarsa_{epsilon}'] = rewards_sarsa  
    smoothed_rewards_sarsa = moving_average(rewards_sarsa, window_size=50)
    results_epsilon[f'sarsa_{epsilon}'] = smoothed_rewards_sarsa

# Gráfico para comparação de Epsilon
plt.figure(figsize=(12, 7))
for epsilon, rewards in raw_results_epsilon.items():
    plt.plot(rewards, alpha=0.2, label=f"{epsilon} - QLearning" if "sarsa" not in str(epsilon) else f"{epsilon} - Sarsa")
    
    smoothed = results_epsilon[epsilon]
    window_size = 50
    x_smoothed = np.linspace(window_size//2, len(rewards)-window_size//2, len(smoothed))
    plt.plot(x_smoothed, smoothed, label=f"{epsilon} smoothed - QLearning" if "sarsa" not in str(epsilon) else f"{epsilon} smoothed - Sarsa", linewidth=2.5)

plt.xlabel('Episodes', fontsize=12)
plt.ylabel('Cumulative Reward', fontsize=12)
plt.title('Epsilon - Recompensa acumulada por episódio (QLearning vs Sarsa)', fontsize=14)
plt.legend(fontsize=10)
plt.tight_layout()
# Salva o gráfico
plt.savefig('results/comparacao_epsilon.jpg', dpi=300)
plt.close()
