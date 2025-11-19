import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from QLearning import QLearning
from SARSA import SARSA

# 1) Cria diretórios data/ e plots/
os.makedirs("data", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# 2) Funções de treinamento
def run_qlearning(env, alpha, gamma, epsilon, episodes):
    agent = QLearning(env, alpha, gamma, epsilon, episodes)
    rewards = agent.train("data/qtable_cliff_qlearning.csv",
                          plotFile="plots/qlearning")
    return rewards

def run_sarsa(env, alpha, gamma, epsilon, episodes):
    agent = SARSA(env, alpha, gamma, epsilon, episodes)
    rewards = agent.train("data/qtable_cliff_sarsa.csv",
                          plotFile="plots/sarsa")
    return rewards

# 3) Função para testar comportamento (render_mode human)
def run_episode(q_table_path):
    env_r = gym.make("CliffWalking-v1", render_mode="human")
    q_table = np.loadtxt(q_table_path, delimiter=',')
    state, _ = env_r.reset()
    total_reward = 0
    actions = 0

    done = False
    while not done:
        action = int(np.argmax(q_table[state]))
        state, reward, done, truncated, _ = env_r.step(action)
        total_reward += reward
        actions += 1
        env_r.render()

    print(f"Actions taken: {actions}, Total reward: {total_reward}")
    env_r.close()

# 4) Função de média móvel para suavizar as curvas
def rolling_average(x, window=50):
    return np.convolve(x, np.ones(window)/window, mode='valid')

if __name__ == "__main__":
    # Parâmetros comuns
    alpha, gamma = 0.1, 0.99
    episodes = 1000

    # --- 4.1) Treinar com ε‑greedy (ε=0.1) ---
    eps_greedy = 0.1
    env_train = gym.make("CliffWalking-v1")
    rewards_q = run_qlearning(env_train, alpha, gamma, eps_greedy, episodes)
    rewards_s = run_sarsa(   env_train, alpha, gamma, eps_greedy, episodes)

    # Gráfico não suavizado (recompensa por episódio)
    plt.figure(figsize=(10,6))
    plt.plot(rewards_q, label='Q-Learning', alpha=0.6)
    plt.plot(rewards_s, label='SARSA',      alpha=0.6)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Reward per Episode (ε=0.1)')
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/cliff_raw_rewards_eps01.png", dpi=200)
    plt.close()

    # Gráfico suavizado (rolling average = 50)
    avg_q = rolling_average(rewards_q, window=50)
    avg_s = rolling_average(rewards_s, window=50)
    plt.figure(figsize=(8,4))
    plt.plot(avg_s, label='SARSA',      color='C0')
    plt.plot(avg_q, label='Q-Learning', color='C1')
    plt.xlabel('Episode')
    plt.ylabel('Reward (50-ep rolling avg)')
    plt.title('SARSA vs Q‑Learning (ε‑greedy) 50‑ep MA')
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/cliff_eps01_rolling50.png", dpi=200)
    plt.close()

    # --- 4.2) Treinar com puro greedy (ε=0.0) ---
    eps_greedy = 0.0
    rewards_q_g = run_qlearning(env_train, alpha, gamma, eps_greedy, episodes)
    rewards_s_g = run_sarsa(   env_train, alpha, gamma, eps_greedy, episodes)

    # Gráfico suavizado puro greedy
    avg_qg = rolling_average(rewards_q_g, window=50)
    avg_sg = rolling_average(rewards_s_g, window=50)
    plt.figure(figsize=(8,4))
    plt.plot(avg_sg, label='SARSA',      color='C0')
    plt.plot(avg_qg, label='Q-Learning', color='C1')
    plt.xlabel('Episode')
    plt.ylabel('Reward (50-ep rolling avg)')
    plt.title('SARSA vs Q‑Learning (greedy) 50‑ep MA')
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/cliff_greedy_rolling50.png", dpi=200)
    plt.close()

    # --- 5) Mostrar comportamento em um episódio renderizado ---
    print("\n=== Executando episódio com Q-Learning ===")
    run_episode("data/qtable_cliff_qlearning.csv")
    print("\n=== Executando episódio com SARSA ===")
    run_episode("data/qtable_cliff_sarsa.csv")
