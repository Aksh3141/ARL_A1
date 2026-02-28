import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from general_env import TreasureHunt 

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

os.makedirs('plots', exist_ok=True)
os.makedirs('gif', exist_ok=True)

locations1 = {
    'ship': [(0, 0)],
    'land': [(3,0),(3,1),(3,2),(4,2),(4,1),(5,2),(0,7),(0,8),(0,9),(1,7),(1,8),(2,7)],
    'fort': [(9, 9)],
    'pirate': [(4, 7), (8, 5)],
    'treasure': [(4, 0), (1, 9)]
}

class TabularPolicy:
    def __init__(self, policy_array):
        self.policy = policy_array

    def get_action(self, state):
        return int(self.policy[state])


def policy_evaluation_k_steps(V, policy, T, reward, gamma, k):
    num_states = len(V)
    for _ in range(k):
        V_new = np.zeros(num_states)
        for s in range(num_states):
            a = policy[s]
            V_new[s] = reward[s] + gamma * T[s, a] @ V
        V = V_new
    return V


def policy_improvement(V, T, reward, gamma):
    num_states, num_actions = T.shape[0], T.shape[1]
    Q = np.zeros((num_states, num_actions))
    for a in range(num_actions):
        Q[:, a] = reward + gamma * T[:, a, :] @ V
    return np.argmax(Q, axis=1)


def policy_iteration(env, gamma=0.95, k=1, V_init=0.0, max_iters=1000, tol=1e-6):
    num_states = env.num_states
    V = np.full(num_states, V_init, dtype=float)
    policy = np.random.randint(0, env.num_actions, size=num_states)
    T = env.T
    reward = env.reward
    V_norms = []

    for iteration in range(max_iters):
        V = policy_evaluation_k_steps(V, policy, T, reward, gamma, k)
        V_norms.append(np.linalg.norm(V))
        new_policy = policy_improvement(V, T, reward, gamma)

        if np.all(new_policy == policy):
            print(f"Converged at iteration {iteration + 1}")
            policy = new_policy
            break

        policy = new_policy

    return policy, V_norms


def run_experiments(seeds, k_values, gamma=0.95):
    results_zero = {k: [] for k in k_values}
    results_neg  = {k: [] for k in k_values}

    for seed in seeds:
        np.random.seed(seed)
        print(f"\n=== Seed {seed} ===")

        env = TreasureHunt(locations1, n=10, is_testing=True)
        for k in k_values:
            print(f"  k={k}, V_init=0  ...", end="", flush=True)
            _, norms_zero = policy_iteration(env, gamma=gamma, k=k, V_init=0.0)
            results_zero[k].append(norms_zero)

            print(f"  k={k}, V_init=-100 ...", end="", flush=True)
            _, norms_neg  = policy_iteration(env, gamma=gamma, k=k, V_init=-100.0)
            results_neg[k].append(norms_neg)

    return results_zero, results_neg


def plot_results(results, k_values, seeds, title, filename):
    num_seeds = len(seeds)
    fig, axes = plt.subplots(1, num_seeds, figsize=(6 * num_seeds, 5), sharey=False)
    if num_seeds == 1:
        axes = [axes]

    fig.suptitle(title, fontsize=14, fontweight='bold')

    for seed_idx, seed in enumerate(seeds):
        ax = axes[seed_idx]
        for k in k_values:
            norms = results[k][seed_idx]
            iterations = np.arange(1, len(norms) + 1)
            ax.plot(iterations, norms, label=f'k={k}', linewidth=2)

        ax.set_xlabel('Policy Improvement Step', fontsize=12)
        ax.set_ylabel('L2 norm of V', fontsize=12)
        ax.set_title(f'Seed {seed}', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join('plots', filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: plots/{filename}")


def generate_gif(env, policy_array, seed, gamma=0.95):
    try:
        wrapped_policy = TabularPolicy(policy_array)
        gif_path = os.path.join('gif', f'episode_seed{seed}_gamma{gamma}.gif')
        env.visualize_policy_execution(wrapped_policy, path=gif_path)
        print(f"Saved GIF: {gif_path}")
    except Exception as e:
        print(f"GIF generation failed for seed {seed}: {e}")


if __name__ == '__main__':
    SEEDS    = [42, 123, 7]
    K_VALUES = [1, 2, 4, 8, 16]
    GAMMA    = 0.95

    print("Running Policy Iteration experiments")
    print(f"Seeds: {SEEDS}, k-values: {K_VALUES}, gamma: {GAMMA}")

    results_zero, results_neg = run_experiments(SEEDS, K_VALUES, gamma=GAMMA)

    plot_results(
        results_zero, K_VALUES, SEEDS,
        title='Policy Iteration - V_init = 0 | L2 norm of V vs Policy Improvement Steps',
        filename='pi_vinit0.png'
    )

    plot_results(
        results_neg, K_VALUES, SEEDS,
        title='Policy Iteration - V_init = -100 | L2 norm of V vs Policy Improvement Steps',
        filename='pi_vinit_neg100.png'
    )

    print("\nGenerating GIFs ...")
    for seed in SEEDS:
        np.random.seed(seed)
        env = TreasureHunt(locations1, n=10, is_testing=True)
        policy, _ = policy_iteration(env, gamma=GAMMA, k=16, V_init=0.0)
        generate_gif(env, policy, seed, gamma=GAMMA)