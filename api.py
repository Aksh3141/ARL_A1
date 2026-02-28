"""
AIL 841 Assignment 1 - Question 2: Approximate Policy Iteration
Implements API with:
  1. Linear Function Approximator
  2. Neural Network Function Approximator
  3. Neural Network with Target Network
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import os
import torch
import torch.nn as nn
import torch.optim as optim
from general_env import TreasureHunt

os.makedirs('plots_part2', exist_ok=True)
os.makedirs('gifs_part2', exist_ok=True)

locations2 = {
    'ship': [(0, 0)],
    'land': [
        (2, 0), (2, 1), (3, 1),
        (0, 5), (0, 6), (1, 5)
    ],
    'fort': [(6, 6)],
    'pirate': [(3, 4), (5, 3)],
    'treasure': [(3, 0), (1, 6)]
}

GAMMA = 0.95
NUM_ITERATIONS = 100
DATASET_SIZE = 1000
NUM_TEST_EPISODES = 5
SEEDS = [42, 123, 7, 0]


# State Feature Representation

def get_features(state, env):
    """One-hot encode the state index into a feature vector of size num_states."""
    phi = np.zeros(env.num_states, dtype=np.float32)
    phi[state] = 1.0
    return phi


# Random Policy
class RandomPolicy:
    def __init__(self, num_actions):
        self.num_actions = num_actions

    def get_action(self, state):
        return np.random.randint(self.num_actions)


# Data Collection

def rollout_q_estimate(env, state, action, policy, gamma, max_steps=200):
    env.state = state
    next_state, reward, done, _ = env.step(action)
    q_val = reward

    discount = gamma
    current_state = next_state

    for _ in range(max_steps):
        if done:
            break
        env.state = current_state
        a_next = policy.get_action(current_state)
        current_state, r, done, _ = env.step(a_next)
        q_val += discount * r
        discount *= gamma

    return q_val


def collect_dataset(env, policy, dataset_size, gamma):
    """
    Collect (state, action, Q_target) tuples.

    For each sample:
      1. Sample horizon h ~ Geometric(1 - gamma): P(h) = (1-gamma) * gamma^h
         This ensures the roll-in depth is sampled from the discounted
         state visitation distribution d_gamma(s).
      2. Roll-in: from a random start state, follow current policy for exactly h steps
         to reach state s.
      3. For each action a, estimate Q(s, a) via Monte Carlo rollout.
      4. Store (s, a, Q(s, a)) in the dataset.
    """
    dataset = []

    for _ in range(dataset_size):
        # Step 1: sample roll-in horizon from geometric distribution
        # numpy geometric is 1-indexed, subtract 1 to get h in {0, 1, 2, ...}
        h = np.random.geometric(p=(1 - gamma)) - 1

        # Step 2: roll-in for exactly h steps
        env.reset()
        env.state = np.random.randint(env.num_states - 2)
        for _ in range(h):
            action = policy.get_action(env.state)
            _, _, done, _ = env.step(action)
            if done:
                # reset and continue rolling in from a new random state
                env.reset()
                env.state = np.random.randint(env.num_states - 2)

        s = env.state

        # Step 3 & 4: rollout for each action and store
        for a in range(env.num_actions):
            q_val = rollout_q_estimate(env, s, a, policy, gamma)
            dataset.append((s, a, q_val))

    return dataset


# Testing

def test_policy(policy):
    test_env = TreasureHunt(locations2, n=7, is_testing=True)
    total_rewards = []
    total_treasures = 0

    for _ in range(NUM_TEST_EPISODES):
        state = test_env.reset()
        ep_reward = 0
        done = False
        while not done:
            action = policy.get_action(state)
            state, reward, done, info = test_env.step(action)
            ep_reward += reward
            if info['treasure_obtained']:
                total_treasures += 1
        total_rewards.append(ep_reward)

    return np.mean(total_rewards), total_treasures



# 1. Linear Function Approximator

class LinearQFunction:
    def __init__(self, feature_dim, num_actions):
        self.num_actions = num_actions
        self.feature_dim = feature_dim
        self.W = np.zeros((num_actions, feature_dim), dtype=np.float32)

    def predict(self, phi):
        return self.W @ phi

    def get_action(self, state, env):
        phi = get_features(state, env)
        return int(np.argmax(self.predict(phi)))

    def train(self, dataset, env):
        """Closed-form least squares fit per action."""
        for a in range(self.num_actions):
            samples = [(s, q) for (s, act, q) in dataset if act == a]
            if len(samples) == 0:
                continue
            X = np.array([get_features(s, env) for (s, _) in samples])
            y = np.array([q for (_, q) in samples])
            self.W[a] = np.linalg.lstsq(X, y, rcond=None)[0]

    def get_v_norm(self, env):
        V = np.zeros(env.num_states)
        for s in range(env.num_states):
            phi = get_features(s, env)
            V[s] = np.max(self.predict(phi))
        return np.linalg.norm(V)


class LinearPolicy:
    def __init__(self, q_fn, env):
        self.q_fn = q_fn
        self.env = env

    def get_action(self, state):
        return self.q_fn.get_action(state, self.env)


def run_linear_api(seed):
    np.random.seed(seed)
    env = TreasureHunt(locations2, n=7, is_testing=False)

    q_fn = LinearQFunction(feature_dim=env.num_states, num_actions=env.num_actions)
    policy = RandomPolicy(env.num_actions)

    avg_q_targets, mean_rewards, v_norms, total_treasures_list = [], [], [], []

    for iteration in range(NUM_ITERATIONS):
        dataset = collect_dataset(env, policy, DATASET_SIZE, GAMMA)
        avg_q = np.mean([q for (_, _, q) in dataset])
        avg_q_targets.append(avg_q)

        q_fn.train(dataset, env)
        policy = LinearPolicy(q_fn, env)

        mean_r, treasures = test_policy(policy)
        mean_rewards.append(mean_r)
        v_norms.append(q_fn.get_v_norm(env))
        total_treasures_list.append(treasures)

        print(f"  [Linear] Iter {iteration+1}/{NUM_ITERATIONS} | AvgQ={avg_q:.3f} | R={mean_r:.3f} | T={treasures}")

    return avg_q_targets, mean_rewards, v_norms, total_treasures_list, policy


# 2. Neural Network Q-function

class QNetwork(nn.Module):
    
    def __init__(self, input_dim, num_actions, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )

    def forward(self, x):
        return self.net(x)


class NeuralQFunction:
    
    def __init__(self, feature_dim, num_actions, lr=1e-3, epochs=10, batch_size=64):
        self.num_actions = num_actions
        self.feature_dim = feature_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.network = QNetwork(feature_dim, num_actions)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def predict(self, phi_tensor):
        self.network.eval()
        with torch.no_grad():
            return self.network(phi_tensor).numpy()

    def get_action(self, state, env):
        phi = torch.tensor(get_features(state, env))
        return int(np.argmax(self.predict(phi)))

    def train(self, dataset, env):
        self.network.train()
        X = torch.tensor(np.array([get_features(s, env) for (s, _, _) in dataset]))
        A = [a for (_, a, _) in dataset]
        Y = torch.tensor(np.array([q for (_, _, q) in dataset], dtype=np.float32))

        n = len(dataset)
        for _ in range(self.epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = idx[start:start + self.batch_size]
                x_batch = X[batch]
                y_batch = Y[batch]
                a_batch = [A[i] for i in batch]

                self.optimizer.zero_grad()
                q_all = self.network(x_batch)
                q_pred = q_all[torch.arange(len(batch)), a_batch]
                loss = self.loss_fn(q_pred, y_batch)
                loss.backward()
                self.optimizer.step()

    def get_v_norm(self, env):
        V = np.zeros(env.num_states)
        for s in range(env.num_states):
            phi = torch.tensor(get_features(s, env))
            V[s] = np.max(self.predict(phi))
        return np.linalg.norm(V)


class NeuralPolicy:
    def __init__(self, q_fn, env):
        self.q_fn = q_fn
        self.env = env

    def get_action(self, state):
        return self.q_fn.get_action(state, self.env)


def run_nn_api(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = TreasureHunt(locations2, n=7, is_testing=False)

    q_fn = NeuralQFunction(feature_dim=env.num_states, num_actions=env.num_actions)
    policy = RandomPolicy(env.num_actions)

    avg_q_targets, mean_rewards, v_norms, total_treasures_list = [], [], [], []

    for iteration in range(NUM_ITERATIONS):
        dataset = collect_dataset(env, policy, DATASET_SIZE, GAMMA)
        avg_q = np.mean([q for (_, _, q) in dataset])
        avg_q_targets.append(avg_q)

        q_fn.train(dataset, env)
        policy = NeuralPolicy(q_fn, env)

        mean_r, treasures = test_policy(policy)
        mean_rewards.append(mean_r)
        v_norms.append(q_fn.get_v_norm(env))
        total_treasures_list.append(treasures)

        print(f"  [NN] Iter {iteration+1}/{NUM_ITERATIONS} | AvgQ={avg_q:.3f} | R={mean_r:.3f} | T={treasures}")

    return avg_q_targets, mean_rewards, v_norms, total_treasures_list, policy



# 3. Neural Network with Target Network

class NeuralQFunctionWithTarget:
    """
    Main network trained every iteration.
    Target network hard-updated every target_update_freq iterations for stable targets.
    """
    def __init__(self, feature_dim, num_actions, lr=1e-3, epochs=10,
                 batch_size=64, target_update_freq=5):
        self.num_actions = num_actions
        self.feature_dim = feature_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.iteration = 0

        self.network = QNetwork(feature_dim, num_actions)
        self.target_network = QNetwork(feature_dim, num_actions)
        self.target_network.load_state_dict(self.network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def predict(self, phi_tensor):
        self.network.eval()
        with torch.no_grad():
            return self.network(phi_tensor).numpy()

    def get_action(self, state, env):
        phi = torch.tensor(get_features(state, env))
        return int(np.argmax(self.predict(phi)))

    def train(self, dataset, env):
        self.network.train()
        self.iteration += 1

        X = torch.tensor(np.array([get_features(s, env) for (s, _, _) in dataset]))
        A = [a for (_, a, _) in dataset]
        Y = torch.tensor(np.array([q for (_, _, q) in dataset], dtype=np.float32))

        n = len(dataset)
        for _ in range(self.epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = idx[start:start + self.batch_size]
                x_batch = X[batch]
                y_batch = Y[batch]
                a_batch = [A[i] for i in batch]

                self.optimizer.zero_grad()
                q_all = self.network(x_batch)
                q_pred = q_all[torch.arange(len(batch)), a_batch]
                loss = self.loss_fn(q_pred, y_batch)
                loss.backward()
                self.optimizer.step()

        if self.iteration % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.network.state_dict())

    def get_v_norm(self, env):
        V = np.zeros(env.num_states)
        for s in range(env.num_states):
            phi = torch.tensor(get_features(s, env))
            V[s] = np.max(self.predict(phi))
        return np.linalg.norm(V)


class NeuralTargetPolicy:
    def __init__(self, q_fn, env):
        self.q_fn = q_fn
        self.env = env

    def get_action(self, state):
        return self.q_fn.get_action(state, self.env)


def run_nn_target_api(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = TreasureHunt(locations2, n=7, is_testing=False)

    q_fn = NeuralQFunctionWithTarget(feature_dim=env.num_states, num_actions=env.num_actions)
    policy = RandomPolicy(env.num_actions)

    avg_q_targets, mean_rewards, v_norms, total_treasures_list = [], [], [], []

    for iteration in range(NUM_ITERATIONS):
        dataset = collect_dataset(env, policy, DATASET_SIZE, GAMMA)
        avg_q = np.mean([q for (_, _, q) in dataset])
        avg_q_targets.append(avg_q)

        q_fn.train(dataset, env)
        policy = NeuralTargetPolicy(q_fn, env)

        mean_r, treasures = test_policy(policy)
        mean_rewards.append(mean_r)
        v_norms.append(q_fn.get_v_norm(env))
        total_treasures_list.append(treasures)

        print(f"  [NN+Target] Iter {iteration+1}/{NUM_ITERATIONS} | AvgQ={avg_q:.3f} | R={mean_r:.3f} | T={treasures}")

    return avg_q_targets, mean_rewards, v_norms, total_treasures_list, policy


# Plotting
def plot_api_results(all_results, title, filename):
    """
    2x2 subplot figure for one API variant.
    Plots mean across all seeds with +-1 std shading.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    ax_q = axes[0, 0]
    ax_r = axes[0, 1]
    ax_v = axes[1, 0]
    ax_t = axes[1, 1]

    all_avg_q    = np.array([r[0] for r in all_results])
    all_mean_r   = np.array([r[1] for r in all_results])
    all_v_norm   = np.array([r[2] for r in all_results])
    all_treasure = np.array([r[3] for r in all_results])

    iters = np.arange(1, all_avg_q.shape[1] + 1)

    for ax, data, ylabel, title_str in [
        (ax_q, all_avg_q,    'Avg Q-value', 'Avg Q-value Target of Dataset'),
        (ax_r, all_mean_r,   'Mean Reward', 'Mean Total Reward (5 test episodes)'),
        (ax_v, all_v_norm,   '||V||_2',     'L2 Norm of Value Function'),
        (ax_t, all_treasure, 'Treasures',   'Total Treasures Collected (5 test episodes)'),
    ]:
        mean = data.mean(axis=0)
        std  = data.std(axis=0)
        ax.plot(iters, mean, linewidth=2, label='Mean')
        ax.fill_between(iters, mean - std, mean + std, alpha=0.3, label='+-1 std')
        ax.set_title(title_str)
        ax.set_xlabel('Iteration')
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join('plots_part2', filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: plots_part2/{filename}")


# GIF Generation
def generate_gif(policy, seed, label):
    try:
        env_gif = TreasureHunt(locations2, n=7, is_testing=True)
        gif_path = os.path.join('gifs_part2', f'api_{label}_seed{seed}.gif')
        env_gif.visualize_policy_execution(policy, path=gif_path)
        print(f"Saved GIF: {gif_path}")
    except Exception as e:
        print(f"GIF generation failed: {e}")


# Main
if __name__ == '__main__':

    # Linear API
    print("\n=== Linear Function Approximator ===")
    linear_results = []
    final_linear_policy = None
    for seed in SEEDS:
        print(f"\nSeed {seed}")
        avg_q, mean_r, v_norm, treasures, policy = run_linear_api(seed)
        linear_results.append((avg_q, mean_r, v_norm, treasures))
        if final_linear_policy is None:
            final_linear_policy = policy

    plot_api_results(linear_results, title='API - Linear Function Approximator', filename='api_linear.png')
    generate_gif(final_linear_policy, SEEDS[0], 'linear')

    # Neural Network API
    print("\n=== Neural Network Function Approximator ===")
    nn_results = []
    final_nn_policy = None
    for seed in SEEDS:
        print(f"\nSeed {seed}")
        avg_q, mean_r, v_norm, treasures, policy = run_nn_api(seed)
        nn_results.append((avg_q, mean_r, v_norm, treasures))
        if final_nn_policy is None:
            final_nn_policy = policy

    plot_api_results(nn_results, title='API - Neural Network Function Approximator', filename='api_nn.png')
    generate_gif(final_nn_policy, SEEDS[0], 'nn')

    # Neural Network with Target Network
    print("\nNeural Network with Target Network")
    nn_target_results = []
    final_nn_target_policy = None
    for seed in SEEDS:
        print(f"\nSeed {seed}")
        avg_q, mean_r, v_norm, treasures, policy = run_nn_target_api(seed)
        nn_target_results.append((avg_q, mean_r, v_norm, treasures))
        if final_nn_target_policy is None:
            final_nn_target_policy = policy

    plot_api_results(nn_target_results, title='API - Neural Network with Target Network', filename='api_nn_target.png')
    generate_gif(final_nn_target_policy, SEEDS[0], 'nn_target')