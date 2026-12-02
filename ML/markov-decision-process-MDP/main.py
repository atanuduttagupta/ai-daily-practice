"""
P0 case study - Markov Decision Processes (MDPs): weekly inventory replenishment for a retailer
Libraries: Gymnasium (the standard reinforcement-learning environment interface) + NumPy.

Business problem: every week a shop decides how many units of a product to order. Order too little
and sales are lost; order too much and money is tied up in stock. Demand is random. What ordering
rule maximizes long-run profit?

We model it as an MDP (state = stock on hand, action = units to order, reward = weekly profit),
solve it exactly with value iteration, then check the answer by simulating policies in a
Gymnasium environment.

Setup:  pip install -r requirements.txt
Run:    python main.py        (no data to download, no API key)
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

CAPACITY = 10                                              # shelf holds at most 10 units
DEMAND_PMF = np.array([0.05, 0.15, 0.25, 0.25, 0.15, 0.10, 0.05])   # P(demand = 0..6 units per week)
PRICE, UNIT_COST, FIXED_ORDER_COST = 10.0, 4.0, 5.0        # revenue per unit, cost per unit, cost per order placed
HOLDING_COST, STOCKOUT_PENALTY = 1.0, 3.0                  # per unit left over, per unit of unmet demand
GAMMA = 0.95                                               # discount factor: how much future profit counts
N_S = N_A = CAPACITY + 1                                   # states 0..10 units; actions: order 0..10 units


def weekly_profit(stock_after_order: int, ordered: int, demand: int) -> tuple[float, int]:
    """One week of the business. Returns (profit, next week's starting stock)."""
    sold = min(demand, stock_after_order)
    left = stock_after_order - sold
    profit = (PRICE * sold - UNIT_COST * ordered - FIXED_ORDER_COST * (ordered > 0)
              - HOLDING_COST * left - STOCKOUT_PENALTY * (demand - sold))
    return profit, left


# ----------------------------------------------------------- the MDP as arrays
def build_mdp():
    """P[a, s, s'] = chance of moving from stock s to s' when ordering a; R[s, a] = expected profit."""
    P = np.zeros((N_A, N_S, N_S))
    R = np.zeros((N_S, N_A))
    valid = np.zeros((N_S, N_A), dtype=bool)
    for s in range(N_S):
        for a in range(N_A):
            if s + a > CAPACITY:
                continue                                   # cannot order more than fits on the shelf
            valid[s, a] = True
            for demand, p in enumerate(DEMAND_PMF):
                profit, nxt = weekly_profit(s + a, a, demand)
                P[a, s, nxt] += p
                R[s, a] += p * profit
    return P, R, valid


def value_iteration(P, R, valid, gamma, tol=1e-9):
    """Repeat the Bellman update V(s) = max_a [ R(s,a) + gamma * sum_s' P(s'|s,a) V(s') ] until it stops changing."""
    V = np.zeros(N_S)
    while True:
        Q = np.where(valid, R + gamma * np.einsum("ast,t->sa", P, V), -np.inf)
        V_new = Q.max(axis=1)
        if np.abs(V_new - V).max() < tol:
            return V_new, Q.argmax(axis=1), Q
        V = V_new


# ----------------------------------------------------------- Gymnasium environment
class InventoryEnv(gym.Env):
    """Same business, packaged in the standard Gymnasium interface, so any RL library could train on it."""

    def __init__(self, episode_weeks: int = 52):
        self.observation_space = spaces.Discrete(N_S)
        self.action_space = spaces.Discrete(N_A)
        self.episode_weeks = episode_weeks

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.stock, self.week = 0, 0
        return self.stock, {}

    def step(self, action):
        ordered = int(min(action, CAPACITY - self.stock))  # ignore orders that would overflow the shelf
        demand = int(self.np_random.choice(len(DEMAND_PMF), p=DEMAND_PMF))
        profit, self.stock = weekly_profit(self.stock + ordered, ordered, demand)
        self.week += 1
        return self.stock, profit, False, self.week >= self.episode_weeks, {}


def simulate(policy, episodes=300, seed=0):
    """Average weekly profit of a policy (a function stock -> units to order) over many simulated years."""
    env = InventoryEnv()
    totals = []
    for ep in range(episodes):
        stock, _ = env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            stock, profit, _, done, _ = env.step(policy(stock))
            total += profit
        totals.append(total / env.episode_weeks)
    return np.mean(totals), np.std(totals) / np.sqrt(episodes)


def main():
    P, R, valid = build_mdp()
    V, optimal, Q = value_iteration(P, R, valid, GAMMA)
    assert np.abs(V - np.where(valid, Q, -np.inf).max(axis=1)).max() < 1e-6      # Bellman check

    print("=== 1) The optimal ordering policy (value iteration, gamma = 0.95) ===")
    print("stock on hand : " + " ".join(f"{s:>2}" for s in range(N_S)))
    print("units to order: " + " ".join(f"{a:>2}" for a in optimal))
    print("order up to   : " + " ".join(f"{s + a:>2}" for s, a in enumerate(optimal)))
    print("Look for the pattern: when stock is low, order enough to restock to a fixed target level;")
    print("when stock is high, order nothing (this is the classic '(s, S)' inventory policy).\n")

    print("=== 2) Does the policy depend on how much the future matters? ===")
    for gamma in (0.0, 0.5, 0.95, 0.99):
        _, pol, _ = value_iteration(P, R, valid, gamma)
        print(f"gamma = {gamma:<4}: order-up-to levels by stock = {[int(s + a) for s, a in enumerate(pol)]}")
    print("gamma = 0 is a myopic manager who only cares about this week.\n")

    print("=== 3) Simulate policies for 300 simulated years of 52 weeks each ===")
    policies = {
        "never order": lambda s: 0,
        "order 3 every week": lambda s: 3,
        "fill the shelf (order up to 10)": lambda s: CAPACITY - s,
        "rule of thumb: if stock<=2, order up to 5": lambda s: 5 - s if s <= 2 else 0,
        "optimal (from value iteration)": lambda s: int(optimal[s]),
    }
    print(f"{'policy':<44}{'avg weekly profit':>20}")
    for name, pol in policies.items():
        mean, se = simulate(pol)
        print(f"{name:<44}{mean:>13.2f} +/- {se:.2f}")
    print("\n(+/- is the standard error over the simulated years.)")


if __name__ == "__main__":
    main()
