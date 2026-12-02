# P0 case study — Markov Decision Processes (MDPs): weekly inventory replenishment for a retailer

**Libraries:** Gymnasium (the standard reinforcement-learning environment interface) and NumPy. Free, no data to download, no API key.

## The business problem
Each week a shop decides how many units of a product to order. Order too little and sales are lost; order too much and money sits on the shelf. Demand is random. **What ordering rule maximizes long-run profit?** We model the shop as an MDP, solve it exactly with value iteration, then check the answer by simulating several ordering rules.

- **Input:** none to provide. Change the prices, costs and demand numbers at the top of `main.py` to experiment.
- **Output:** the optimal ordering policy, how it changes with the discount factor, and a simulated profit comparison of five policies.

## Run
```bash
pip install -r requirements.txt
python main.py
```
Needs Python 3.10 or newer. It runs in a few seconds.

## Theory
An **MDP** is the standard mathematical model of sequential decision-making under uncertainty. It has five parts:
- **States (S):** the situation the decision-maker sees (here, stock on hand, 0 to 10).
- **Actions (A):** the choices (units to order, 0 to 10).
- **Transitions P(s' | s, a):** the chance of landing in state s' after taking action a in state s. Here the randomness comes from weekly demand.
- **Rewards R(s, a):** the immediate payoff (weekly profit: sales minus ordering, holding and stockout costs).
- **Discount factor gamma (0 to 1):** how much future rewards count. gamma = 0 means "only this week"; close to 1 means "think long-term".

The **Markov property** says the future depends only on the current state and action, not on the full history. That is why "current stock" is enough information to decide.

A **policy** is a rule that maps each state to an action. The **value function V(s)** is the total discounted profit expected from state s if you follow a given policy; **Q(s, a)** is the same but after first taking action a. The best possible values satisfy the **Bellman optimality equation**:

`V*(s) = max over a of [ R(s,a) + gamma * sum over s' of P(s'|s,a) * V*(s') ]`

**Value iteration** solves it by applying that update over and over until the numbers stop changing, then picking the best action in each state. **Policy iteration** alternates between evaluating a policy and improving it. Both need the model (P and R) to be known; this is called **planning**.

**Planning vs learning:** in real life you often don't know P. **Reinforcement learning** learns a good policy from experience instead (the next topic, Q-learning, does this for a table like this one; deep RL scales it to huge state spaces). **Gymnasium** is the standard interface (`reset()` and `step()` returning observation, reward, terminated, truncated) that RL libraries such as Stable-Baselines3 train against. The `InventoryEnv` class here follows it.

**Limits:** the number of states can explode (the "curse of dimensionality"); if the state is only partly observed you need POMDPs; and the answer is only as good as the model of the business.

**Where MDPs show up in AI and business:** inventory control, dynamic pricing, marketing and retention offers, ad bidding, robotics and games. **RLHF** (aligning LLMs) treats text generation as an MDP where each token is an action, and an **agent** choosing tools step by step is acting in an MDP-like loop.

## What the output shows (one run)
**Optimal policy (gamma = 0.95):** if stock is 0, 1 or 2, order enough to bring it up to 6; if stock is 3 or more, order nothing. This is the classic **(s, S) policy**: a reorder point and an order-up-to level.

**The discount factor matters:** the "order up to" level at low stock was 3 for a myopic manager (gamma = 0), 4 at gamma = 0.5, 6 at gamma = 0.95 and 7 at gamma = 0.99. Caring more about the future leads to bigger, less frequent orders, because the fixed cost of placing an order is spread over more weeks.

**Simulated average weekly profit** (300 simulated years of 52 weeks each):
| Policy | Avg weekly profit |
|---|---|
| never order | -8.40 |
| order 3 every week | 6.44 |
| fill the shelf every week | 4.32 |
| rule of thumb: if stock <= 2, order up to 5 | 10.10 |
| optimal (value iteration) | 10.37 |

- The optimal policy beat every other rule, and a sensible rule of thumb came within about 3% of it.
- Naive rules such as "fill the shelf" lose money to holding costs.

**Be careful:** this is a deliberately simple model. The prices, costs and demand are made up; orders arrive instantly (no delivery delay); there is one product and a tiny state space. Real inventory problems need lead times, many products and an estimated demand distribution, which is where learning methods come in.

## Try these
1. Set `FIXED_ORDER_COST = 0` and see how the policy changes (it should order small amounts more often).
2. Raise demand (shift `DEMAND_PMF`) or the stockout penalty and watch the order-up-to level move.
3. Add a one-week delivery delay (the state must now include the order on its way).
4. Learn the same policy *without* knowing `P`, using Q-learning (the next topic).
5. Train `DQN` from Stable-Baselines3 on `InventoryEnv` and compare with the exact answer.

## Likely interview questions
- What are the components of an MDP? What does the Markov property mean?
- What is the Bellman equation? How does value iteration work?
- What does the discount factor do? When would you use RL instead of planning?

## One thing learned
Once a business decision is written as an MDP, the best policy can be computed rather than guessed, and it takes a simple, explainable shape: reorder when stock falls to a threshold, up to a target.
