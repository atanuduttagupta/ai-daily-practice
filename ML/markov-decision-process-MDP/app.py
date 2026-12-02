"""Streamlit dashboard for the MDP inventory replenishment case study.

Run: streamlit run app.py
"""

import streamlit as st
from main import (
    CAPACITY, DEMAND_PMF, PRICE, UNIT_COST, FIXED_ORDER_COST,
    HOLDING_COST, STOCKOUT_PENALTY, GAMMA,
    build_mdp, value_iteration, simulate,
)

st.set_page_config(page_title="MDP Inventory Replenishment", page_icon="📦", layout="wide")

st.title("📦 From Uncertain Demand to Smarter Inventory Decisions")
st.subheader("An MDP case study: finding a profit-maximising weekly ordering policy")
st.write(
    "A retailer must decide how many units to order each week. Order too little and "
    "sales are lost; order too much and money is tied up in unsold stock. "
    "This dashboard explores the decision using a Markov Decision Process (MDP)."
)

with st.sidebar:
    st.header("Simulation settings")
    gamma = st.slider("Discount factor (γ)", 0.0, 0.99, float(GAMMA), 0.01)
    episodes = st.slider("Simulated years", 50, 1000, 300, 50)
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=0)
    run_button = st.button("Run simulation", type="primary", use_container_width=True)

P, R, valid = build_mdp()
V, optimal_policy, Q = value_iteration(P, R, valid, gamma)

st.header("1. Business model")
cols = st.columns(4)
cols[0].metric("Shelf capacity", f"{CAPACITY} units")
cols[1].metric("Selling price", f"${PRICE:.2f} / unit")
cols[2].metric("Unit purchase cost", f"${UNIT_COST:.2f}")
cols[3].metric("Discount factor", f"{gamma:.2f}")

with st.expander("Explore the five components of this MDP"):
    st.markdown(
        f"""
        | Component | Meaning in this business problem |
        |---|---|
        | **States (S)** | Stock on hand, from 0 to {CAPACITY} units |
        | **Actions (A)** | Units to order, from 0 to {CAPACITY} |
        | **Transitions P(s'\|s,a)** | Probability of next week's stock after demand |
        | **Rewards R(s,a)** | Weekly profit after sales and inventory costs |
        | **Discount factor γ** | Importance assigned to future weekly profit |

        **Markov property:** current stock and the chosen action are sufficient to
        determine the distribution of next week's stock.

        Demand probabilities for demand levels 0–6: {[
            round(float(p), 2) for p in DEMAND_PMF
        ]}

        Fixed order cost: ${FIXED_ORDER_COST:.2f} · Holding cost: ${HOLDING_COST:.2f}
        per leftover unit · Stockout penalty: ${STOCKOUT_PENALTY:.2f} per unmet unit.
        """
    )

st.header("2. Optimal ordering policy")
st.write(
    "Value iteration applies the Bellman optimality update repeatedly. "
    "For each stock level, it chooses the valid order with the highest expected "
    "discounted long-run value."
)
policy_rows = [
    {
        "Current stock": stock,
        "Optimal units to order": int(action),
        "Stock after ordering": stock + int(action),
        "Expected value V(s)": round(float(V[stock]), 2),
    }
    for stock, action in enumerate(optimal_policy)
]
left, right = st.columns([1.3, 1])
with left:
    st.dataframe(policy_rows, use_container_width=True, hide_index=True)
with right:
    st.markdown("**Optimal order by current stock**")
    st.bar_chart(
        {"Units to order": [int(a) for a in optimal_policy]},
        x_label="Current stock (units)",
        y_label="Units to order",
    )
    st.caption("This may reveal an (s, S) policy: reorder at low stock up to a target.")

st.header("3. Effect of the discount factor")
st.write(
    "A myopic manager (γ = 0) considers only this week's reward. "
    "A higher discount factor gives more weight to future profits."
)
gamma_rows = []
for g in (0.0, 0.5, 0.95, 0.99):
    _, policy, _ = value_iteration(P, R, valid, g)
    gamma_rows.append({
        "Discount factor (γ)": g,
        "Order-up-to levels by current stock": [
            int(s + a) for s, a in enumerate(policy)
        ],
    })
st.dataframe(gamma_rows, use_container_width=True, hide_index=True)

st.header("4. Simulate and compare five policies")
st.write(
    "Each simulated episode represents 52 weeks. Compare average weekly profit "
    "for simple rules and the policy computed by value iteration."
)

def build_policies(optimal):
    return {
        "Never order": lambda stock: 0,
        "Order 3 every week": lambda stock: 3,
        "Fill the shelf": lambda stock: CAPACITY - stock,
        "Rule of thumb (reorder to 5)": lambda stock: 5 - stock if stock <= 2 else 0,
        "Optimal (value iteration)": lambda stock: int(optimal[stock]),
    }

if "show_results" not in st.session_state:
    st.session_state.show_results = True
if run_button:
    st.session_state.show_results = True

if st.session_state.show_results:
    results = []
    with st.spinner("Simulating inventory strategies..."):
        for name, policy in build_policies(optimal_policy).items():
            mean, standard_error = simulate(
                policy, episodes=int(episodes), seed=int(seed)
            )
            results.append({
                "Policy": name,
                "Average weekly profit ($)": round(float(mean), 2),
                "Standard error ($)": round(float(standard_error), 2),
            })

    best = max(results, key=lambda item: item["Average weekly profit ($)"])
    a, b = st.columns(2)
    a.metric("Best simulated policy", best["Policy"])
    b.metric("Highest average weekly profit", f"${best['Average weekly profit ($)']:.2f}")
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.bar_chart(
        {
            row["Policy"]: row["Average weekly profit ($)"]
            for row in results
        },
        x_label="Policy",
        y_label="Average weekly profit ($)",
    )
    st.caption(
        f"{int(episodes):,} simulated years · 52 weeks per year · random seed {int(seed)}. "
        "Change the seed or episode count to explore simulation variability."
    )

st.header("5. What does this teach us?")
st.info(
    "Once a business decision is expressed as an MDP—with states, actions, "
    "transitions and rewards—value iteration can compute an optimal policy "
    "rather than relying only on an informal rule of thumb."
)

with st.expander("Assumptions and limitations"):
    st.markdown(
        """
        - One product and a small shelf capacity.
        - Demand follows the probability distribution defined in `main.py`.
        - Orders arrive immediately; there is no delivery delay.
        - Prices, costs and demand probabilities are illustrative.
        - The transition and reward model is assumed to be known.
        - Real inventory problems may involve many products, lead times and
          estimated demand distributions.
        """
    )

st.caption("Built with Python, NumPy, Gymnasium and Streamlit · MDP planning with value iteration")
