# Causal Reinforcement Learning using the CARL framework

Can causal awareness improve agent training? This project leverages existing Causal RL frameworks to identify key environmental factors and explore how causal reasoning can optimize policy learning in the Gymnasium Taxi-v3 environment.

## Table of Contents

* [Abstract](#abstract)
* [Introduction](#introduction)
    * [Reinforcement Learning](#reinforcement-learning)
    * [What is Causality?](#what-is-causality)
    * [Gymnasium Taxi-v3 Environment](#the-gymnasium-taxi-v3-environment)
    * [Purpose of this project](#purpose-of-this-project)
* [The CARL Framework](#the-carl-framework)
* [Methods: Our Approach](#methods-our-approach)
    * [Step 1: Data Collection (RL for CD)](#step-1-data-collection-rl-for-cd)
    * [Inset: Baseline Q-Learning](#inset-baseline-q-learning)
    * [Step 2: Learning Causal Models (CD)](#step-2-learning-causal-models-cd)
    * [Step 3: Causal Learning Agent (RL using CD)](#step-3-causal-learning-agent-rl-using-cd)
* [Results](#results)
* [Conclusion](#conclusion)
* [Setup & Reproducibility](#setup--reproducibility)
* [References & Related Works](#references--related-works)
* [Authors](#authors)
* [Link to Github Repositoy](#link-to-github-repository)

## Abstract

This project explores how **causal information** can improve reinforcement learning by guiding exploration during policy learning. Using the Gymnasium Taxi environment, we implement a lightweight, CARL-inspired pipeline: (1) collect transition data with a baseline agent, (2) learn **action-conditioned causal models** via score-based causal discovery (Exact Search with a BIC score) on a compact relational state representation, and (3) use the learned models to build a causality-aware agent that applies **Causal-Based Action Selection (CBAS)**. The causal agent queries the learned reward distributions to avoid actions with a high probability of strong penalties and to prefer actions that are likely to lead to success. In a scientific comparison over multiple runs, the causality-aware agent achieves higher episodic returns earlier in training and oftentimes converges faster than a standard epsilon-greedy Q-learning baseline, indicating more efficient exploration. Overall, our results suggest that integrating learned causal models into action selection can meaningfully improve the policy learning process.

## Introduction
First of all, let's get to know the basic concepts which are necessary to get a full understanding of the objectives and methodology of this project.
<br>

### Reinforcement Learning

Reinforcement Learning is a subfield of machine learning where an **agent** learns to make decisions by interacting with an **environment**. The agent receives feedback in the form of **rewards** or penalties and aims to learn a strategy, or **policy**, that maximizes the cumulative reward over time.

#### The Markov Decision Process (MDP)
To study RL formally, we use the framework of a **Markov Decision Process**. An MDP is defined by a tuple $(S, A, P, R, \gamma)$:
* **$S$ (State Space):** The set of all possible situations the agent can be in (e.g., the taxi's location in the grid).
* **$A$ (Action Space):** The set of all possible moves the agent can take (e.g., North, South, Pickup).
* **$P$ (Transition Probability):** The probability that taking action $a$ in state $s$ will lead to state $s'$.
* **$R$ (Reward Function):** The immediate feedback received after transitioning from $s$ to $s'$ via action $a$.
* **$\gamma$ (Discount Factor):** A value between 0 and 1 that determines the importance of future rewards.
<br>


#### The Markov Property
A fundamental assumption in most RL tasks is the **Markov Property**. This principle states that:
> "The future is independent of the past, given the present."

In other words, the current state $s_t$ contains all the information necessary to make an optimal decision. The agent does not need to know the entire history of how it arrived at $s_t$ to predict the next state or reward.

<br>

#### Model-Based vs. Model-Free Reinforcement Learning

A major distinction in RL is whether the agent attempts to understand the "physics" of its environment or simply learns from experience.

* **Model-Free RL (e.g., Q-Learning):** The agent does not try to learn the environment's transition dynamics or reward function. Instead, it learns directly from trial and error, updating its value estimates based on the rewards it receives. It asks: *"What is the value of taking this action in this state?"*
* **Model-Based RL:** The agent builds an internal model of how the world works—specifically, it learns to predict the next state ($s'$) and the reward ($r$). This allows the agent to "plan" or simulate future trajectories without actually taking actions in the real environment.
<br>

#### Online vs. Offline Reinforcement Learning

Another critical distinction in how agents learn is the timing of data collection and policy improvement.

* **Online RL:** The agent learns "on the fly." it interacts with the environment, observes the results, and immediately updates its policy based on that experience. This allows the agent to adapt to changes but requires constant exploration.
* **Offline RL:** The agent learns from a fixed, pre-collected dataset of transitions. It does not interact with the environment during the learning phase. This is useful when real-world interaction is expensive or dangerous (e.g., autonomous driving or medical treatments).
<br>


#### Q-Learning
Q-Learning is a model-free, value-based algorithm used to find the optimal policy. It learns a **Q-value** (quality value) for every state-action pair, represented as $Q(s, a)$. This value estimates the total expected reward an agent can get starting from state $s$ and taking action $a$. 

The Q-values are updated using the **Bellman Equation**:
$$Q(s, a) \leftarrow Q(s, a) + \alpha [R + \gamma \max_{a'} Q(s', a') - Q(s, a)]$$

* **$\alpha$ (Learning Rate):** How much new information overrides old information.
* **$\epsilon$-greedy (Exploration vs. Exploitation):** To prevent getting stuck in local optima, the agent uses an "epsilon-greedy" strategy—mostly choosing the best-known action (exploitation) but occasionally choosing a random action (exploration) with probability $\epsilon$.

<br>

### What is Causality?

While the term "Causality" is often used colloquially, in the context of Reinforcement Learning, it requires a precise definition. Practically speaking, causality is the investigation of how multiple variables move together—specifically **why** they do so and how the system changes when we actively **intervene**.

#### 1. The Intuitive View: Cause and Effect
At its simplest, causality is a relationship where one event (the cause) contributes to the production of another event (the effect). 
> **Example:** If you strike a match (Cause), it creates a flame (Effect).

<br>

#### 2. Formalizing Causality: Pearl’s Causal Inference
To move beyond intuition, we use Judea Pearl’s framework to formalize the relationship between a cause ($X$) and an effect ($Y$). This relationship is defined by three primary rules:

* **Necessity:** $X$ is a *necessary* cause of $Y$. 
    > **Example:** Flipping the switch ($X$) is necessary for the light to turn on ($Y$). If you don't flip the switch, the room stays dark. $Y$ cannot happen without $X$.
* **Sufficiency:** $X$ is a *sufficient* cause of $Y$. 
    > **Example:** A heavy downpour ($X$) is sufficient to make the sidewalk wet ($Y$). While there are other ways to get the sidewalk wet (like a garden hose), the rain alone is enough to guarantee the effect.
* **Absence of Confounders:** There exists no other variable $Z$ such that $Z$ is a common cause of both $X$ and $Y$.
    > **Example:** You notice that on days people eat more ice cream ($X$), there are more sunburns ($Y$). However, ice cream doesn't cause sunburns. There is a third variable, **Sunny Weather** ($Z$), which causes *both* people to eat ice cream and people to get burned. In a causal model, we identify $Z$ as a "confounder" and realize there is no direct causal link between $X$ and $Y$.

<br>

#### 3. Causality in a Markov Decision Process Context
In Reinforcement Learning, we must consider how data is generated and what specific relations can be discovered. 

* **Temporal Order:** Data generation is sequential; at time $t$, given state $s_t$, an agent takes an action $a_t$, transitions to state $s_{t+1}$, and receives reward $r_{t+1}$. 
* **Direction of Causation:** Unlike traditional statistics where variables might occur at the same time, the flow of time in RL ensures that variables at $t+1$ cannot cause variables at time $t$.
* **Partial-Causal Models:** Because an agent can only actively change its **actions** (and not the environment's state directly), we refer to these as **partial-causal models**.

To make these relationships easy to track, we use a **Two-Slice Causal Dynamic Bayesian Networks**, also known as **CDBNs**. Think of this as a "two-slice" map of cause and effect:

1. **Slice 1 (Time $t$):** Represents the "Now"—the current state variables and the action taken.
2. **Slice 2 (Time $t+1$):** Represents the "Next"—how those current variables caused the new state and the reward.

<br>
<br>

<p align="center">
  <img src="dbnExampleImage.png" alt="Two-Slice CDBN Example" width="200">
  <br>
  <em>A visual representation of how variables at time t (parents) influence variables at time t+1 (children). We will get to the exact meaning of the variables in the following sections</em>
</p>

<br>
<br>

By identifying these "parent-child" relationships, the agent creates a **structural mask**. It learns which variables have causal implications on each other, and even more importantly, which variables are directly coorelated to the reward.

<br>

### The Gymnasium Taxi-v3 Environment

   The **Taxi-v3** environment is a classic "Toy Text" reinforcement learning problem. The agent acts as a taxi driver in a $5 \times 5$ grid world, tasked with navigating to a passenger's location, picking them up, and dropping them off at one of four designated color-coded locations.
   
   
   #### Goal
   The objective is to successfully deliver the passenger to their target destination in the minimum number of steps while avoiding illegal pickup or drop-off maneuvers. 
   
   #### Environment Demo
   
   <br>
   <br>
   
   <p align="center">
     <img src="taxiMain.gif" alt="Taxi-v3 Demo" width="400">
   </p>

   <br>
   <br>
   
   #### Action Space
   The agent has **6 discrete actions** available:
   * `0`: Move South
   * `1`: Move North
   * `2`: Move East
   * `3`: Move West
   * `4`: Pickup passenger
   * `5`: Drop off passenger
   
   #### Observation Space
   The state space is **Discrete(500)**. This number represents every possible combination of:
   * Taxi row coordinates (0-4)
   * Taxi column coordinates (0-4)
   * Passenger location index (0-4, where 4 is "inside taxi")
   * Destination location index (0-3)
   
   #### Initial state
   The initial state is sampled uniformly from the possible states where the passenger is neither at their destination nor inside the taxi.
   
   #### Rewards
   * `-1` for each step taken.
   * `+20` for a successful passenger drop-off.
   * `-10` for executing "pickup" or "drop-off" actions illegally.
   
   **Official Documentation:** [Gymnasium Taxi-v3](https://gymnasium.farama.org/environments/toy_text/taxi/)

   <br>
   
### Purpose of this Project

The goal of this project is to replicate findings on how causal information can optimize policy learning in the **Taxi-v3** environment. In particular, we seek to address the following core research questions:

> 1. **How can causal information help yield better results during the process of learning the best policy in an environment?**
> 2. **How does a causality-aware agent compare to an ordinary epsilon-greedy agent in terms of average reward and other valuable metrics?**


<br>

## The CARL Framework

This recently developed framework has essentially been the main inspiration for this project. "CARL" stands for **"Causality Aware Reinforcement Learning"** and introduces a framework for simultaneously learning and using causal models to speed-up the policy learning in online Markov decision process (MDP) settings.

<br>

### The Synergistic Approach
At its core, CARL operates through a synergistic loop that alternates between discovering the causal structure of the environment and using that structure to optimize the agent's policy. This relationship is visualized in the algorithm flow below:

<p align="center">
  <img src="carlCombAlg.png" alt="The CARL Framework Algorithm" width="600">
</p>

<br>

### How it Works: The Synergistic Loop

The CARL framework is built on three distinct operational phases that allow the agent to understand and exploit the causal structure of its environment:

* **RL for Causal Discovery (RL for CD):** In this stage, the agent's actions are not necessarily focused on maximizing reward, but on exploration. It selects actions specifically to gather diverse data transitions that are essential for learning high-quality causal models.
* **Causal Discovery (CD):** Using the data collected in the previous stage, the agent employs score-based causal algorithms to construct **Dynamic Bayesian Networks (DBNs)** for each possible action. These networks map out which state variables directly cause changes in others.
* **RL using Causal Discovery (RL using CD):** This is where the "knowledge" is applied. The agent uses the learned DBNs to filter out noise, selecting better actions and performing more accurate Q-value updates by focusing only on causal drivers.

<br>

### The Combination Algorithm: The Backbone of CARL

The real power of CARL lies in its **Combination Algorithm**. This higher-level logic decides which of the three steps the agent should take at any given time. It manages the training budget by switching between data collection (RL for CD), model building (CD), and policy optimization (RL using CD) over a set number of episodes.

#### The Combination Strategy: $C_1$
The original paper proposes a specific strategy, denoted as $C_1$, which follows this sequence: 
**$C_1 = [\text{RL for CD}, \text{CD}, \text{RL using CD}, \text{CD}]$**

* **Balanced Learning:** This strategy evenly alternates between gathering causal data and applying it to the policy.
* **Equal Importance:** It ensures the agent gives the same weight to "learning how the world works" as it does to "maximizing the reward."
* **Alternating CD:** Causal Discovery is performed in between each active RL stage to ensure the models are updated with the most recent data before the next policy phase begins.

Of course, other combination algorithms are also possible.

---

### Implementation Scope: Our Adaptation


While the full CARL framework is extensive, our replication focuses adapting and using following key components:

1. **Causal Model Generation from Transitions:** We implement the process of using transition data collected by a dedicated agent to generate two-slice Causal Dynamic Bayesian Networks (CDBNs).
2. **Modified Taxi Environment (Reward Shaping for Wall hits):** The paper proposes a minimally modified Taxi-v3 variant that keeps the original transition dynamics and map layout unchanged, but overwrites the reward for **blocked movement actions**. For move actions (South, North, East, West), if the state does not change (`s_{t+1} = s_t`), the step reward is set to `-10` instead of `-1`. This yields a clear negative signal for boundary/wall hits and aligns with our relational feature `nw` (blocked move), which is derived from the environment’s transition table.
3. **State Space Mapping ($\phi: S \rightarrow X$):** Following the CARL methodology, we adapt the mapping between the original state variable space ($S$) and the causal model variable space ($X$). You can find more details on this transformation in the [Data Collection](#step-1-data-collection) section.
4. **Structure Learning Algorithms:** We utilize similar score-based or constraint-based algorithms (via the `causal-learn` library) to discover the causal structure between variables across the two time slices.
5. **Causal-Based Action Selection:** We adapt "Algorithm 3" from the CARL framework, which integrates the generated CDBNs into the agent's exploration phase to prioritize actions with known causal impacts.
6. **Combination Algorithm:** Our adapted order of the three loop-phases is denoted as $C_{\text{light}}$ and is defined as:

$$C_{\text{light}} = \langle \text{RL for CD}, \text{CD}, \text{RL using CD} \rangle$$

7. **Comparative Evaluation:** Similar to the original study, we benchmark the performance of a standard Q-learning agent against our causality-aware agent to measure improvements in learning efficiency and total reward.

---
<br>


## Methods: Our Approach
In this section we describe the practical implementation of our project, following our lightweight CARL-inspired pipeline:

$$
C_{\text{light}} = \langle \text{RL for CD}, \text{CD}, \text{RL using CD} \rangle
$$
  

Concretely, this means (i) collecting transition data from the environment, (ii) learning causal models from this data, and (iii) using the learned causal knowledge inside a causality-aware reinforcement learning agent.  

The graphic below provides an overview of this pipeline and illustrates how our three implementation phases correspond to the CARL framework.

<br>
<p align="center">
  <img src="adaptedCarlPipeline.png" alt="Adapted CARL-inspired pipeline" width="700">
</p>
<br>

### Step 1: Data Collection (RL for CD)

#### Why we use a 2-phase data collecting agent

Our goal is to learn causal models (CDBNs) that capture (i) broad environment dynamics and (ii) reward-relevant dependencies (i.e., what typically leads to success or penalties). A single behavior policy struggles to satisfy both goals at once, so we intentionally split data collection into two phases:

- **Phase 1 (pure random):** maximizes exploration and state-action coverage, producing diverse and unbiased transitions across the environment.
- **Phase 2 (learning ε-greedy):** gradually produces more goal-directed trajectories, increasing the number of reward-relevant transitions (especially successful +20 outcomes) so causal discovery observes many examples of “how to reach rewards”.

This design aligns with the CARL idea of first gathering rich transition data (RL for CD), and then collecting increasingly policy-relevant trajectories that highlight reward pathways needed for causal learning.

#### Phase 1: Purely Random Agent (maximum coverage)

In the first phase the agent acts uniformly at random (`epsilon = 1.0`). This yields:
- **Maximum exploration** and therefore **high coverage** of the Taxi-v3 state space.
- **Unbiased transitions**, since behavior is not shaped by a learned policy.
- Many examples of **illegal pickup/dropoff penalties (-10)**, which helps causal discovery identify patterns associated with “bad” actions.

#### Phase 2: Learning Data Collection Agent (goal-directed trajectories)

In the second phase we switch to a tabular **Q-learning** agent with an **ε-greedy** policy. The purpose of this phase is to generate:
- More **meaningful, goal-directed episodes** (pickup → navigation → dropoff),
- More frequent **successful transitions (+20)**, so causal discovery sees many examples of *how rewards are achieved*,
- Transition distributions that emphasize **reward-relevant pathways**, making learned graphs more informative for later causal action selection.

Because Phase 1 already provides strong coverage, Phase 2 starts with **moderate exploration** (not near-random again) and decays to a **low ε** so that the final part of collection is largely exploitative and produces many reward transitions.

#### Final parameter choices (2-phase schedule)

We used the following fixed settings for reproducible transition generation:
- **Phase 1:** `n_random_episodes = 800`, `epsilon = 1.0` (pure random)
- **Phase 2:** `n_learning_episodes = 5000`, `epsilon_start = 0.5`, `epsilon_end = 0.05`

For Phase 2 we apply **exponential epsilon decay**:

`epsilon(t) = epsilon_end + (epsilon_start - epsilon_end) * exp(-k * t)`

We choose `k` such that `epsilon(t)` is close to `epsilon_end` near the last learning episode (targeting `epsilon ≈ 0.055` at `t = N - 1`). For `N = 5000` learning episodes this yields:

- `decay_rate k ≈ 0.00091`

#### Collected Transition Data and Causal Variable Mapping

The outcome of the data collection phase is a fixed transition dataset of the standard reinforcement learning form

`(s_t, a_t, r_{t+1}, s_{t+1})`,

where `s_t` and `s_{t+1}` are encoded Taxi-v3 states, `a_t` is the executed action, and `r_{t+1}` is the resulting reward. Transitions are logged at every environment step and stored as a tabular dataset for offline processing.

To enable causal discovery, we follow the CARL framework and apply a **state abstraction mapping**
`φ : S → X` that transforms the original environment state into a lower-dimensional, causally interpretable variable space. Each transition is therefore mapped from

`(s_t, a_t, r_{t+1}, s_{t+1})` to a two-slice causal representation `(X_t, a_t, r_{t+1}, X_{t+1})`.


#### Causal State Variables

In the Taxi-v3 environment, the causal variable vector  `X = (l, wp, nw)` captures only those aspects of the state that are relevant for decision-making and reward generation.

**Location category (`l`)**  
An integer variable describing the taxi’s semantic location:
- `0`: taxi is on a regular road cell (no special location),
- `1`: taxi is at the passenger’s pickup location *and the passenger is not yet in the taxi*,
- `2`: taxi is at the passenger’s destination location.

This variable abstracts away the exact grid coordinates and focuses on *task-relevant positions*.

**Passenger status (`wp`)**  
A binary indicator describing whether the passenger is currently inside the taxi:
- `0`: passenger not in taxi,
- `1`: passenger in taxi.

This variable directly influences which actions are meaningful (e.g., pickup vs. dropoff).

**Nearest wall encoding (`nw`)**  
An integer encoding of the taxi’s immediate navigational constraints. It represents a 4-bit binary vector indicating whether movement is blocked by a wall in each of the four cardinal directions:

`(South, North, East, West)`

Each direction contributes a bit with the following weights:
- South → `1`
- North → `2`
- East  → `4`
- West  → `8`

The resulting decimal value ranges from `0` to `14` (the value `15`, meaning all directions blocked, is excluded following the CARL paper). This compact representation preserves local topology information without relying on absolute coordinates.



#### Example Transition Mapping

A single transition recorded during data collection has the following raw RL form:

`(s_t = 328, a_t = 4, r_{t+1} = -10, s_{t+1} = 328)`

After applying the mapping `φ`, this transition becomes:

`(l_t = 0, wp_t = 0, nw_t = 6, a_t = 4, r_{t+1} = -10, l_{t+1} = 0, wp_{t+1} = 0, nw_{t+1} = 6)`

This indicates that the taxi attempted a pickup action (`a_t = 4`) while not being at the passenger’s location (`l_t = 0`), resulting in an illegal action penalty. The mapped causal variables remain unchanged across the transition, making this type of penalty easily identifiable during causal discovery.

The complete relational dataset obtained through this mapping serves as the direct input to the causal discovery phase, where action-conditioned two-slice Causal Dynamic Bayesian Networks (CDBNs) are learned.



### Inset: Baseline Q-Learning

As a performance reference, we implement a standard **tabular Q-learning agent** following the formulation introduced in the Introduction. The agent operates directly on the discrete Taxi-v3 state space and maintains a Q-table that stores an action-value estimate for each state–action pair. Learning is performed online using the Bellman update rule and an ε-greedy exploration strategy.

The purpose of this baseline is not to optimize hyperparameters exhaustively, but to provide a **clear and interpretable point of comparison** for the causality-aware agent. 

During training, we record standard reinforcement learning performance metrics such as episode return, episode length, and convergence behavior. These metrics are later used to directly compare the learning dynamics and final performance of the baseline Q-learning agent against the causality-aware agent, allowing us to assess whether incorporating causal information leads to measurable improvements.

 
### Step 2: Learning Causal Models (CD)
In this phase we learn **action-conditioned causal models** from the transition dataset produced in Step 1. Concretely, we construct one causal model per action $a \in \{0,\dots,5\}$, such that each model captures dependencies between current relational features $(l_t, wp_t, nw_t)$, next-step relational features $(l_{t+1}, wp_{t+1}, nw_{t+1})$, and the observed reward.


#### 2.1 Exact-Search (BIC)

To learn the causal structure for each action-specific dataset, we use a **score-based** causal discovery method: Exact-Search with the **Bayesian Information Criterion (BIC)**. Score-based discovery frames structure learning as an optimization problem: among all candidate DAGs, we select the one that best balances **goodness of fit** with **model simplicity**.

**BIC score** 

For a candidate graph $G$, BIC can be written (up to constants) as

$$
\mathrm{BIC}(G) = \log L(\hat{\theta}_G) - \frac{k}{2}\log n
$$

where $L(\hat{\theta}_G)$ is the likelihood of the data under the maximum-likelihood parameters for $G$, $k$ is the number of free parameters implied by the graph (i.e., CPT sizes), and $n$ is the number of samples. The penalty term discourages overly dense graphs and helps prevent overfitting.

**Exact-Search** 

Unlike greedy hill-climbing heuristics, Exact-Search aims to find the **globally optimal** DAG under the chosen score, subject to constraints. In our implementation, this is applied separately for each action $a$, yielding one learned graph $G_a$ per action.

**Time-respecting constraints (super-graph)** 

To enforce a causal direction consistent with temporal ordering, we restrict the search space using a *super-graph* (a binary adjacency mask specifying which directed edges are allowed). Specifically, we forbid edges from next-time variables $(t+1)$ back to current-time variables $(t)$. This prevents “time-travel” explanations such as $l_{t+1} \rightarrow l_t$ and ensures the learned structures respect the sequence of transitions:
- Allowed: $X_t \rightarrow Y_{t+1}$, $X_t \rightarrow r$, and dependencies within the same time slice
- Forbidden: $X_{t+1} \rightarrow Y_t$

The resulting action-conditioned DAGs are then used in the next step to fit discrete CPT parameters.

#### 2.2 Our Implementation

**Inputs.** We start from the relational transition dataset generated in Step 1. Each row represents one observed transition and contains:
- the current relational state $(l_t, wp_t, nw_t)$,
- the next-step relational state $(l_{t+1}, wp_{t+1}, nw_{t+1})$,
- and the observed reward $r$.

Here, $\phi(s)=(l, wp, nw)$ is our CARL-style mapping from the original Taxi state to a compact relational representation.

**Action-conditioned learning** 

Instead of learning a single causal model for all actions, we learn **one model per action**. Concretely, we split the dataset by the executed action $a \in \{0,\dots,5\}$ and learn a separate causal graph and parameterization for each subset. This approximates an interventional view $P(\cdot \mid do(a))$, because each model is trained only on transitions that actually occurred under that action.

**Structure representation** 

For each action, the structure learning step returns a directed acyclic graph (DAG) that describes which variables depend on which others. Internally, we store this structure as an adjacency matrix, where an entry indicates a directed edge from a potential cause to a potential effect.

**Parameter learning (CPTs)** 

After learning the graph structure, we estimate discrete conditional probability tables (CPTs) from the data. Intuitively, a CPT answers questions of the form:
- “Given the current relational context, how likely is a particular reward outcome?”
- “Given the current state features, how likely are certain next-state features under this action?”

We compute these probabilities using frequency counts from the corresponding action-specific dataset. We store each CPT as a mapping from a parent configuration (i.e., specific values of the parent variables) to a probability distribution over the child variable.

**Decision-time constraint**

When the causal agent later queries these models to choose actions, it only has access to information available at time $t$. To avoid any implicit use of future information, we ensure that reward predictions are conditioned only on current-time variables (i.e., we do not rely on $t+1$ features when querying reward probabilities). This keeps the causal guidance consistent with the online decision-making setting.

**Easy example: from transition data to a CPT**

To illustrate how we obtain a CPT from the dataset, consider learning a reward model for one fixed action (e.g., **North**). Assume the learned graph indicates that the reward depends on two current-time variables: the location category $l_t$ and the blocked-move encoding $nw_t$. In other words, we want to estimate:

$$
P(r \mid l_t, nw_t, do(a=\text{North}))
$$

Now suppose the action-filtered dataset contains the following (simplified) observations:

| $l_t$ | $nw_t$ | $r$   |
|------:|-------:|------:|
| 0     | 3      | -10   |
| 0     | 3      | -10   |
| 0     | 3      | -1    |
| 0     | 0      | -1    |
| 0     | 0      | -1    |
| 0     | 0      | 20    |

We then compute conditional probabilities by **counting outcomes within each parent configuration**:

- For $(l_t=0, nw_t=3)$, the rewards are $\{-10,-10,-1\}$, so:
  - $P(r=-10 \mid l_t=0, nw_t=3) = 2/3$
  - $P(r=-1 \mid l_t=0, nw_t=3) = 1/3$
  - $P(r=20 \mid l_t=0, nw_t=3) = 0$

- For $(l_t=0, nw_t=0)$, the rewards are $\{-1,-1,20\}$, so:
  - $P(r=-10 \mid l_t=0, nw_t=0) = 0$
  - $P(r=-1 \mid l_t=0, nw_t=0) = 2/3$
  - $P(r=20 \mid l_t=0, nw_t=0) = 1/3$

This yields a CPT that maps each parent configuration to a distribution over reward values:

- $(0,3) \mapsto \{-10: 2/3,\; -1: 1/3,\; 20: 0\}$
- $(0,0) \mapsto \{-10: 0,\; -1: 2/3,\; 20: 1/3\}$

The causal agent can later query this CPT online: given its current relational state $(l_t, nw_t)$ and a candidate action, it retrieves the corresponding distribution and uses specific probabilities (e.g., $P(r=-10)$ as a risk signal and $P(r=20)$ as a success signal) to guide exploration.

### Step 3: Causal Learning Agent (RL using CD)

In the final phase we use the causal models learned in Step 2 to guide exploration in reinforcement learning. Following the CARL idea of *Causal-Based Action Selection (CBAS)*, we do not change the underlying Taxi dynamics or the Q-learning update rule. Instead, we augment *action selection* with causal information.

**Core idea (CBAS)** 

We learn one causal model per action in Step 2. Each model provides a conditional distribution over the reward given the current relational state, i.e. it allows us to query probabilities such as:
- the probability of success: $P(r = 20 \mid l_t, wp_t, nw_t, do(a))$
- the probability of a strong penalty: $P(r = -10 \mid l_t, wp_t, nw_t, do(a))$

Here, $r=20$ corresponds to a successful drop-off (episode completion), while $r=-10$ is treated as a clear negative signal (e.g., blocked movement or illegal actions). In contrast, $r=-1$ is the default step cost and is therefore not informative as a “risk” indicator.

**How the causal agent selects actions** 

The agent behaves like standard tabular Q-learning during exploitation (greedy action under the current Q-table). During exploration, it maps the current Taxi state to our relational representation $\phi(s)=(l_t, wp_t, nw_t)$ and queries the corresponding action-specific causal models. For each candidate action $a$, it extracts:
- $p_{+}(a) = P(r=20 \mid \phi(s_t), do(a))$
- $p_{-}(a) = P(r=-10 \mid \phi(s_t), do(a))$

**Threshold-based filtering and shortcut** 

A single threshold $\tau$ controls the strength of the causal guidance:
- **Safety filtering:** if $p_{-}(a) > \tau$, the action is removed from the exploration set (safety/inefficiency shield).
- **Success shortcut:** if $p_{+}(a) > \tau$, the action can be selected immediately.
- If multiple actions remain, the agent samples uniformly from the remaining “safe” actions.

In this particular experiment, the threshold has been set to 0.6, but other values in that area are also possible.  

This CBAS-style mechanism biases exploration toward actions that are predicted to be safer and more goal-directed, while preserving the standard Q-learning learning dynamics for value estimation.

### Results

To compare standard tabular Q-learning against our causal learning agent, we run repeated training experiments and aggregate performance across runs.

**Metric.** We report the *episodic return*, i.e., the sum of rewards collected within an episode (stored as `episode_returns`).

**Repeated runs.** Each agent is trained for **300 episodes** and we repeat this experiment for **20 runs** per agent. Both agents use the same Q-learning hyperparameters:
- learning rate $\alpha = 0.7$
- $\epsilon_{\max}=1.0$, $\epsilon_{\min}=0.01$, $\epsilon$-decay $=0.01$

The causal agent additionally uses the learned causal models from Step 2 and a CBAS threshold of $\tau = 0.6$.

**Environment.** All runs are performed in the same (reward-shaped) Taxi environment `ModifiedTaxiEnv`, where blocked movement attempts yield a penalty of $-10$ while the transition dynamics remain unchanged.

**Smoothing and uncertainty.** For visualization, we smooth each run with a moving average of window size **20**. After smoothing, we compute the mean and the standard error of the mean (SEM) across runs for each episode index:
- $\text{mean}(t)$: average across the 20 smoothed runs
- $\text{SEM}(t) = \frac{\text{std}(t)}{\sqrt{20}}$ using sample standard deviation

Plots show **mean $\pm$ SEM** as a shaded confidence band.

<br>
<p align="center">
  <img src="./figures/scientific_comparison_th.0,6.png" alt="Comparison between Causal Agent and Q-Learning Agent" width="700">
</p>
<br>

The figure above compares the learning curves of standard tabular Q-learning and our causal agent using CBAS over 20 runs, reporting the mean episodic return with a SEM(Standard Error of the Mean) band (moving-average smoothed). Both agents improve steadily over training, with returns approaching 0 as learning progresses. However, the causal agent achieves substantially higher returns earlier in training: its curve rises faster and remains above the baseline for most of the learning phase, indicating more efficient exploration and fewer highly penalized episodes. In particular, the standard Q-learning baseline starts with very low returns (around the -1000 range) and requires considerably more episodes to recover, whereas the causal agent begins at a much higher level and converges more quickly. Overall, the results show that leveraging the causal models to guide exploration leads to better reward per episode and faster learning compared to standard Q-learning under the same training setup.



## Conclusion

This project investigated how causal information can support reinforcement learning in the Taxi environment by following a lightweight CARL-inspired pipeline: collecting transition data, learning action-conditioned causal models, and using these models to guide exploration.

**(1) How can causal information help yield better results during policy learning?**  
Causal information helps by turning previously collected experience into an explicit, queryable model of *which contextual factors lead to which outcomes under a given action*. In our setting, the learned CPTs allow the agent to estimate, for each candidate action, the probability of reaching the terminal success reward ($r=20$) and the probability of receiving a strong penalty ($r=-10$), conditioned on the current relational state $(l_t, wp_t, nw_t)$. This enables targeted exploration: instead of sampling actions uniformly during $\epsilon$-exploration, the agent can avoid actions that are likely to be ineffective or harmful (e.g., blocked moves) and prioritize actions that are more likely to make progress. As a result, the agent wastes fewer episodes on highly penalized behavior and learns a good policy more efficiently.

**(2) How does a causality-aware agent compare to an ordinary epsilon-greedy agent?**  
Across our scientific comparison setup (20 runs, mean $\pm$ SEM), the causality-aware agent achieves higher episodic returns earlier in training and converges faster than the standard tabular Q-learning baseline. The learning curves show that causal guidance improves reward per episode throughout most of the training process, indicating more effective exploration. Under identical Q-learning hyperparameters, the causal agent’s advantage stems from *action selection*, not from a different value update rule: exploitation remains greedy with respect to the Q-table, while exploration is filtered and biased using the learned causal models (CBAS). Overall, the results suggest that causal models can provide a practical exploration “shield” and shortcut mechanism that improves learning efficiency and average reward.

**Outlook.**  
While our implementation demonstrates that causal discovery can be successfully integrated into RL via CBAS, several extensions remain open. First, different causal discovery methods could be evaluated: in addition to score-based Exact-Search (BIC), one could implement and compare constraint-based approaches (e.g., conditional-independence-based algorithms) and study how differences in learned graph structure and CPT quality affect the downstream agent. Second, the CBAS threshold $\tau$ is a key control parameter that trades off strictness (more filtering) against flexibility (more exploration). A systematic sensitivity analysis over $\tau$ could reveal whether performance gains are robust and how the optimal threshold depends on the environment’s reward shaping. These investigations were outside the scope of this project, but they provide natural next steps to deepen the understanding of how causal discovery choices and decision thresholds influence causality-aware reinforcement learning.

## Setup & Reproducibility

To reproduce our full CARL-inspired pipeline end-to-end, run the provided scripts **in the following order**:

1. **`data_collector.py`**  
   Runs the data-collecting agent and stores transition logs (state, action, reward, next state) needed for causal discovery.

2. **`build_relational_dataset.py`**  
   Applies our relational mapping $\phi(s)=(l, wp, nw)$ to the logged transitions and creates the relational dataset used for causal learning.

3. **`run_causal_discovery.py`**  
   Learns **action-conditioned causal models** by calling the Exact-Search (BIC) algorithm and then fits the corresponding CPTs. The resulting models are saved (e.g., as `logs/causal_models.pkl`) for later use.

4. **`run_scientific_comparison.py`**  
   Trains and compares the baseline Q-learning agent against the causal agent (CBAS/CARL), aggregates results across runs, and produces the final evaluation plot (mean $\pm$ SEM).

## References & Related Works

This project is built upon the following research and open-source tools:

#### Primary Inspiration
* **CARL: A Synergistic Framework for Causal Reinforcement Learning**
* *Authors:* G. De la Torre, P. Hernandez-Leal, B. Rosman, and M. Taylor.  
* *Published in:* IEEE Access, Vol. 11, pp. 126462-126481, 2023.  
* *Link:* [https://ieeexplore.ieee.org/document/10314482](https://ieeexplore.ieee.org/document/10314482)  
 
#### Causal Discovery Tools
* **causal-learn Library**
* *Link:* [https://causal-learn.readthedocs.io/](https://causal-learn.readthedocs.io/en/latest/search_methods_index/index.html)  
  
#### Environment
* **Gymnasium Taxi-v3**
* *Link:* [https://gymnasium.farama.org/environments/toy_text/taxi/](https://gymnasium.farama.org/environments/toy_text/taxi/)

## Authors
   #### Jean-Philippe Njike Nana 
   * Jean-Philippe.NjikeNana@edu.ruhr-uni-bochum.de
   #### Henry Hopmann    
   * Henry.Hopmann@edu.ruhr-uni-bochum.de
## Link to Github Repository
https://github.com/AIFM-CPRL-Lab-2025-26/cprl2025-project-causal-rl-with-carl-framework.git


