# Reinforcement-Learning-Cybersecurity-Project

A notebook developed to solve a problem in **Reinforcement Learning applied to cybersecurity** within an attack/defense simulation environment, with a focus on scenarios inspired by network security in the healthcare sector.

The project is divided into two main parts:

1. **Tabular SARSA** on the `random attack` scenario
2. **Double Deep Q-Network (DDQN)** with PyTorch on the `random attack` and `maximal attack` scenarios

---

## Project Objective

The idea is to train a defensive agent in a simplified multi-agent environment, in order to:

- learn robust defense strategies;
- observe the agent’s behavior in the presence of a random attacker;
- compare a tabular solution (SARSA) with a neural network-based solution (DDQN);
- verify how the difficulty of the problem changes when switching from `random attack` to `maximal attack`.

---

## Simulation Environment

The notebook uses the following environment:

- [`gym-idsgame`](https://github.com/Limmen/gym-idsgame)

The scenarios used in the notebook are:

- `idsgame-random_attack-v1`
- `idsgame-maximal_attack-v0`

To adapt the environment for training the defender alone, two custom wrappers were created:

- `DefenderWrapper` for the **random attack** scenario
- `DefenderWrapperMaximal` for the **maximal attack** scenario

In this way, the attacker is automatically handled by the wrapper, and the agent controls only the defensive policy.

## Requirements

This notebook is designed to run in **Google Colab** or in a Python environment that supports:

- `gym`
- `gym-idsgame`
- `numpy`
- `matplotlib`
- `torch`
- `scikit-learn`

### Installation used in the notebook

```bash
!pip uninstall -y gym-idsgame sklearn -q
!pip install scikit-learn -q
!pip install gym-idsgame --no-deps -q
```

> Note: The `--no-deps` flag was used intentionally, as required in the problem statement/coaching, to avoid dependency issues during installation.

---

## Notebook Structure

The notebook is organized into the following sections:

1. **Environment Setup and Library Imports**
2. **SARSA Implementation**
3. **Analysis of SARSA Results**
4. **DDQN Implementation**
5. **DDQN Training on Random Attack**
6. **Training DDQN on maximal attack**
7. **Final comparison of scenarios**

---

## Part 1 — Tabular SARSA on `random attack`

### Implementation choices

To comply with the assignment guidelines and the instructor’s instructions, SARSA was implemented in a **tabular** version, using a **dictionary-based Q-table** (`defaultdict(float)`) instead of a matrix.

The main components are:

- **`state_to_key`**: converts the state (NumPy array) into a hashable key for the dictionary;
- **`choose_action`**: action selection using the **epsilon-greedy** strategy;
- **linear decay of epsilon**;
- **reward shaping**: penalties for repeated states and for episodes that end negatively.

### Key hyperparameters

- `alpha = 0.1`
- `gamma = 0.99`
- `epsilon = 1.0`
- `episodes = 1000`
- `max_steps = 100`

### Results obtained

The training yields results consistent with a scenario against a random attacker:

- **win rate** consistently around **75–80%**
- **visited states**: `299`
- **Q-pairs**: `6990`
- **average reward for the first 50 episodes**: `0.36`
- **average reward for the last 50 episodes**: `0.56`

The observed behavior shows an increase in average reward over time, but with fluctuations typical of an **on-policy** algorithm and a non-deterministic environment.

### Considerations

SARSA performs well in this context, but remains a solution limited by its tabular nature:

- it does not scale well when the state space becomes too large;
- it struggles when the environment is more complex or noisier;
- it depends heavily on the choice of epsilon decay.

---

## Part 2 — DDQN with PyTorch

To overcome the limitations of the Q-table, the notebook implements a **Double Deep Q-Network (DDQN)** using a neural network.

### Network Architecture

The network used is simple but effective:

- input layer based on the state size
- first hidden layer with **64 neurons**
- second hidden layer with **128 neurons**
- output layer with a value for each action

### Key Components

#### Replay Buffer
Transitions are stored in a fixed-capacity `deque` and sampled randomly to reduce temporal correlation among samples.

#### Policy Network and Target Network
DDQN uses two networks:

- **policy network**: selects the best action
- **target network**: evaluates the Q-value of the selected action

The target update follows the DDQN logic:

\[
y = r + \gamma \cdot Q_{\text{target}}\left(s', \arg\max_a Q_{\text{policy}}(s', a)\right)
\]

#### Hard update of the target network
The target network is synchronized with the policy network every **500 steps**.

### Main hyperparameters

- `GAMMA = 0.99`
- `EPSILON_START = 1.0`
- `EPSILON_END = 0.1`
- `EPSILON_DECAY = 1000`
- `LEARNING_RATE = 0.0003`
- `BATCH_SIZE = 64`
- `MEMORY_SIZE = 100000`
- `TARGET_UPDATE = 500`
- `NUM_EPISODES = 500`

---

## DDQN on `random attack`

### Training Results

In the `random attack` case, the notebook shows regular but not yet fully stable learning behavior:

- final win rate approximately **60%**
- rewards fluctuate, but the policy improves over time
- the cumulative win curve tends to grow gradually

### Interpretation of the Results

The scenario with a random attacker is simpler, so the agent adapts more easily. However, with only **500 epochs**, the training has not yet fully converged.

---

## DDQN on `random attack`

### Training Results

In the `random attack` case, the notebook shows consistent but not yet fully stable learning behavior:

- Final win rate of approximately **60%**
- Rewards fluctuate, but the policy improves over time
- The cumulative win curve tends to rise gradually

### Interpreting the Results

The scenario with a random attacker is simpler, so the agent adapts more easily. However, with only **500 epochs**, the training has not yet fully converged.

---

## DDQN on `maximal attack`

### Training Results

In the `maximal attack` case, the environment is more challenging because the attacker acts deterministically and aggressively. The results observed in the notebook are:

- Final win rate approximately **71%**
- Rewards fluctuate more compared to the random scenario
- Greater variability in the middle stages of training

### Interpretation of the results

The maximal scenario is more difficult to handle, but the DDQN still demonstrates adaptability. This confirms that the agent is learning a policy that is useful even in the presence of a stronger attacker.

---

## Final comparison

The comparison between the two scenarios highlights that:

- the **random attack** is easier to handle;
- the **maximal attack** produces more unstable reward trajectories;
- the **DDQN** is more suitable than the Q-table when the state space grows;
- the **tabular SARSA** is useful as a baseline, but it is not the most scalable solution.

---

## Conclusions

The project demonstrates two different approaches to the problem of cyber defense in a simulated environment:

- **SARSA** achieves good results in a simple, controlled environment;
- **DDQN** offers greater generalization ability and can handle more complex scenarios.

The work adheres to the assigned task, implementing:

- SARSA on the `random attack` scenario
- DDQN with PyTorch on `random attack` and `maximal attack`
- replay buffer
- target network
- training and analysis of results
- final comparison between scenarios

---

## Main Files

- `PROJECT.ipynb` — complete project notebook
- `Assignment.pdf` — original project assignment
- `README.md` — repository documentation

---

## Possible future improvements

- Increase the number of DDQN episodes to obtain more stable curves;
- Improve reward shaping;
- Try a more gradual epsilon decay;
- Test deeper neural architectures;
- Compare DDQN with other variants (e.g., Dueling DQN or Prioritized Replay).

---

## Author

Project developed as an exercise on **Reinforcement Learning applied to cybersecurity** (for ProfessionAI).
