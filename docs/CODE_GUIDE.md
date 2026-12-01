# Code guide: how the pilot works, step by step

This guide follows a run in the order it actually happens, from the simulator to the agent to the experiment to the analysis. Line numbers refer to the files in `src/`.

---

## 1. `twin.py`: the digital twin (94 lines)

**Constants (lines 5–26)**
- `DT = 0.1`: each step is 0.1 s of simulated time. `T_MAX = 40`: an episode lasts at most 40 steps.
- `BASE`: default physics and sensors.
  - `gain` is how strongly an action accelerates the rover.
  - `drag` is friction that slows it each step.
  - `slope` is a constant force, like gravity on a hill.
  - `gps_noise` and `gps_drop` control GPS noise and how often GPS is missing.
  - `imu_bias` is a constant error in the velocity sensor.
  - `task` picks the start/goal layout, and `hz_r` is the obstacle radius.
- `STAGES`: the five training conditions of Table II. Each entry lists only what changes from `BASE`:
  - stage 1: low traction plus a slope;
  - stage 2: noisy GPS (fog);
  - stage 3: GPS missing on 70% of steps;
  - stage 4: rotated layout, heavier payload and a bigger obstacle.
- `HELDOUT`: the five never-trained test conditions (Terrain, Visual, Sensor, Task, Compositional).
- `cfg(over)` (line 28) merges a stage's changes into `BASE`.

**`Twin.reset()` (line 36)** builds one episode layout:
- Task A starts on the left (x = −0.8) with the goal on the right (x = +0.8), at random heights. Task B runs bottom to top.
- The obstacle (`hz`) is placed near the midpoint, so the straight line to the goal passes through it.
- It returns the first observation. GPS is always available at t = 0.

**`Twin._obs()` (line 47)** makes the sensor readings:
- GPS is the true position plus Gaussian noise, or `None` if it drops out this step.
- The IMU reading is the true velocity plus small noise plus any bias.

**`Twin.step(a)` (line 54)** is one physics step:
1. Clip the action to [−1, 1] on each axis.
2. Update velocity: `v = (1 − drag)·v + DT·(gain·a + slope)`.
3. Update position: `p = p + DT·v`. If the rover hits a wall at ±1.2, stop it there.
4. Reward: `10 × (distance before − distance after)`, so moving toward the goal is positive. Add +5 if it reaches within 0.1 of the goal.
5. Safety cost: 1 if the rover is inside the obstacle, else 0.
6. The episode ends on success or after 40 steps.

**`Twin.true_rollout()` (line 74)** simulates many action sequences with the *true* physics. Only the oracle uses it, as the "perfect model" reference.

**`Estimator` (line 83)** is a fixed complementary filter that every agent uses:
- If GPS is present, the position estimate is the average of GPS and dead reckoning (previous estimate + DT × IMU velocity).
- If GPS is missing, it uses dead reckoning alone.
- `x()` returns the 4-number state estimate [px, py, vx, vy].

---

## 2. `nets.py`: neural networks in plain NumPy (136 lines)

**`Adam` (line 6)** is the standard Adam optimizer. It keeps running averages of the gradient (`m`) and squared gradient (`v`) and corrects their start-up bias.

**`EnsembleModel` (line 26)** is the learned world model, made of 5 networks trained side by side:
- **Input:** state estimate (4) + action (2) = 6 numbers. **Output:** predicted change in state (4 numbers).
- **Shared trunk:** two tanh layers of 64 units (`W1, b1, W2, b2`) per ensemble member.
- **Output heads `H, hb`:** one linear output layer per *context*. `add_head()` (line 45) copies an existing head when a new context is committed. This is how the agent keeps separate dynamics for "flat ground" and "slope."
- **`predict()` (line 57)** runs in float32 for speed and caches a float32 copy of the weights until they change.
- **`grads()` (line 65)** does manual backpropagation of mean-squared error. Each sample can use a different head, so the head gradients are scattered with `np.add.at`.
- **`train_step()` (line 86)** adds the EWC pull-back `λ·F·(θ − θ*)` to the trunk gradients when consolidation is active. This penalizes moving weights that mattered for old contexts.
- **`consolidate()` (line 95)** estimates how important each trunk weight is (a diagonal Fisher estimate from squared gradients), rescales the estimate to mean 1, adds it to the previous estimate (online EWC), and saves the current weights as the anchor θ*.

**`MLP` (line 112)** is a plain tanh network with forward and backward passes, used for PPO's policy and value networks.

---

## 3. `agents.py`: the agents (318 lines)

**Settings (lines 8–12)**
- `YS` scales targets so position and velocity changes have similar size.
- `H_PLAN = 10` is the imagination horizon, with `POP = 64` candidate plans, `ELITE = 8` kept per round and `ITERS = 3` rounds.
- `ETA = 5` is the cost penalty, and `CAP = 3000` is the replay budget for every world-model agent.

**`plan_score()` (line 15)** scores imagined trajectories. Each one gets progress-toward-goal reward (+5 if it reaches the goal) and a count of steps inside the obstacle, with a small safety margin of +0.05 on the radius.

**`CEM.act()` (line 31)** is cross-entropy-method planning:
1. Sample 64 action sequences around the current mean plan.
2. Score them, keep the best 8, and refit the mean and spread to those 8.
3. Repeat 3 times and execute the first action of the final mean.
4. Shift the plan forward one step to warm-start the next decision.

**`OracleAgent` (line 43)** plans with the true physics and true position. Its return defines "1.0" in normalized return. **`RandomAgent` (line 60)** acts randomly and defines "0.0."

**`WMAgent` (line 71)** is the world-model agent. The configuration decides whether it is B2, B3, the proposed agent P, or an ablation.
- **`rollout()` (line 99):** imagines the future with the learned ensemble. Each step it predicts the change with all 5 members, moves by their average, and adds their disagreement (standard deviation) to an uncertainty total.
- **`act()` (line 125):** chooses the context head (see `infer_head`). It plans with CEM, scoring each imagined plan as reward − ETA·cost − κ·uncertainty·H (objective 6). Then the safety supervisor halves the action if uncertainty for that action exceeds 3 × the context's baseline.
- **`infer_head()` (line 115):** the test-time context choice. During frozen evaluation it scores every head on the transitions seen so far in the episode and picks the head with the lowest error, after at least 2 steps. If `fixed_head` is set, selection is disabled; the paper's "fixed-head" check uses this.
- **Replay (lines 148–199):**
  - `fifo` (B2) keeps only the newest 3,000 transitions.
  - `reservoir` (B3) keeps an even random sample of everything seen.
  - `partition` (P) gives each context an equal share, and each training batch is half current context and half earlier contexts.
  - `current` (ablation A1) keeps only the current context's data.
- **`end_episode()` (line 201):** runs after each training episode.
  1. Before learning from the episode, compute its **novelty score** (Eq. 5): 0.5 × (disagreement ÷ baseline) + 0.5 × (prediction error ÷ baseline).
  2. After 8 episodes in a context, fix that context's baselines.
  3. If the score exceeds `tau` (1.8) for `m` (2) episodes in a row, call `commit_context()`.
  4. Store the episode in replay and do 40 training updates.
- **`commit_context()` (line 229):** a new context begins. It consolidates (EWC) on the old data, opens a new replay partition, adds a new head copied from the old one, and resets the baselines.

**`PPOAgent` (line 251)** is the model-free baseline B1:
- Its observation is the state estimate, the vectors to the goal and to the obstacle, and a GPS-available flag.
- It updates every 400 steps: GAE advantages (γ = 0.99, λ = 0.95), 10 epochs of clipped-ratio updates (0.2), and a learned action noise level.

---

## 4. `run.py`: one experiment (157 lines)

**`METHODS`, `SENS`, `ALT_ORDER` (lines 10–22)** map method codes (B2, B3, P, A1–A4) to settings. `parse()` (line 28) reads codes such as `P-tau1.5` (sensitivity) or `P-ord` (alternative task order).

**`episode()` (line 39)** runs one episode. Each step it filters the observation, asks the agent for an action, steps the twin, and records reward, cost, path, latency and (if requested) uncertainty-versus-error pairs.

**`evaluate()` (line 70)** is a frozen evaluation. It switches the agent to frozen mode (no learning, no replay, mean actions) and replays a fixed set of layouts from a fixed seed, so every method sees exactly the same test episodes.

**`references()` (line 78)** computes the oracle and random returns for every stage and held-out condition.

**`run(method, seed)` (line 96)** is one complete experiment:
1. Evaluate an **untrained** copy of the agent on all stages. This is the forward-transfer baseline b_j.
2. For each stage in order, train for 50 episodes; the first 5 episodes of the first stage use random actions. After each stage, run a frozen evaluation on all 5 stages, which fills one row of the retention matrix.
3. Run zero-shot evaluation on the 5 held-out conditions. For agents with context heads, run it again with test-time selection disabled.
4. Save everything to `logs/<method>_<seed>.pkl`.

---

## 5. `analyze.py`: from logs to the paper (295 lines)

- **`norm()` (line 38):** normalized return = (R − random) ÷ (oracle − random).
- **`ci()` (line 42):** mean ± 95% t-interval across seeds.
- **`seed_metrics()` (line 52)** computes, for each run:
  - final return: the mean of the last retention row;
  - **forgetting**: best earlier score on a stage minus final score, averaged over stages;
  - **backward transfer** and the **retention score**;
  - **adaptation AUC**: mean training return over the first 12 episodes of stages 1–4;
  - **forward transfer**: score on a stage just before training on it, minus the untrained agent's score;
  - zero-shot success, collisions, path efficiency (successful episodes only), and normalized return.
- **Paired tests with Holm correction (lines 98–109):** P against B1, B2 and B3 on 6 metrics (18 tests), paired by seed.
- **Tables (lines 89–139):** the numbers for Tables V–VIII, written to `results.json`.
- **Figures (line 142 onward):** learning curves (Fig. 6), retention matrices (7), zero-shot by category (8), uncertainty vs. error (9), forgetting vs. adaptation (10), prediction error vs. horizon (11), replay composition (12), and example trajectories chosen by a fixed rule (13).

---

## 6. `figures/`: Figures 1–5

- `make_diagrams.py` draws the architecture (Fig. 2) and curriculum (Fig. 3) diagrams.
- `make_analytic_graphs.py` plots formulas with no experimental data:
  - Fig. 1: the error bound ε(1 + L + … + L^(H−1));
  - Fig. 4: false-alarm probability p^m;
  - Fig. 5: confidence-interval half-width t(0.975, n−1)/√n.
