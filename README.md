# World Models and Continual RL in a Simulated Digital Twin

Code for my pilot study on continual reinforcement learning with learned world models. The question I was after is simple to state: if an agent learns a model of its environment and keeps learning as conditions change (new terrain, bad sensors, a different task), can it adapt to each change without forgetting what it learned before?

Everything here runs on a laptop CPU. There's no external dataset; all of the data comes from the simulator in `src/twin.py` as the agents train.

![Architecture](docs/images/architecture.png)

## What's in the experiment

**The environment.** A small 2-D "digital twin" of a rover. The rover starts on one side of a 2.4 × 2.4 arena and has to reach a goal on the other side within 40 steps, going around an obstacle in the middle. It doesn't get its true position. It gets a GPS reading (noisy, sometimes missing) and an IMU velocity reading, and has to work with those.

The rover goes through five stages in a row, and it is never told when a stage changes:

| Stage | What changes |
|---|---|
| 0 Flat | Normal ground, good sensors |
| 1 Slope | Less traction and a constant downhill pull |
| 2 Fog | GPS gets much noisier |
| 3 GPS loss | GPS drops out 70% of the time |
| 4 New task | Start/goal rotated 90°, heavier payload, bigger obstacle |

After training it gets five conditions it has never seen, each a combination or extension of the above (steeper slope, fog with a bigger obstacle, GPS loss with a biased IMU, the new task under GPS loss, and a cross-slope with everything at once). These are evaluated with learning switched off.

![Curriculum](docs/images/curriculum.png)

**The agents.**

| Code | Agent |
|---|---|
| `P` | The proposed agent: a world model (5 small dynamics networks) used for planning, plus the continual-learning parts: a novelty detector, a separate model "head" and replay partition for each detected context, EWC consolidation, and an uncertainty penalty with a safety fallback |
| `B1` | PPO, model-free |
| `B2` | Same world model, ordinary first-in-first-out replay, no continual-learning parts |
| `B3` | Same world model with reservoir replay |
| `A1`–`A4` | The proposed agent with one part removed: replay of old contexts, consolidation, context inference, or the uncertainty gate |

Every method gets the same number of environment steps (50 episodes per stage) and is run with 10 seeds.

## Results

Means with 95% confidence intervals over 10 seeds. Returns are normalized so 0 is a random policy and 1 is an oracle planner that knows the true physics.

| Method | Final return | Forgetting | Held-out success | Collision steps / episode |
|---|---|---|---|---|
| PPO | 0.76 ± 0.03 | 0.02 ± 0.05 | 16 ± 6% | 3.96 ± 0.65 |
| World model, non-continual | 0.92 ± 0.00 | 0.05 ± 0.02 | 56 ± 2% | 0.14 ± 0.06 |
| World model + replay | 0.91 ± 0.01 | 0.04 ± 0.02 | 51 ± 4% | 0.41 ± 0.11 |
| **Proposed** | **0.99 ± 0.01** | **0.01 ± 0.01** | **68 ± 3%** | 0.15 ± 0.05 |

Compared with the non-continual world model, the differences in final return, forgetting and held-out success are significant after Holm correction (p ≤ 0.005).

![Learning curves](docs/images/fig_learning.png)

Most of the forgetting in the baselines happens on the slope stage. Once they've trained on later stages, their performance there drops to roughly 0.55–0.67, while the proposed agent stays close to 1.0 because the slope dynamics live in their own context head.

![Retention matrices](docs/images/fig_retention.png)

### Things that didn't work, or only partly worked

I think these matter as much as the table above.

- **The held-out gain is mostly one condition.** The proposed agent solves the steeper slope almost every time, which the baselines almost never do. On the sensor and new-task conditions it's equal to or worse than the plain world model. Nothing solves the combined condition.
- **It depends on picking the right context at test time.** With the context fixed to the most recent one, held-out success falls to about 50%, below the plain world model.
- **Task order matters.** When the stages start with fog instead of flat ground, the novelty detector never fires. The noisy first stage sets a high baseline that later changes never exceed. In that order the advantage disappears.
- **The uncertainty gate did nothing measurable here.** Removing it didn't change collisions or success.
- **The detector misses some changes.** It catches the slope and fog shifts one episode after they happen in every seed, but it misses GPS loss and the new task, because dead reckoning keeps prediction error low.

![Zero-shot by category](docs/images/fig_zeroshot.png)

The remaining figures (ablation trade-off, prediction error vs. horizon, uncertainty vs. error, replay composition, example trajectories) are in `docs/images/`.

## Running it

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

**Quick check (about a minute).** Runs the whole pipeline with a tiny budget:

```bash
python scripts/smoke_test.py
```

**Reproduce everything.** This does the reference runs, all 120 experiments, then the analysis:

```bash
bash scripts/run_all.sh 2      # number of parallel jobs, roughly your core count
```

It takes about 4 hours on 2 cores. If it gets interrupted, run it again; finished runs are skipped. The tables end up in `results/results.json` and the plots in `results/`.

**One run at a time**, from inside `src/`:

```bash
cd src
python run.py REF 0        # oracle and random reference returns (do this first)
python run.py P 3          # proposed agent, seed 3 -> logs/P_3.pkl
python run.py B2-ord 1     # baseline B2 with the alternative stage order
python analyze.py          # needs every run in scripts/jobs.txt
```

The other method codes are `P-tau1.5`, `P-tau2.2`, `P-m1`, `P-m3`, `P-lam0.3` and `P-lam3`, which change one setting of the proposed agent, and `P-ord` / `B2-ord`, which use the alternative stage order (fog, new task, slope, GPS loss, flat).

**Figures 1–5 of the write-up** (diagrams and formula-based plots):

```bash
cd figures
python make_diagrams.py
python make_analytic_graphs.py
```

## Repository layout

```
src/
  twin.py       simulator: physics, sensors, the 5 stages and 5 held-out conditions
  nets.py       NumPy networks (ensemble dynamics model with per-context heads, MLP, Adam)
  agents.py     world-model agent, PPO, oracle and random controllers
  run.py        runs one method with one seed and saves a log
  analyze.py    turns all logs into the tables and figures
figures/        scripts for the architecture/curriculum diagrams and analytic plots
scripts/        run_all.sh, smoke_test.py, jobs.txt (the 120 runs)
results/        results.json from the original runs, for comparison
docs/
  CODE_GUIDE.md walkthrough of the code, file by file
  images/       figures used in this README
exploratory/    generative latent world-model agent (see below)
```

If you want to understand the code rather than just run it, start with [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md). It goes through each file in the order things happen during a run.

## About the "generative" part

The repo name comes from the full design I'm working toward: a generative latent world model (an RSSM, as in PlaNet and Dreamer) learned directly from observations, with an actor-critic trained inside the model's imagination. That version is in `exploratory/`. It runs, but at this small training budget it was unstable. Some seeds learned the first stage almost perfectly and others never converged, and a target critic, more data and latent planning didn't fix that.

None of the results above come from it. The results come from the simpler ensemble world model in `src/`, which was stable enough to say something about the continual-learning mechanisms. The `exploratory/` code needs JAX (`pip install -r exploratory/requirements.txt`).

## Limitations

This is a pilot, not a full study:

- The simulator is deliberately simple, a point mass with about ten lines of physics, and fog is modelled only as GPS noise. There are no cameras or LiDAR.
- The networks are small, each run is about 10,000 environment steps, and the PPO baseline is feed-forward and far below its usual training budget.
- The novelty threshold and other coefficients were set before the main runs and then varied one at a time; they weren't tuned on a separate validation stream.

The natural next step is to run the same protocol in a proper physics simulator with image observations.

## Software

The reported runs used Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11 on a 2-core Linux VM with no GPU. On the same versions the runs reproduce exactly; on other versions the last decimal places may differ.

## Contact

Raghab Singh, University of South Dakota
