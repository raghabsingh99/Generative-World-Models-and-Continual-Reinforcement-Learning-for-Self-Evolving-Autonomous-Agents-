# Exploratory: generative latent world model (development runs only)

These files are the reduced-scale implementation of the full design in Sections II–IV of the manuscript:

- `dreamer.py`: a stochastic recurrent state-space model (RSSM, Eqs. 2–3) learned from raw observations, with decoders for observation, reward, safety cost and continuation, plus an actor-critic trained on imagined rollouts (Eq. 6). It also contains the same continual-learning layer as the main agent (novelty score, context embeddings, partitioned replay, EWC, uncertainty penalty and fallback), and an optional latent planner (`planner=True`, off by default).
- `ppo_rec.py`: recurrent (GRU) PPO and a continual PPO variant with EWC.
- `run2.py`: the same protocol as `src/run.py` for these agents.
- `jnn.py`: small JAX helpers (layers, GRU, Adam).

**Status:** at the pilot's interaction budget, this agent was unstable across random seeds. Some seeds reached near-oracle performance on the first stage, while others failed to converge. Adding more data, a slow target critic and latent planning did not fix this. No result from this code appears in the paper's tables or figures; the limitations section describes it as exploratory.

This folder was rebuilt from the original draft by re-applying each recorded development change in order. It may differ in small details from the files used during development.

## Run

```bash
pip install -r requirements.txt
cd exploratory
python run2.py P 1        # writes logs/P_1.pkl; needs src/ (found automatically)
```
