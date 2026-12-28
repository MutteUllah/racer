# The mini car-racing environment

Pre-built and tested. This is only the data source for the project — there is no
model code here.

* **Action** — one number in `[-1, 1]`, steering. The car moves forward at a fixed speed.
* **Observation** — `64 x 64 x 3` uint8, an egocentric top-down view. The car sits at a
  fixed pixel and always points up, so the frame shows the road *relative to the car*.
* **Reward** — `1 - d²` where `d` is lateral offset from the centreline as a fraction of
  track half-width, minus `0.01 a²`. Leaving the track ends the episode.
* **Episode** — up to 250 steps, about 1.4 laps. Each episode gets a freshly sampled track.

## Files

| file | what it is |
|---|---|
| `src/env.c` | the environment: track geometry, dynamics, renderer |
| `env.py` | loads the compiled C library, or falls back to NumPy automatically |
| `env_py.py` | pure-NumPy port — identical behaviour, no compiler needed |
| `collect.py` | runs episodes under an exploratory policy and saves them |

Compiling is optional and only speeds up data collection (1s vs 12s):

```
Linux/macOS      gcc -O3 -shared -fPIC -o src/libenv.so src/env.c -lm
Windows MinGW    gcc -O3 -shared -o src/libenv.dll src/env.c
Windows MSVC     cl /O2 /LD src/env.c /Fe:src/libenv.dll
```

## API

```python
from env import RaceEnv, collect, set_wavy

env = RaceEnv(max_T=250)
obs = env.reset(seed=0)            # (64,64,3) uint8
obs, reward, done = env.step(0.3)  # steering in [-1,1]
env.offset                         # signed lateral offset / half-width, for diagnostics
env.direction                      # +1 / -1 around the loop
set_wavy(True)                     # harder track family: curvature changes sign

# bulk collection (what collect.py uses)
F, A, R, D, L, O = collect(seed0=1000, n_ep=60, max_T=250, noise=0.40, bias=0.85)
# F frames (n,T,64,64,3) uint8 | A actions | R rewards | D done flags
# L episode lengths           | O signed lateral offset per step
```

`collect.py` writes `data/frames.npy` (369 MB for 120 episodes), plus `acts.npy`,
`rews.npy`, `dones.npy`, `lens.npy`, `offs.npy`. Always slice an episode by its length:
rows past `lens[i]` are padding.

## Notes

* Uniform random steering leaves the track in ~20 steps and gives almost no useful driving
  data. `collect.py` uses a weak PD driver plus temporally-correlated noise at two noise
  levels, so the data sweeps the full width of the track and still contains off-track
  terminations (56 of 120 episodes end early).
* `collect.py` holds out nothing by itself — reserve the last 10 episodes for validation.
* A single frame reveals the travel direction on the default track family, so the
  environment is close to fully observed. `set_wavy(True)` makes it less so.
* The RNG draw order is fixed, so the same seeds regenerate the same data bit-for-bit.
