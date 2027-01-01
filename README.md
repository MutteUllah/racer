# Racer: a world model for a mini car-racing game

Given one frame of the game and a steering action, this model predicts the next frame,
the reward, and whether the car leaves the track. When it runs on its own predictions,
it "dreams" the drive with the game switched off.

## Project details

- **Paper:** [World Models](https://arxiv.org/abs/1803.10122), David Ha and Jürgen Schmidhuber, 2018
- **What we built:** the paper's Vision and Memory parts. There is no controller, policy
  or agent, and nothing is optimised for reward.
- **Dataset:** 120 episodes (21,420 frames) recorded from the mini car-racing simulator
  in this repo
- **Model:** a convolutional VAE and a GRU with a mixture density head
- **Result:** close to the best possible one step ahead, and good for about 15 steps on
  its own predictions
- **Hardware:** CPU only. The full run, from collecting the data to the final figures,
  took 23 minutes on 2 cores.

<a name="4-open-loop-dreams-one-real-frame-then-80-steps-alone"></a>

## Demo

The model gets one real frame and the steering, then runs 80 steps alone.

![The real drive next to the model's dream, for three test episodes](figures/2_open_loop.png)

"Reality" is the game and "imagination" is the model. These are the first three held-out
episodes longer than 80 steps, not the best three.

To steer the dream yourself, see [Run it](#run-it).

## Dataset

`collect.py` records the data from the mini car-racing simulator in this repo. It is not
OpenAI Gym's CarRacing, which the paper used.

- **Game:** a top-down view of a looped track. The car moves at a fixed speed, steering
  (-1 to 1) is the only control, and every episode gets a new random track.
- **Driver:** a simple script that follows the road, with random steering noise. Half of
  the episodes use more noise, so the data also covers the edges of the track.
- **Saved at each step:** the 64x64 colour frame, the steering, the reward, whether the
  episode ended, and the car's offset from the centre line (not used in training).
- **Reward:** highest on the centre line, 0 when the car leaves the track.
- **Size:** 120 episodes of up to 250 steps, 21,420 frames in total. In 56 episodes the
  car leaves the track.
- **Split:** episodes 0-109 for training, 110-119 held out for testing.

[ENV.md](ENV.md) describes the simulator in full.

## Model

```
frame x_t --encoder--> z_t (16) --+
                                  +--> GRU (h: 64) --> mixture over z_{t+1}   (240 numbers)
steering a_t (1) -----------------+                --> reward r_t
                                                   --> P(car leaves the track)
z_{t+1} --decoder--> frame x_{t+1}
```

| Part | What it does | Parameters |
|---|---|---|
| **Vision (V)** | A convolutional VAE. It squeezes each frame into 16 numbers, and can draw a frame back from them. | 1,580,771 |
| **Memory (M)** | A GRU. From those 16 numbers and the steering, it predicts the next 16 numbers, the reward, and the chance that the car leaves the track. | 31,666 |

V is trained first. M is then trained on V's 16 numbers.

<details>
<summary><b>Layers, losses and training settings</b></summary>

**Vision.** Four stride-2 convolutions (32, 64, 128, 256 channels, 4x4 kernels,
padding 1), then linear heads for a mean and a log-variance. The decoder mirrors it and
ends in a sigmoid. Loss = squared pixel error summed over pixels, averaged over the
batch, + KL.

**Memory.** The GRU reads `[z_t, a_t]`. From `h_t`, one linear layer emits a weight, a
mean and a log standard deviation for 5 components in each of 16 dimensions. Two more
linear heads give reward and termination.

```
loss = -log p(z_{t+1} | mixture)  +  100 * reward MSE  +  10 * termination BCE
```

We chose the two weights ourselves. The latent term sums over 16 dimensions and drowns
out the others. With weights of 10 and 1 the termination head caught at most 5 of 10
exits on the tuning split; with 100 and 10 it caught 7 to 9 at full training length.

M trains on whole episodes from t=0 with h=0, padding masked, and z resampled from the
VAE posterior every epoch.

**Two details in the data that are easy to get wrong**

- `done` is also 1 when the 250-step clock runs out. No frame shows the clock, so the
  termination head is trained only on real exits (`done` with reward 0): 48 of the 110
  training episodes.
- The frame after an episode's last step is not saved. That step therefore counts for
  reward and termination, but not for next-latent prediction.

</details>

<details>
<summary><b>Why M predicts a mixture and not one average</b></summary>

A network trained with MSE learns the conditional *average* of the possible futures. When
the future is uncertain that average can be useless: if the road beyond the view may bend
left or right, the average of the two is a blur in between, and that blur is not a state
the game can be in.

For a single prediction this is only ugly. For a dream it is fatal, because each output
becomes the next input: a blur goes in, and the next step is predicted from something
that never occurs. A mixture can put separate weight on "left" and "right", and sampling
picks one of them, which is a valid state to continue from.

In this game the effect should be modest, because the default tracks bend smoothly and
one step is almost deterministic. We did not train an MSE-only version, so we have no
measured gain to report. What we did measure is that the predicted uncertainty is honest:
real errors are 1.07x the predicted standard deviation, and 66% fall within one standard
deviation (a perfect Gaussian gives 68%).

</details>

## Results

All results are on the 10 held-out episodes, which neither V nor M saw in training.

- **One step ahead it is close to the best possible.** Latent error is 20x below
  "nothing changes". Pixel error is 0.0023 against a VAE floor of 0.0019.
- **On its own predictions it is good for about 15 steps.** By step 18 the median dream
  is halfway to being an unrelated frame. After that it usually shows a plausible road,
  but not the real one.
- **It cannot imagine being off the road.** It never saw that, and it breaks there. See
  [Limitations](#limitations).

The **VAE floor** is the error left when V redraws the real next frame, so no prediction
made through its 16 numbers can beat it.

### One step ahead

The model gets the real frame and action, and predicts the next frame.

| 1,392 predictions | latent MSE | latent MSE, active dims | pixel MSE |
|---|---|---|---|
| nothing changes (baseline) | 0.0995 | 0.1384 | 0.01856 |
| **world model** | **0.0050** | **0.0060** | **0.00232** |
| VAE floor (best possible) | - | - | 0.00191 |

The model closes 98% of the pixel gap between the baseline and the floor. The error that
remains sits on the road's edge lines.

![One step ahead: real frame, prediction and error](figures/1_one_step.png)

### Long dreams

The model gets one real frame, then runs on its own predictions. The [demo](#demo) shows
three of these runs.

| Step | world model | frozen first frame | VAE floor | road overlap | reward error |
|---|---|---|---|---|---|
| 1 | 0.0041 | 0.0182 | 0.0019 | 0.98 | 0.008 |
| 5 | 0.0056 | 0.0399 | 0.0019 | 0.98 | 0.010 |
| 10 | 0.0113 | 0.0435 | 0.0017 | 0.96 | 0.011 |
| 15 | 0.0191 | 0.0438 | 0.0018 | 0.93 | 0.018 |
| 20 | 0.0258 | 0.0433 | 0.0017 | 0.89 | 0.057 |
| 30 | 0.0344 | 0.0419 | 0.0018 | 0.78 | 0.122 |
| 40 | 0.0376 | 0.0404 | 0.0019 | 0.70 | 0.321 |
| 80 | 0.0398 | 0.0443 | 0.0017 | 0.71 | 0.155 |

(Pixel MSE, 7 episodes. An unrelated real frame scores 0.045, with road overlap 0.52.
Reward error is mean absolute error.)

![Error against the number of steps dreamed](figures/3_error_vs_horizon.png)

**It stops being trustworthy at about step 15.** We call a dream lost when its pixel
error is halfway from the floor to an unrelated frame. The median episode gets there at
step 18, the worst at 13, the best at 36.

There is a physical reason. The car sees about 14 steps of road ahead. Beyond that, all
the road it reaches was outside the one real frame, so the model has to guess the bend.
From about step 35 to step 50 its reward predictions are worse than guessing the average.

Warming up with 10 real frames helps: rollouts started in mid-episode are lost at step
21, against 12 from a cold start.

Sampling from the mixture scores slightly worse than its mean (0.0137 against 0.0113 at
step 10). That is expected, because squared error favours averages.

### Reward and leaving the track

| Reward prediction, given real frames | MSE |
|---|---|
| always guess the training mean | 0.06701 |
| repeat the previous real reward | 0.00135 |
| **world model** | **0.00018** |

Mean absolute error is 0.009. It doubles to 0.018 near the track edge (reward below 0.5).

The model caught **7 of 8** exits from the track at p > 0.5, with 1 false alarm in 1,394
steps, within 3 steps of a real exit. It missed one exit completely (p = 0.04).

### More tests

<details>
<summary><b>Does the dream obey the steering?</b></summary>

The viewer depends on this. One steering value is held from the first frame of each
held-out track. We compare when the real car leaves the road with when the dream says it
does.

| Steering held | exits noticed | typical gap when noticed | road overlap until the exit |
|---|---|---|---|
| straight | 10 of 10 | 0 steps | 0.95 |
| full left | 10 of 10 | 0 steps | 0.82 |
| full right | **7 of 10** | 2 steps | 0.87 |

</details>

<details>
<summary><b>Why the first prediction of an episode is weak</b></summary>

We expected it to be unusually bad, and it is. But the cause is not that one frame hides
the car's heading.

| Latent MSE | at t = 0 (10 episodes) | at t >= 12 |
|---|---|---|
| world model | **0.0182** | 0.0050 |
| probe with no memory: one frame + action | 0.0028 | 0.0048 |

The first prediction is **3.6x worse** than later ones. If one frame hid the car's
heading, a network that sees only one frame would be bad too. So we trained a small one
as a measuring instrument. It is **6.5x better** than the GRU at t=0, and as good as the
GRU with full history later on. The frame is drawn from the car's point of view, so the
heading is visible as the angle of the road.

What hurts is the empty memory. The GRU relies on a "warmed-up" h, and each episode gives
it just one example of h=0. Resetting h in mid-episode shows the cost:

![Error after the memory is reset](figures/4_first_prediction.png)

With h=0 the error is 38x that of the full history. It is still about 2x after 8 real
steps and 1.4x after 12. This is a harsh test, since the model never trained on h=0 in
mid-episode. The likely fix is to also start training sequences at random points in an
episode; we trained only from the start of each one.

</details>

<details>
<summary><b>How much of a frame the 16 numbers keep</b></summary>

**11 of 16 latent dimensions are active** (more than 0.1 nats of KL). Eight carry most of
the information, three carry a little, and five are essentially noise. The looser
"variance of the mean > 0.01" test would count 15. Held-out reconstruction error is 23.5
summed over the frame, against 20.1 on training frames.

![Real frames and the VAE's copies](figures/5_vision.png)

</details>

<details>
<summary><b>How the settings were chosen</b></summary>

Settings were chosen on a separate split inside the training episodes (`WM_DEV=1`). The
final model was trained once, and no setting was changed after seeing the held-out
results.

</details>

## Limitations

- **Off the road it falls apart.** Recordings stop when the car leaves the track, so the
  model has never seen open grass. Instead it draws broken road, and then often invents a
  new road under the car. In 3 of 10 full-right runs it never reported the exit at all:

  ![The dream inventing a road after the real car has left the track](figures/6_failure_off_road.png)

- **Long dreams are fiction.** After about 20 steps, treat the picture as "a road" and not
  "this road".
- **Imagined exits are unreliable late on.** In 4 of the 7 80-step dreams the model
  declared an exit (steps 42, 42, 71 and 73). The real car never left the road.
- **The first few steps are weak**, because the memory starts empty. See
  [More tests](#more-tests).
- **The test set is small.** It is 10 episodes, 7 of them for the long dreams, all from
  the edge-seeking half of the data, with one training run. Read the horizon as "roughly
  13 to 20 steps".
- **Only the default tracks were tested**, not the `set_wavy(True)` family.

## Run it

The commands are for Windows PowerShell. No GPU or compiler is needed.

### Steer the dream

```powershell
python -m pip install -r requirements.txt
python viewer.py
```

This works straight away, because the trained weights are included.

| Key | Action |
|---|---|
| Left / Right | steer (ramps up while held) |
| R | take a new real frame and start again |
| M | switch between the mixture's mean and a sample |
| Space | pause |
| + / - | speed |
| Esc | quit |

Try short taps. The road always curves, so driving straight leaves it within about 20
steps, and so does holding a key. When the model thinks the car is off the track, the
status line turns red. The dream continues, but what follows means little, so press R.

<details>
<summary><b>How we know the game is switched off</b></summary>

`env.reset()` draws one frame and the simulator object is deleted. `env.step()` is never
called in that file; we counted the calls during a test session and got 0. The red banner
says so on screen, and the one real frame stays visible beside the dream.

In this environment **positive steering is left**, so the Left key sends +1.

</details>

### Train it yourself

```powershell
python collect.py           # 17 s, writes data\ (369 MB)
python train_vision.py      # 15 min
python train_memory.py      # 7 min
python evaluate.py          # 1 min, writes figures\ and metrics.json
```

Run them in this order, because each step needs the one before it. Times are for a 2-core
2.3 GHz CPU. Retraining overwrites the included weights. `collect.py` prints a notice
about using the NumPy environment. That is expected.

For a quick but worse run, set fewer epochs:

```powershell
$env:WM_VAE_EPOCHS=5; $env:WM_MEM_EPOCHS=100; python train_vision.py; python train_memory.py
Remove-Item Env:WM_VAE_EPOCHS, Env:WM_MEM_EPOCHS      # back to normal
```

**Tested on:** Linux, Python 3.12, PyTorch 2.16. Every script was run there from a clean
copy, and the viewer was driven with simulated key presses on a virtual display. It has
**not** been run on Windows. The code avoids the usual problems (no compiler, no worker
processes, no hard-coded paths).

## Files

| File | Purpose |
|---|---|
| `collect.py` | records the dataset |
| `env.py`, `env_py.py`, `src\env.c`, `ENV.md` | the racing simulator and its notes |
| `wm_models.py` | the VAE, the GRU + mixture head, the losses, the dream loop |
| `wm_common.py` | data loading and the train / held-out split |
| `train_vision.py`, `train_memory.py` | training |
| `evaluate.py` | the results and figures on this page |
| `viewer.py` | steer the dream |
| `checkpoints\`, `figures\`, `metrics.json` | trained weights, figures and results of this run |

## Group members

| Name | Roll no. |
|---|---|
| Mutte Ullah | F23BARIN1M01099 |
| Muhammad Rehan | F23BARIN1M01173 |
| Rana Muhammad Ateeb | F23BARIN1M01159 |
| Maryam Gull | F23BARIN1M01080 |
| Uswa Ejaz | F23BARIN1M01094 |
