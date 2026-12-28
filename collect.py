"""Collect episodes of exploratory driving -> data/frames.npy, acts.npy, rews.npy, ...

Run:  python3 collect.py
Writes to the folder named by WM_DATA, default ./data
"""
import numpy as np, time, os, env

N_EP, MAX_T = 120, 250
OUT = os.environ.get("WM_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
if os.environ.get("WM_WAVY"): env.set_wavy(True)

def main():
    t0 = time.time()
    # two exploration regimes: broad on-track coverage + harder, edge-seeking runs
    F1, A1, R1, D1, L1, O1 = env.collect(1000, N_EP // 2, MAX_T, noise=0.40, bias=0.85)
    F2, A2, R2, D2, L2, O2 = env.collect(5000, N_EP // 2, MAX_T, noise=0.60, bias=0.55)
    F = np.concatenate([F1, F2]); A = np.concatenate([A1, A2])
    R = np.concatenate([R1, R2]); D = np.concatenate([D1, D2])
    L = np.concatenate([L1, L2]); O = np.concatenate([O1, O2])

    os.makedirs(OUT, exist_ok=True)
    for name, arr in [("frames", F), ("acts", A), ("rews", R),
                      ("dones", D), ("lens", L), ("offs", O)]:
        np.save(os.path.join(OUT, name + ".npy"), arr)

    off = np.concatenate([O[i, :L[i]] for i in range(N_EP)])
    print(f"{N_EP} episodes, {L.sum()} frames in {time.time()-t0:.1f}s")
    print(f"  episode length : mean {L.mean():.1f}  min {L.min()}  max {L.max()}")
    print(f"  off-track ends : {(L < MAX_T).sum()}/{N_EP}")
    print(f"  |offset|/width : mean {np.abs(off).mean():.2f}  p95 {np.percentile(np.abs(off),95):.2f}"
          f"  frac>0.8 {np.mean(np.abs(off)>0.8):.3f}")
    print(f"  return/episode : mean {np.mean([R[i,:L[i]].sum() for i in range(N_EP)]):.1f}")
    print(f"  frames.npy     : {F.nbytes/1e6:.0f} MB")

if __name__ == "__main__":
    main()
