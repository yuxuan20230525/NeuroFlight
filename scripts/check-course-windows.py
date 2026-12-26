"""Seeded synthetic promotion study, no model loading or environment steps."""
import argparse
import json
from math import gcd

import numpy as np

from neuroflight.envs.goal_v2_task import DEFAULT_COURSE
from neuroflight.envs.motion import MODES
from neuroflight.envs.unified_course import DEFAULTS, STAGES, TASKS, TRACKS


def generate(stage, n, length, rng, stratified):
    mix = DEFAULTS["mix_percent"][stage]
    quota = np.array([mix[k] for k in TASKS])
    m = len(MODES)
    if not stratified:
        return rng.choice(len(TASKS), size=(n, length), p=quota/100), rng.integers(m, size=(n, length))
    block = np.repeat(np.arange(len(TASKS)), quota // gcd(*quota))
    tiled = np.tile(block, (n, length//len(block), 1))
    task = rng.permuted(tiled, axis=-1).reshape(n, length)
    modes = np.zeros_like(task)
    for k in TRACKS:
        mask = task == TASKS.index(k)
        # One new shuffled permutation per three occurrences of this trajectory kind.
        amount = int(mask[0].sum())
        decks = np.tile(np.arange(m), (n, (amount+m-1)//m, 1))
        modes[mask] = rng.permuted(decks, axis=-1).reshape(n, -1)[:, :amount].reshape(-1)
    return task, modes


def study(stage, n, windows, seed, stratified):
    width = DEFAULT_COURSE["window_episodes"]
    rng = np.random.default_rng([seed, STAGES.index(stage), int(stratified)])
    length = windows*width
    task, modes = generate(stage, n, length, rng, stratified)
    moving = np.isin(task, [TASKS.index(k) for k in TRACKS])
    active = [k for k in TASKS if DEFAULTS["mix_percent"][stage][k]]
    hardest = TASKS.index(active[-1])
    kinds = [task == TASKS.index(k) for k in active]
    groups = [moving & (modes == j) for j in range(len(MODES))]

    def rolling(mask):
        cumulative = np.pad(mask.cumsum(axis=1, dtype=np.int32), ((0,0),(1,0)))
        return cumulative[:, width:] - cumulative[:, :-width]

    absolute = [rolling(mask) for mask in kinds]
    heading = [rolling(mask) for mask in groups]
    need = np.ceil(rolling(moving) * DEFAULTS["mode_min_fraction"])
    sufficient = (np.minimum.reduce(absolute) >= DEFAULTS["task_min_samples"]) & (np.minimum.reduce(heading) >= need)
    out = dict(n=n, first_window_empty_group=float((np.minimum.reduce(absolute+heading)[:,0]==0).mean()),
               first_window_missing_quota=float((~sufficient[:,0]).mean()))
    # True per-episode probabilities, independent conditional on the sampled mission.
    for event, probability in (("uniform_95",.95), ("hard_65_others_99", np.where(task==hardest,.65,.99)),
                               ("hard_always_fails",task!=hardest)):
        success = rng.random(task.shape)<probability
        overall = rolling(success)>width*DEFAULT_COURSE["success_threshold"]
        ok = overall & sufficient
        for mask, samples in zip(groups, heading, strict=True):
            ok &= rolling(mask & success) >= DEFAULTS["mode_success_floor"]*samples
        counts = [rolling(mask & success) for mask in kinds]
        result = out[event] = {"overall_first": float(overall[:,0].mean())}
        for floor in (.75,.80,.85,.90):
            passed = ok.copy()
            for samples, hits in zip(absolute, counts, strict=True):
                passed &= hits >= floor*samples
            any_hit = passed.any(axis=1)
            first = width + np.argmax(passed[any_hit], axis=1)
            result[str(floor)] = dict(first=float(passed[:,0].mean()), within_budget=float(any_hit.mean()),
                wait_p50_p95_among_passed=np.percentile(first,[50,95]).tolist() if len(first) else None)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(dict(seed=args.seed, episodes=400, synthetic=True,
        stages={k:{label:study(k,args.trials,4,args.seed,layered)
                   for label,layered in (("iid",False),("shuffled",True))} for k in STAGES}),indent=2))
