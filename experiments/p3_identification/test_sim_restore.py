import copy
import inspect
import numpy as np
import torch
import gym
import d4rl

from algorithms.finetune import cal_ql as core

assert not torch.cuda.is_available()

env = gym.make("hopper-medium-v2")
env.seed(42)

obs = env.reset()
raw = env.unwrapped
sim = raw.sim

rng = np.random.default_rng(42)

print("Environment:", type(env))
print("Unwrapped:", type(raw))
print("Observation shape:", obs.shape)
print("Action shape:", env.action_space.shape)

# Identify wrappers whose counters must be restored.

wrappers = []
obj = env

while hasattr(obj, "env"):
    wrappers.append(obj)
    print("Wrapper:", type(obj).__name__)
    obj = obj.env

def capture():

    timers = []

    for wrapper in wrappers:
        if "_elapsed_steps" in vars(wrapper):
            timers.append((
                wrapper,
                wrapper._elapsed_steps,
            ))

    return {
        "sim": copy.deepcopy(sim.get_state()),
        "timers": timers,
        "rng": copy.deepcopy(raw.np_random),
        "obs": raw._get_obs().copy(),
    }

def restore(snapshot):

    sim.set_state(copy.deepcopy(snapshot["sim"]))
    sim.forward()

    raw.np_random = copy.deepcopy(snapshot["rng"])

    for wrapper, elapsed in snapshot["timers"]:
        wrapper._elapsed_steps = elapsed

    np.testing.assert_allclose(
        raw._get_obs(),
        snapshot["obs"],
        atol=1e-10,
        rtol=1e-10,
    )

def rollout(actions):

    observations = []
    rewards = []
    dones = []

    for action in actions:

        obs, reward, done, info = env.step(action)

        observations.append(obs.copy())
        rewards.append(float(reward))
        dones.append(bool(done))

        if done:
            break

    return (
        np.asarray(observations),
        np.asarray(rewards),
        np.asarray(dones),
    )

for trial in range(5):

    env.reset()

    # Reach a noninitial simulator state.

    for _ in range(trial * 5):

        action = rng.uniform(
            -.2, .2,
            size=env.action_space.shape,
        )

        _, _, done, _ = env.step(action)

        if done:
            env.reset()

    snapshot = capture()

    actions = rng.uniform(
        -.5, .5,
        size=(25, *env.action_space.shape),
    )

    first = rollout(actions)

    restore(snapshot)

    second = rollout(actions)

    np.testing.assert_allclose(
        first[0], second[0],
        rtol=1e-8, atol=1e-8,
    )

    np.testing.assert_allclose(
        first[1], second[1],
        rtol=1e-8, atol=1e-8,
    )

    np.testing.assert_array_equal(
        first[2], second[2],
    )

    print(
        f"[PASS] trial={trial} "
        f"steps={len(first[1])} "
        f"return={first[1].sum():.8f} "
        f"max_obs_error="
        f"{np.max(np.abs(first[0]-second[0])):.3e}",
        flush=True,
    )

print("\n===== NORMALIZATION SOURCE =====")

print(inspect.getsource(core.wrap_env))

env.close()

print("ALL SIMULATOR RESTORATION TESTS PASSED")
