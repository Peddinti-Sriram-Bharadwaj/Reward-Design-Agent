import numpy as np


def compute_reward(obs, action, original_reward, terminated, truncated, info):
    """Computes a custom reward for BipedalWalker-v3 anchored to original_reward with subtle posture shaping.

    Obs key indices:
    obs[0]: hull angle (-pi to +pi)
    obs[1]: hull angular velocity
    obs[2]: horizontal velocity
    obs[3]: vertical velocity
    """
    hull_angle = obs[0]
    hull_ang_vel = obs[1]

    # 1. Base reward: Leverage the env's standard forward progress & fall detection (-100 on fall)
    reward = original_reward

    # 2. Gentle posture shaping penalties (scaled to ~ -0.01 to -0.1 range per step)
    # Penalize torso pitch away from horizontal (0.0 rad)
    angle_penalty = -0.1 * (hull_angle**2)

    # Penalize excessive torso rotation rate to prevent tipping/flipping
    ang_vel_penalty = -0.02 * (hull_ang_vel**2)

    # 3. Small survival bonus to encourage staying upright and preventing premature falls early in training
    survival_bonus = 0.05 if not terminated else 0.0

    # Combine shaping terms
    reward += angle_penalty + ang_vel_penalty + survival_bonus

    return float(reward)