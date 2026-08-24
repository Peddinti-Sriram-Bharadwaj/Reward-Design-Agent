import numpy as np


def compute_reward(obs, action, original_reward, terminated, truncated, info):
    """Refined reward function for BipedalWalker-v3.

    Incentivizes dynamic forward motion and higher walking speed to overcome
    timid crawling/leg-dragging behavior while maintaining hull stability.
    """
    hull_angle = obs[0]
    hull_angular_vel = obs[1]
    x_vel = obs[2]
    y_vel = obs[3]

    # Reward forward progress strongly; heavily penalize backward motion
    if x_vel > 0:
        forward_reward = 2.5 * x_vel
    else:
        forward_reward = 4.0 * x_vel

    # Bonus for maintaining efficient forward speed to break out of low-speed shuffling
    speed_bonus = 0.5 * max(0.0, x_vel - 0.5)

    # Moderate posture penalties to keep the hull level without making the agent overly cautious
    angle_penalty = -1.0 * (hull_angle**2)
    ang_vel_penalty = -0.1 * (hull_angular_vel**2)

    # Penalize excessive vertical bouncing
    y_vel_penalty = -0.05 * (y_vel**2)

    total_reward = (
        original_reward
        + forward_reward
        + speed_bonus
        + angle_penalty
        + ang_vel_penalty
        + y_vel_penalty
    )

    return float(total_reward)