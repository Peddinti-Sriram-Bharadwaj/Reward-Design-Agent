import numpy as np


def compute_reward(obs, action, original_reward, terminated, truncated, info):
    """Refined reward function for BipedalWalker-v3.

    Substantially reduces hull angle penalization so it does not overwhelm the
    forward progress incentive, preventing the robot from collapsing into a passive
    crouched position.
    """
    # Extract state components
    hull_angle = obs[0]
    hull_angular_velocity = obs[1]
    vy = obs[3]

    # Rescaled posture penalty to maintain step rewards near the original magnitude (-1 to +1 scale)
    angle_penalty = 0.2 * (hull_angle**2) + 0.05 * abs(hull_angle)

    # Keep stability penalties at their proven stable settings
    angular_vel_penalty = 0.03 * (hull_angular_velocity**2)
    vertical_vel_penalty = 0.05 * (vy**2)

    # Combine shaping with original reward
    reward = (
        original_reward
        - angle_penalty
        - angular_vel_penalty
        - vertical_vel_penalty
    )

    return float(reward)