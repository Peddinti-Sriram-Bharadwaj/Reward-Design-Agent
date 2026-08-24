import numpy as np


def compute_reward(obs, action, original_reward, terminated, truncated, info):
    """Refined reward shaping for BipedalWalker-v3.

    Focuses on promoting forward progress, keeping the hull level,
    and encouraging grounded balance without over-penalizing actions.
    """
    hull_angle = obs[0]
    hull_angular_velocity = obs[1]
    vel_x = obs[2]
    vel_y = obs[3]
    leg1_contact = obs[8]
    leg2_contact = obs[13]

    # 1. Upright posture reward (maximizes when hull is horizontal)
    upright_reward = 0.3 * np.cos(hull_angle)

    # 2. Forward movement incentive (strong reward for positive velocity)
    forward_reward = 1.5 * max(0.0, vel_x)

    # 3. Penalize excessive hull rotational motion and vertical bouncing
    stability_penalty = 0.05 * abs(hull_angular_velocity) + 0.05 * abs(vel_y)

    # 4. Encourage foot contact while moving forward
    has_contact = (leg1_contact > 0.5) or (leg2_contact > 0.5)
    contact_bonus = 0.1 if (has_contact and vel_x > 0.0) else 0.0

    shaped_reward = (
        original_reward
        + upright_reward
        + forward_reward
        + contact_bonus
        - stability_penalty
    )

    return float(shaped_reward)