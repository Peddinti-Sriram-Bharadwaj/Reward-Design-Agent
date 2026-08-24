import numpy as np


def compute_reward(obs, action, original_reward, terminated, truncated, info):
    """Computes a refined reward for BipedalWalker-v3 to encourage stable standing

    and forward movement while preventing early falls.
    """
    hull_angle = obs[0]
    hull_ang_vel = obs[1]
    vel_x = obs[2]
    vel_y = obs[3]

    # 1. Forward velocity reward
    reward_forward = 2.0 * vel_x

    # 2. Survival bonus for maintaining an upright posture
    reward_alive = 0.2 if abs(hull_angle) < 0.3 else 0.0

    # 3. Posture stability penalty (penalize excessive tilt and spinning)
    penalty_posture = 0.5 * (hull_angle**2) + 0.05 * (hull_ang_vel**2)

    # 4. Action effort penalty
    penalty_effort = 0.01 * np.sum(np.square(action))

    # 5. Fall penalty on early termination (reduced to avoid overwhelming early learning)
    penalty_fall = 0.0
    if terminated and not truncated:
        if original_reward < -50 or abs(hull_angle) > 0.4:
            penalty_fall = 10.0

    shaped_reward = (
        reward_forward
        + reward_alive
        - penalty_posture
        - penalty_effort
        - penalty_fall
    )

    return float(shaped_reward)