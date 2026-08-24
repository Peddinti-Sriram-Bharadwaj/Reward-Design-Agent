import numpy as np


def compute_reward(obs, action, original_reward, terminated, truncated, info):
    """Custom reward function for BipedalWalker-v3.

    Goal: Walk forward as fast as possible without falling over.
    """
    # Unpack relevant observations
    hull_angle = obs[0]  # Hull angle in radians
    hull_angular_vel = obs[1]  # Hull angular velocity
    vel_x = obs[2]  # Forward velocity (x)
    vel_y = obs[3]  # Vertical velocity (y)

    # 1. Forward Speed Reward
    # Strongly penalize backwards motion, reward high forward velocity
    reward_forward = 2.5 * vel_x if vel_x > 0 else 4.0 * vel_x

    # 2. Stability and Posture Penalties
    # Keep hull upright and minimize aggressive tilting/rocking
    penalty_posture = 1.2 * (hull_angle**2) + 0.15 * (hull_angular_vel**2)

    # 3. Motion Smoothness Penalty
    # Discourage excessive bouncing up and down
    penalty_vertical = 0.25 * (vel_y**2)

    # 4. Energy Efficiency Penalty
    # Small penalty on motor torque usage to prevent jittery actions
    penalty_action = 0.01 * np.sum(np.square(action))

    # 5. Survival Bonus
    # Encourages the agent to stay upright and keep walking
    alive_bonus = 0.15

    # 6. Severe Fall Penalty
    # Detect fall via terminated flag combined with low original environment reward
    penalty_fall = 0.0
    if terminated and original_reward <= -100.0:
        penalty_fall = 100.0

    # Total reward calculation
    total_reward = (
        reward_forward
        + alive_bonus
        - penalty_posture
        - penalty_vertical
        - penalty_action
        - penalty_fall
    )

    return float(total_reward)