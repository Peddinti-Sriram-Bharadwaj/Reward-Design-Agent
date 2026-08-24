import numpy as np


def compute_reward(obs, action, original_reward, terminated, truncated, info):
    """Refined reward function for BipedalWalker-v3.

    Encourages forward locomotion while penalizing crouching/idle stillness
    and maintaining upright body orientation.
    """
    hull_angle = obs[0]
    hull_angular_vel = obs[1]
    vel_x = obs[2]
    vel_y = obs[3]

    knee1 = obs[6]
    knee2 = obs[11]

    shaped_reward = original_reward

    # 1. Forward velocity reward (encourages active forward locomotion)
    r_forward = 0.5 * max(0.0, vel_x)

    # 2. Idle / Crouching penalty (penalizes sitting still or lack of forward movement)
    r_idle = -0.1 if vel_x < 0.05 else 0.0

    # 3. Posture penalty (penalizes body tilt and wobbling)
    r_posture = -0.3 * (hull_angle**2) - 0.05 * (hull_angular_vel**2)

    # 4. Vertical velocity damping (suppresses excessive vertical bouncing)
    r_vertical = -0.05 * (vel_y**2)

    # 5. Knee posture (discourages deep crouch/folded leg sitting postures)
    r_knee = -0.05 * (abs(knee1) + abs(knee2))

    shaped_reward += r_forward + r_idle + r_posture + r_vertical + r_knee

    return float(shaped_reward)