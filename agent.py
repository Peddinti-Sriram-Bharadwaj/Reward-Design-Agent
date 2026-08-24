import gymnasium as gym
import os
import glob
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
import numpy as np
from typing import Tuple, Optional
from logger import setup_logger

logger = setup_logger("AgentTrainer")

def train_and_evaluate(env: gym.Env, device: torch.device, timesteps: int = 50000) -> Tuple[str, float, float, PPO, Optional[str]]:
    """
    Trains a PPO agent and evaluates its performance on both the custom and true reward scales.

    Args:
        env (gym.Env): The gym environment (potentially wrapped with a custom reward).
        device (torch.device): The hardware device to run training on.
        timesteps (int): Number of timesteps to train the agent.

    Returns:
        Tuple[str, float, float, PPO, Optional[str]]: A tuple containing:
            - feedback (str): A natural language summary of the training results.
            - mean_reward (float): The mean reward achieved on the custom RDA scale.
            - true_mean_reward (float): The mean reward achieved on the original environment scale.
            - model (PPO): The trained PPO model.
            - video_path (Optional[str]): Path to the recorded evaluation video, if available.
    """
    logger.info(f"Training PPO agent for {timesteps} timesteps on {device}...")
    
    # stable-baselines3 requires env to be wrapped in a Monitor sometimes to log stats properly, 
    # but for simple evaluation we can use it directly or wrap it.
    env = Monitor(env)
    
    model = PPO("MlpPolicy", env, verbose=0, device=device)
    
    # Train
    model.learn(total_timesteps=timesteps)
    
    logger.info("Evaluating policy on RDA reward...")
    mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=5)
    logger.info(f"RDA Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    
    env_id = env.unwrapped.spec.id
    
    logger.info("Evaluating true policy on original environment...")
    true_env = gym.make(env_id)
    true_mean_reward, true_std_reward = evaluate_policy(model, true_env, n_eval_episodes=5)
    logger.info(f"True Mean reward (Original Scale): {true_mean_reward:.2f} +/- {true_std_reward:.2f}")
    
    logger.info("Recording evaluation video...")
    video_folder = "videos"
    os.makedirs(video_folder, exist_ok=True)
    for f in glob.glob(f"{video_folder}/*.mp4"):
        os.remove(f)
        
    record_env = gym.make(env_id, render_mode="rgb_array")
    record_env = gym.wrappers.RecordVideo(record_env, video_folder=video_folder, episode_trigger=lambda x: True, disable_logger=True)
    
    obs, _ = record_env.reset()
    done = False
    truncated = False
    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = record_env.step(action)
    record_env.close()
    
    video_files = glob.glob(f"{video_folder}/*.mp4")
    video_path = video_files[0] if video_files else None
    
    # Generate generic feedback based on the performance
    feedback = f"The agent was trained for {timesteps} timesteps.\nOn your custom RDA reward scale, it achieved a mean reward of {mean_reward:.2f} (+/- {std_reward:.2f}).\nHowever, on the TRUE original environment scale, it only achieved {true_mean_reward:.2f} (+/- {true_std_reward:.2f})."
    
    if true_mean_reward < 0:
        feedback += "\nThis indicates very poor performance (negative returns on the true task). The agent is likely failing early or your custom reward is misaligned. Please adjust the reward function to guide it better."
    elif true_mean_reward > 100.0:
        feedback += "\nCRITICAL INSTRUCTION: The agent is making excellent positive progress! DO NOT make drastic changes. Identify the core components of the current reward function that are working well and KEEP THEM EXACTLY AS THEY ARE. Only make minor, targeted parameter tweaks to fix any remaining visual anomalies to avoid breaking the current performance."
    else:
        feedback += "\nThe agent is making positive progress on the true task, but please try to optimize the reward function for even higher true performance and stability."
        
    return feedback, mean_reward, true_mean_reward, model, video_path
