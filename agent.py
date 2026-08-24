from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
import numpy as np
import gymnasium as gym
import os
import glob

def train_and_evaluate(env, device, timesteps=50000):
    print(f"Training PPO agent for {timesteps} timesteps on {device}...")
    
    # stable-baselines3 requires env to be wrapped in a Monitor sometimes to log stats properly, 
    # but for simple evaluation we can use it directly or wrap it.
    env = Monitor(env)
    
    model = PPO("MlpPolicy", env, verbose=0, device=device)
    
    # Train
    model.learn(total_timesteps=timesteps)
    
    print("Evaluating policy...")
    # Evaluate
    mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=5)
    print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    
    print("Recording evaluation video...")
    video_folder = "videos"
    os.makedirs(video_folder, exist_ok=True)
    for f in glob.glob(f"{video_folder}/*.mp4"):
        os.remove(f)
        
    env_id = env.unwrapped.spec.id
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
    feedback = f"The agent was trained for {timesteps} timesteps. It achieved a mean reward of {mean_reward:.2f} with a standard deviation of {std_reward:.2f} over 5 evaluation episodes."
    
    if mean_reward < 0:
        feedback += "\nThis indicates very poor performance (negative returns). The agent is likely failing early or accumulating penalties. Please adjust the reward function to guide it better."
    else:
        feedback += "\nThe agent is making positive progress, but please try to optimize the reward function for even higher performance and stability."
        
    return feedback, mean_reward, model, video_path
