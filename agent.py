from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
import numpy as np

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
    
    # Generate generic feedback based on the performance
    feedback = f"The agent was trained for {timesteps} timesteps. It achieved a mean reward of {mean_reward:.2f} with a standard deviation of {std_reward:.2f} over 5 evaluation episodes."
    
    if mean_reward < 0:
        feedback += "\nThis indicates very poor performance (negative returns). The agent is likely failing early or accumulating penalties. Please adjust the reward function to guide it better."
    else:
        feedback += "\nThe agent is making positive progress, but please try to optimize the reward function for even higher performance and stability."
        
    return feedback, mean_reward, model
