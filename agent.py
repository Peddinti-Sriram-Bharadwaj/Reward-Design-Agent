from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
import numpy as np

def train_and_evaluate(env, device, timesteps=3000):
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
    
    # Generate mock feedback based on the performance
    feedback = f"The agent achieved a mean reward of {mean_reward:.2f} over 5 episodes."
    if mean_reward < 20:
        feedback += " This is poor performance for CartPole. The agent is falling over too quickly. Please adjust the reward to better penalize instability."
    else:
        feedback += " The agent is learning to balance, but try to optimize for even greater stability."
        
    return feedback, mean_reward
