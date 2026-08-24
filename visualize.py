import gymnasium as gym
from stable_baselines3 import PPO
from rda import RewardDesignAgent
from environment import RDARewardWrapper
import matplotlib.pyplot as plt
import os
import time
import argparse

def train_baseline(env_name, timesteps):
    print("Training Baseline (Default Reward)...")
    env = gym.make(env_name)
    model = PPO("MlpPolicy", env, verbose=0, device="cpu")
    if timesteps > 0:
        model.learn(total_timesteps=timesteps)
    else:
        print("Skipping baseline training (timesteps=0). Using random weights.")
    return model

def load_or_train_rda(env_name, goal, timesteps):
    reward_file = f"{env_name}_best_reward.py"
    model_file = f"{env_name}_best_model.zip"
    
    if os.path.exists(reward_file) and os.path.exists(model_file):
        print(f"Loading best saved RDA model for {env_name}...")
        with open(reward_file, "r") as f:
            code = f.read()
        env = RDARewardWrapper(gym.make(env_name), code)
        model = PPO.load(model_file, env=env)
        return model, code
        
    print("No saved model found. Training RDA (Gemini Reward) from scratch...")
    rda = RewardDesignAgent(use_mock=False)
    base_env = gym.make(env_name)
    code = rda.generate_initial_reward(base_env, goal)
    
    env = RDARewardWrapper(gym.make(env_name), code)
    model = PPO("MlpPolicy", env, verbose=0, device="cpu")
    model.learn(total_timesteps=timesteps)
    return model, code

def visualize(baseline_model, rda_model, rda_code, env_name):
    print("Initializing Visualization...")
    env1 = gym.make(env_name, render_mode="rgb_array")
    env2_base = gym.make(env_name, render_mode="rgb_array")
    env2 = RDARewardWrapper(env2_base, rda_code)

    obs1, _ = env1.reset()
    obs2, _ = env2.reset()

    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.canvas.manager.set_window_title('RDA vs Baseline')
    
    ax1.set_title("Without RDA (Default)")
    ax2.set_title("With RDA (Gemini Designed)")
    ax1.axis('off')
    ax2.axis('off')
    
    img1 = ax1.imshow(env1.render())
    img2 = ax2.imshow(env2.render())
    
    print("Running simulation... Close the window to stop.")
    
    try:
        while True:
            action1, _ = baseline_model.predict(obs1, deterministic=True)
            action2, _ = rda_model.predict(obs2, deterministic=True)

            obs1, reward1, term1, trunc1, _ = env1.step(action1)
            obs2, reward2, term2, trunc2, _ = env2.step(action2)

            img1.set_data(env1.render())
            img2.set_data(env2.render())
            
            # Use pause to update the plot window
            plt.pause(0.02)

            if term1 or trunc1:
                obs1, _ = env1.reset()
            if term2 or trunc2:
                obs2, _ = env2.reset()
                
            # Exit if window is closed
            if not plt.fignum_exists(fig.number):
                break
    except KeyboardInterrupt:
        pass
    finally:
        plt.close('all')
        env1.close()
        env2.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="BipedalWalker-v3")
    parser.add_argument("--goal", type=str, default="Walk forward as fast as possible without falling over.")
    parser.add_argument("--timesteps", type=int, default=10000)
    args = parser.parse_args()
    
    if "GEMINI_API_KEY" not in os.environ:
        print("Please set your GEMINI_API_KEY environment variable first.")
        exit(1)
        
    b_model = train_baseline(args.env, args.timesteps)
    r_model, r_code = load_or_train_rda(args.env, args.goal, args.timesteps)
    visualize(b_model, r_model, r_code, args.env)
