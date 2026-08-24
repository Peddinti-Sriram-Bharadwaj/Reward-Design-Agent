import gymnasium as gym
from stable_baselines3 import PPO
from rda import RewardDesignAgent
from environment import RDARewardWrapper
import matplotlib.pyplot as plt
import os
import time

def train_baseline():
    print("Training Baseline (Default Reward)...")
    env = gym.make("CartPole-v1")
    model = PPO("MlpPolicy", env, verbose=0, device="cpu")
    model.learn(total_timesteps=5000)
    return model

def train_rda():
    print("Training RDA (Gemini Reward)...")
    rda = RewardDesignAgent(use_mock=False)
    env_description = "CartPole-v1: Goal is to balance a pole on a cart."
    code = rda.generate_initial_reward(env_description)
    print("RDA Generated Code:\n", code)
    
    base_env = gym.make("CartPole-v1")
    env = RDARewardWrapper(base_env, code)
    model = PPO("MlpPolicy", env, verbose=0, device="cpu")
    model.learn(total_timesteps=5000)
    return model, env.reward_func_code

def visualize(baseline_model, rda_model, rda_code):
    print("Initializing Visualization...")
    env1 = gym.make("CartPole-v1", render_mode="rgb_array")
    env2_base = gym.make("CartPole-v1", render_mode="rgb_array")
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
    if "GEMINI_API_KEY" not in os.environ:
        print("Please set your GEMINI_API_KEY environment variable first.")
        exit(1)
        
    b_model = train_baseline()
    r_model, r_code = train_rda()
    visualize(b_model, r_model, r_code)
