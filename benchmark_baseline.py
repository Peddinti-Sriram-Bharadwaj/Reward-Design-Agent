import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import time
import json
import os

def run_benchmark():
    env_name = "BipedalWalker-v3"
    chunk_timesteps = 100000
    max_timesteps = 2500000
    
    print(f"Starting Benchmark on {env_name}")
    
    # 1. Evaluate RDA Model on original scale
    true_env = gym.make(env_name)
    rda_model_path = f"{env_name}_best_model.zip"
    
    if os.path.exists(rda_model_path):
        print("\n--- Phase 1: Evaluating RDA Model on Original Scale ---")
        rda_model = PPO.load(rda_model_path, env=true_env)
        rda_mean, rda_std = evaluate_policy(rda_model, true_env, n_eval_episodes=50)
        print(f"RDA Model True Original Score: {rda_mean:.2f} +/- {rda_std:.2f}")
        # The target reward is the RDA's true score (or 300 if it's very high)
        target_reward = min(rda_mean, 300.0)
    else:
        print(f"Could not find {rda_model_path}! Using default target of 300.0")
        target_reward = 300.0
        rda_mean = "N/A"
        
    print(f"\nTarget Reward for Baseline: {target_reward:.2f}")
    
    # 2. Train Vanilla PPO
    print("\n--- Phase 2: Training Vanilla PPO ---")
    model = PPO("MlpPolicy", true_env, verbose=0, device="cpu")
    
    total_timesteps = 0
    start_time = time.time()
    final_reward = -float('inf')
    
    while total_timesteps < max_timesteps:
        print(f"Training for {chunk_timesteps} steps... (Total so far: {total_timesteps})")
        model.learn(total_timesteps=chunk_timesteps)
        total_timesteps += chunk_timesteps
        
        mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=5)
        print(f"  Current baseline mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
        final_reward = mean_reward
        
        if mean_reward >= target_reward:
            print(f"\nSUCCESS! Baseline reached target ({target_reward:.2f}) in {total_timesteps} total timesteps.")
            break
            
    if total_timesteps >= max_timesteps and final_reward < target_reward:
        print(f"\nFAILED! Baseline did not reach target ({target_reward:.2f}) within {max_timesteps} timesteps.")
        
    end_time = time.time()
    elapsed_mins = (end_time - start_time) / 60
    print(f"Total benchmark time: {elapsed_mins:.2f} minutes")
    
    # Save results
    results = {
        "rda_true_score": float(rda_mean) if isinstance(rda_mean, float) else rda_mean,
        "target_reward": float(target_reward),
        "baseline_timesteps": total_timesteps,
        "baseline_final_reward": float(final_reward),
        "success": final_reward >= target_reward,
        "time_mins": elapsed_mins
    }
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f)

if __name__ == "__main__":
    run_benchmark()
