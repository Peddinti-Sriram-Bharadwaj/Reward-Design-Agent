import gymnasium as gym
import torch
import numpy as np
import time
from RPI_DDPG import RPI_DDPG
from rpi_utils import ReplayBuffer

def evaluate_crpi(eval_model, eval_env, episodes=5):
    returns = []
    for _ in range(episodes):
        obs, _ = eval_env.reset()
        d, trunc = False, False
        episode_return = 0
        while not (d or trunc):
            act = eval_model.select_action(np.array(obs))
            obs, rew, d, trunc, _ = eval_env.step(act)
            episode_return += rew
        returns.append(episode_return)
    return np.mean(returns), np.std(returns)

def run_crpi_baseline():
    env_name = "BipedalWalker-v3"
    chunk_timesteps = 100000
    max_timesteps = 2500000
    target_reward = 300.0
    
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
        
    expl_noise = 0.1
    
    print(f"Starting CRPI Baseline Training on {env_name}")
    print(f"Target Reward: {target_reward:.2f}")
    
    env = gym.make(env_name)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    model = RPI_DDPG(state_dim, action_dim, max_action, device=device)
    replay_buffer = ReplayBuffer(state_dim, action_dim, device=device)

    state, _ = env.reset()
    total_timesteps = 0
    start_time = time.time()
    
    while total_timesteps < max_timesteps:
        print(f"\nTraining for {chunk_timesteps} steps... (Total so far: {total_timesteps})")
        
        # Train for a chunk
        for t in range(chunk_timesteps):
            action = model.select_action(np.array(state))
            action = (action + np.random.normal(0, max_action * expl_noise, size=action_dim)).clip(-max_action, max_action)

            next_state, reward, done, truncated, info = env.step(action)
            done_bool = float(done or truncated)
            
            replay_buffer.add(state, action, next_state, reward, done_bool)
            state = next_state

            if total_timesteps + t >= 1000:
                model.train(replay_buffer, batch_size=256)

            if done or truncated:
                state, _ = env.reset()
                
            if (t + 1) % 10000 == 0:
                print(f"  ... {t + 1}/{chunk_timesteps} steps completed.")
                
        total_timesteps += chunk_timesteps
        
        # Evaluate
        mean_reward, std_reward = evaluate_crpi(model, env, episodes=5)
        print(f"  Current CRPI mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
        
        if mean_reward >= target_reward:
            print(f"\nSUCCESS! CRPI reached target ({target_reward:.2f}) in {total_timesteps} total timesteps.")
            model.save(f"{env_name}_crpi_baseline_model")
            break
            
    if total_timesteps >= max_timesteps and mean_reward < target_reward:
        print(f"\nFAILED! CRPI did not reach target ({target_reward:.2f}) within {max_timesteps} timesteps.")
        
    end_time = time.time()
    elapsed_mins = (end_time - start_time) / 60
    print(f"Total time: {elapsed_mins:.2f} minutes")

if __name__ == "__main__":
    run_crpi_baseline()
