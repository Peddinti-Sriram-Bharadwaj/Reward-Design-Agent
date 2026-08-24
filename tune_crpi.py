import gymnasium as gym
import torch
import numpy as np
import time
import optuna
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

def objective(trial):
    env_name = "BipedalWalker-v3"
    eval_timesteps = 200000
    
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
        
    # Hyperparameter sweep
    expl_noise = trial.suggest_float("expl_noise", 0.05, 0.3)
    batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])
    tau = trial.suggest_float("tau", 0.001, 0.05, log=True)
    discount = trial.suggest_categorical("discount", [0.98, 0.99, 0.995])
    target_satisfaction_rate = trial.suggest_float("target_satisfaction_rate", 0.2, 0.8)
    lr_actor = trial.suggest_float("lr_actor", 1e-5, 1e-3, log=True)
    lr_critic = trial.suggest_float("lr_critic", 1e-4, 1e-2, log=True)
    
    print(f"\n--- Starting Trial {trial.number} ---")
    print(f"Params: {trial.params}")
    
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    model = RPI_DDPG(
        state_dim, action_dim, max_action, 
        device=device,
        tau=tau,
        discount=discount,
        target_satisfaction_rate=target_satisfaction_rate,
        lr_actor=lr_actor,
        lr_critic=lr_critic
    )
    replay_buffer = ReplayBuffer(state_dim, action_dim, device=device)

    state, _ = env.reset()
    
    for t in range(eval_timesteps):
        action = model.select_action(np.array(state))
        action = (action + np.random.normal(0, max_action * expl_noise, size=action_dim)).clip(-max_action, max_action)

        next_state, reward, done, truncated, info = env.step(action)
        done_bool = float(done or truncated)
        
        replay_buffer.add(state, action, next_state, reward, done_bool)
        state = next_state

        if t >= 1000:
            model.train(replay_buffer, batch_size=batch_size)

        if done or truncated:
            state, _ = env.reset()
            
    mean_reward, std_reward = evaluate_crpi(model, env, episodes=5)
    
    print(f"Trial {trial.number} finished with Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    
    # Return the mean reward to maximize it
    return mean_reward

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=20)
    args = parser.parse_args()
    
    # SQLite storage enables resuming interrupted sweeps and concurrent workers
    study = optuna.create_study(
        study_name="crpi_bipedalwalker",
        storage="sqlite:///optuna_crpi.db",
        direction="maximize",
        load_if_exists=True
    )
    
    study.optimize(objective, n_trials=args.n_trials)
    
    print("\n==================================")
    print("Best trial:")
    trial = study.best_trial
    print(f"  Value (Mean Reward): {trial.value}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
    print("==================================")
