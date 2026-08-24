import argparse
import gymnasium as gym
from config import DEVICE, ENV_NAME
from environment import RDARewardWrapper
from rda import RewardDesignAgent
from agent import train_and_evaluate

def main():
    parser = argparse.ArgumentParser(description="Run the RDA Walking Skeleton")
    parser.add_argument("--mock", action="store_true", help="Use mock LLM responses")
    parser.add_argument("--iterations", type=int, default=2, help="Number of RDA iterations")
    args = parser.parse_args()

    print(f"Starting RDA Pipeline.")
    print(f"Environment: {ENV_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Mock Mode: {args.mock}")
    
    rda = RewardDesignAgent(use_mock=args.mock)
    
    # 1. Generate Initial Reward
    env_description = f"{ENV_NAME}: Goal is to balance a pole on a cart."
    current_reward_code = rda.generate_initial_reward(env_description)
    
    for iteration in range(args.iterations):
        print(f"\n{'='*50}")
        print(f"Iteration {iteration + 1}/{args.iterations}")
        print(f"{'='*50}")
        
        # 2. Setup Environment with Custom Reward
        print("Initializing environment with generated reward function...")
        base_env = gym.make(ENV_NAME)
        # Apply the wrapper
        env = RDARewardWrapper(base_env, current_reward_code)
        
        # 3. Train and Evaluate Agent
        feedback, mean_reward = train_and_evaluate(env, DEVICE)
        print(f"\nFeedback from Environment Evaluation:\n{feedback}")
        
        # 4. Refine Reward Function
        if iteration < args.iterations - 1:
            print("\nRefining reward function using RDA...")
            current_reward_code = rda.refine_reward(current_reward_code, feedback)
            
    print("\nRDA Pipeline Completed!")

if __name__ == "__main__":
    main()
