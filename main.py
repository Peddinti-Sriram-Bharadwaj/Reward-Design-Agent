import argparse
import gymnasium as gym
from config import DEVICE
from environment import RDARewardWrapper
from rda import RewardDesignAgent
from agent import train_and_evaluate
from logger import setup_logger

logger = setup_logger("MainPipeline")

def main():
    parser = argparse.ArgumentParser(description="Run the RDA Walking Skeleton")
    parser.add_argument("--mock", action="store_true", help="Use mock LLM responses")
    parser.add_argument("--iterations", type=int, default=2, help="Number of RDA iterations")
    parser.add_argument("--env", type=str, default="BipedalWalker-v3", help="Gym environment name")
    parser.add_argument("--goal", type=str, default="Walk forward as fast as possible without falling over.", help="Semantic goal description")
    parser.add_argument("--timesteps", type=int, default=10000, help="Timesteps per RL training phase")
    parser.add_argument("--target_reward", type=float, default=300.0, help="Stop iterating if mean reward hits this target (300 is solved for BipedalWalker)")
    parser.add_argument("--algo", type=str, default="ppo", help="RL algorithm to use (ppo, sac, td3, ddpg, dqn)")
    args = parser.parse_args()

    logger.info(f"Starting RDA Pipeline on {args.env} for {args.iterations} iterations.")
    logger.info(f"Goal: {args.goal}")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Mock Mode: {args.mock}")
    logger.info(f"Target Reward: {args.target_reward}")
    
    rda = RewardDesignAgent(use_mock=args.mock)
    base_env = gym.make(args.env)
    
    # 1. Generate Initial Reward
    logger.info("Generating initial reward function...")
    current_reward_code = rda.generate_initial_reward(base_env, args.goal)
    best_reward = -float('inf')
    best_reward_code = current_reward_code
    
    for iteration in range(args.iterations):
        logger.info(f"\n{'='*50}\nIteration {iteration + 1}/{args.iterations}\n{'='*50}")
        
        # 2. Setup Environment with Custom Reward
        logger.info("Initializing environment with generated reward function...")
        env = RDARewardWrapper(gym.make(args.env), current_reward_code)
        
        # 3. Train and Evaluate Agent
        feedback, mean_reward, true_mean_reward, model, video_path = train_and_evaluate(env, DEVICE, timesteps=args.timesteps, algo=args.algo)
        logger.info(f"\nFeedback from Environment Evaluation:\n{feedback}")
        
        # Save the model if it's the best so far on the TRUE scale
        if true_mean_reward > best_reward:
            best_reward = true_mean_reward
            best_reward_code = current_reward_code
            logger.info(f"New best TRUE reward ({best_reward:.2f})! Saving model and reward function to disk...")
            model.save(f"{args.env}_best_model")
            with open(f"{args.env}_best_reward.py", "w") as f:
                f.write(current_reward_code)
        else:
            # Evolutionary Elitism: Rollback if performance crashes
            # We rollback if it goes negative, or drops by more than 20% of a positive best reward
            crash_threshold = best_reward * 0.8 if best_reward > 0 else 0
            if true_mean_reward < 0 or true_mean_reward < crash_threshold:
                logger.warning(f"Catastrophic Divergence detected (Score: {true_mean_reward:.2f}). Rolling back to Best Code (Score: {best_reward:.2f})!")
                current_reward_code = best_reward_code
                feedback += f"\n\n[SYSTEM ALERT]: Your previous mutation caused a catastrophic failure (Score dropped to {true_mean_reward:.2f}). The code has been AUTOMATICALLY ROLLED BACK to the last known Best state. Please try a completely different approach for your next mutation!"

        if args.target_reward is not None and true_mean_reward >= args.target_reward:
            logger.info(f"\nTask Complete! True target reward of {args.target_reward} achieved. Stopping RDA iterations early.")
            break
            
        # 4. Refine Reward Function
        if iteration < args.iterations - 1:
            logger.info("\nRefining reward function using RDA...")
            current_reward_code = rda.refine_reward(current_reward_code, feedback, video_path)
            
    logger.info("\nRDA Pipeline Completed!")

if __name__ == "__main__":
    main()
