import gymnasium as gym
from stable_baselines3 import PPO
import os
import glob

def save_best_model_video():
    env_name = "BipedalWalker-v3"
    model_file = f"{env_name}_best_model.zip"
    video_folder = "final_video"
    
    if not os.path.exists(model_file):
        print(f"Could not find {model_file}!")
        return

    print("Loading elite model...")
    model = PPO.load(model_file)

    # Setup environment for recording
    print(f"Recording video to {video_folder}/...")
    base_env = gym.make(env_name, render_mode="rgb_array")
    
    # We use RecordVideo to capture the mp4
    record_env = gym.wrappers.RecordVideo(
        base_env, 
        video_folder=video_folder, 
        episode_trigger=lambda x: True,
        disable_logger=True
    )

    obs, _ = record_env.reset()
    done = False
    truncated = False
    
    while not (done or truncated):
        # We don't need the custom reward wrapper here because the model 
        # is fully trained and only needs observations to pick actions!
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = record_env.step(action)

    record_env.close()

    # Move the generated video out of the folder and rename it nicely
    video_files = glob.glob(f"{video_folder}/*.mp4")
    if video_files:
        latest_video = max(video_files, key=os.path.getctime)
        final_path = f"{env_name}_Elite_Agent.mp4"
        
        if os.path.exists(final_path):
            os.remove(final_path)
            
        os.rename(latest_video, final_path)
        print(f"\nSUCCESS! Video saved as: {final_path}")
    else:
        print("\nFailed to generate video.")

if __name__ == "__main__":
    save_best_model_video()
