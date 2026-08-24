import gymnasium as gym
import math
import numpy as np

class RDARewardWrapper(gym.Wrapper):
    def __init__(self, env, reward_func_code: str):
        super().__init__(env)
        self.reward_func_code = reward_func_code
        self.reward_func = self._compile_reward_func(reward_func_code)

    def _compile_reward_func(self, code_str: str):
        local_namespace = {}
        try:
            exec(code_str, globals(), local_namespace)
        except Exception as e:
            raise RuntimeError(f"Failed to compile generated reward code: {e}")
        
        if 'compute_reward' in local_namespace:
            return local_namespace['compute_reward']
        else:
            raise ValueError("The provided code does not define a 'compute_reward' function.")

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        try:
            custom_reward = self.reward_func(obs, action, reward, terminated, truncated, info)
        except Exception as e:
            print(f"Error executing custom reward function: {e}")
            custom_reward = reward
            
        return obs, custom_reward, terminated, truncated, info
