import os
import re
import time
from llm_client import APIKeyManager
from logger import setup_logger
from config import GEMINI_MODEL_NAME, VIDEO_PROCESSING_TIMEOUT_SECONDS

logger = setup_logger("RewardDesignAgent")

MOCK_REWARD_CODE = """
def compute_reward(obs, action, original_reward, terminated, truncated, info):
    # Mock reward for CartPole: penalize large angles
    # CartPole obs: [cart position, cart velocity, pole angle, pole angular velocity]
    angle = obs[2]
    # Base reward is 1.0 for staying alive
    penalty = abs(angle) * 0.1
    return original_reward - penalty
"""

class RewardDesignAgent:
    def __init__(self, use_mock=False):
        self.use_mock = use_mock
        if not self.use_mock:
            self.api_manager = APIKeyManager()
            self.model = GEMINI_MODEL_NAME

    def _extract_code(self, response_text: str) -> str:
        # Extract python code block from markdown
        match = re.search(r'```python\n(.*?)\n```', response_text, re.DOTALL)
        if match:
            return match.group(1)
        # Fallback if no markdown block
        return response_text

    def generate_initial_reward(self, env, goal_description: str) -> str:
        if self.use_mock:
            logger.info("Generating mock initial reward function...")
            return MOCK_REWARD_CODE
            
        logger.info("Generating initial reward function via Gemini...")
        
        obs_space = env.observation_space
        act_space = env.action_space
        env_name = env.unwrapped.spec.id if env.unwrapped.spec else "Unknown"
        prompt = f"""
You are an expert Reinforcement Learning researcher. 
Your task is to write a Python function named `compute_reward` for the `{env_name}` environment.

Goal: {goal_description}

Observation Space: {obs_space}
Action Space: {act_space}

The function signature must be exactly:
`def compute_reward(obs, action, original_reward, terminated, truncated, info):`

Return ONLY valid Python code inside a ```python ``` block. Do not return any other text.
"""
        
        response = self.api_manager.generate_content_with_retry(
            model=self.model,
            contents=prompt
        )
        code = self._extract_code(response.text)
        return code

    def refine_reward(self, current_code: str, feedback: str, video_path: str = None) -> str:
        if self.use_mock:
            logger.info("Generating mock refined reward function...")
            return MOCK_REWARD_CODE
            
        logger.info("Refining reward function via Gemini (VLM Mode)...")
        
        contents = []
        
        prompt = f"""
You are an expert Reinforcement Learning researcher. 
You are refining a reward function for a Gym environment.

Here is your previous reward function:
```python
{current_code}
```

The agent trained using this reward function received the following metric feedback from the environment:
{feedback}
"""

        if video_path and os.path.exists(video_path):
            logger.info(f"Uploading evaluation video: {video_path}")
            video_file = self.api_manager.upload_file_with_retry(file_path=video_path)
            
            timeout = VIDEO_PROCESSING_TIMEOUT_SECONDS
            start_wait = time.time()
            while video_file.state.name == "PROCESSING":
                if time.time() - start_wait > timeout:
                    logger.warning(f"Video processing timed out after {timeout}s.")
                    break
                print('.', end='', flush=True)
                time.sleep(2)
                video_file = self.api_manager.get_file_with_retry(file_name=video_file.name)
            print()
            
            if video_file.state.name == "FAILED" or video_file.state.name == "PROCESSING":
                logger.warning(f"Video processing failed or timed out for {video_path}. Proceeding with text-only feedback.")
            else:
                contents.append(video_file)
                prompt += "\nAdditionally, watch the attached video recording of the agent's evaluation trajectory. Analyze the visual behavior. Identify any semantic failure modes (e.g., dragging legs, flipping, reward hacking).\n"

        prompt += """
Please refine and improve the `compute_reward` function to address the feedback and any visual issues you observed.
Return ONLY valid Python code inside a ```python ``` block. Do not return any other text.
"""
        contents.append(prompt)
        
        response = self.api_manager.generate_content_with_retry(
            model=self.model,
            contents=contents
        )
        code = self._extract_code(response.text)
        return code
