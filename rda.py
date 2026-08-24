import os
import re
import time
import json
from llm_client import APIKeyManager
from logger import setup_logger
from config import GEMINI_MODEL_NAME, VIDEO_PROCESSING_TIMEOUT_SECONDS
from memory import MemoryTracker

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
        self.memory = MemoryTracker()
        if not self.use_mock:
            self.api_manager = APIKeyManager()
            self.model = GEMINI_MODEL_NAME

    def _extract_code(self, response_text: str) -> str:
        # Extract python code block from markdown
        match = re.search(r'```python\n(.*?)\n```', response_text, re.DOTALL)
        if match:
            return match.group(1).strip()
        else:
            return response_text.strip()
            
    def _extract_json(self, response_text: str) -> list:
        # Extract json block from markdown
        pattern = r"```json\s*(.*?)\s*```"
        match = re.search(pattern, response_text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                logger.warning("Failed to decode JSON from VLM response.")
                return []
        return []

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
        
        max_file_retries = 3
        file_retries = 0
        
        while file_retries < max_file_retries:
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

            prompt += f"\n\n{self.memory.get_memory_prompt()}\n\n"
            prompt += """
**CRITICAL OUTPUT INSTRUCTIONS:**
1. **REWARD SCALING (IMPORTANT):** You MUST normalize your custom bonuses and penalties to match the mathematical magnitude of the `original_reward`. If the original environment provides rewards in the range of -1 to +1, do not add custom bonuses of +100. A massive divergence between your custom score and the true scale will destabilize the agent's Value Network. Keep your scale anchored to reality!
2. Before you output the python code, you MUST output a JSON block that maps the visual/physical aspects you observed to the variables in the code.
Format your response exactly like this:
```json
[
  {"name": "Forward Velocity", "score_1_to_10": 8, "associated_code": ["vel_bonus"]},
  {"name": "Upright Posture", "score_1_to_10": 3, "associated_code": ["hull_angle_penalty"]}
]
```
3. After the JSON block, provide the updated python code:
```python
def compute_reward(obs, action, original_reward, terminated, truncated, info):
    # Your updated code here
    return reward
```
"""
            contents.append(prompt)
            
            try:
                response = self.api_manager.generate_content_with_retry(
                    model=self.model,
                    contents=contents
                )
                response_text = response.text
                break
            except Exception as e:
                if ("403" in str(e) or "PERMISSION_DENIED" in str(e)) and video_path:
                    logger.warning(f"403 Permission Denied caught (likely API key rotated during generation). Re-uploading video... ({file_retries+1}/{max_file_retries})")
                    file_retries += 1
                else:
                    raise e
        
        # Update Memory
        json_analysis = self._extract_json(response_text)
        if json_analysis:
            self.memory.update(json_analysis)
            
        return self._extract_code(response_text)
