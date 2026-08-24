import os
import re
import time
from google import genai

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
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable not set.")
            self.client = genai.Client(api_key=api_key)
            self.model = 'gemini-3.6-flash'

    def _extract_code(self, response_text: str) -> str:
        # Extract python code block from markdown
        match = re.search(r'```python\n(.*?)\n```', response_text, re.DOTALL)
        if match:
            return match.group(1)
        # Fallback if no markdown block
        return response_text

    def generate_initial_reward(self, env, goal_description: str) -> str:
        if self.use_mock:
            print("[RDA] Generating mock initial reward function...")
            return MOCK_REWARD_CODE
            
        print("[RDA] Generating initial reward function via Gemini...")
        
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
        
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )
        code = self._extract_code(response.text)
        return code

    def refine_reward(self, current_code: str, feedback: str, video_path: str = None) -> str:
        if self.use_mock:
            print("[RDA] Generating mock refined reward function...")
            return MOCK_REWARD_CODE
            
        print("[RDA] Refining reward function via Gemini (VLM Mode)...")
        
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
            print(f"[RDA] Uploading evaluation video: {video_path}")
            video_file = self.client.files.upload(file=video_path)
            
            timeout = 60
            start_wait = time.time()
            while video_file.state.name == "PROCESSING":
                if time.time() - start_wait > timeout:
                    print(f"\n[RDA] WARNING: Video processing timed out after {timeout}s.")
                    break
                print('.', end='', flush=True)
                time.sleep(2)
                video_file = self.client.files.get(name=video_file.name)
            print()
            
            if video_file.state.name == "FAILED" or video_file.state.name == "PROCESSING":
                print(f"[RDA] WARNING: Video processing failed or timed out for {video_path}. Proceeding with text-only feedback.")
            else:
                contents.append(video_file)
                prompt += "\nAdditionally, watch the attached video recording of the agent's evaluation trajectory. Analyze the visual behavior. Identify any semantic failure modes (e.g., dragging legs, flipping, reward hacking).\n"

        prompt += """
Please refine and improve the `compute_reward` function to address the feedback and any visual issues you observed.
Return ONLY valid Python code inside a ```python ``` block. Do not return any other text.
"""
        contents.append(prompt)
        
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents
        )
        code = self._extract_code(response.text)
        return code
