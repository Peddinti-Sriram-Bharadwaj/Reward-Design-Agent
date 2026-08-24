# Multimodal Reward Design Agent (RDA)

A state-of-the-art framework for automated Reward Design in Reinforcement Learning, utilizing Vision-Language Models (VLMs) to visually debug and eliminate reward hacking behaviors.

Unlike traditional Reward Design agents (e.g., Eureka) that rely purely on text-based numerical feedback, this pipeline explicitly passes **MP4 evaluation videos** to `gemini-1.5/3.6-flash`. This allows the VLM to act as a true human-in-the-loop researcher—visually diagnosing semantic failure modes like "zombie dragging" or "crouching motionless"—and writing targeted Python code to mathematically penalize those specific behaviors.

## Key Features & Novelties

*   **Multimodal Video Feedback (VLM-CaR):** The agent records MP4 evaluation trajectories and uploads them via the Gemini File API. The VLM watches the agent walk and injects Python code (`exec()`) to fix visual anomalies.
*   **Dual-Scale "Alignment Tax" Anchoring:** To prevent the LLM from drifting into a local optima on its own arbitrary reward scale, the pipeline explicitly evaluates the agent on both the *RDA Custom Scale* AND the *True Baseline Scale* side-by-side, forcing the LLM to mathematically confront the "Alignment Tax" in its prompt.
*   **Catastrophic Forgetting Mitigation:** Dynamic prompting switches the VLM from "exploration" to "exploitation" when the True Score crosses a successful threshold, instructing it to retain core components and only make minor visual tweaks.
*   **Automated Sample Efficiency Benchmarking:** Includes a `benchmark_baseline.py` script to directly compare the VLM-aligned model against a Vanilla PPO agent on the exact same true environment scale.
*   **SDE-Grade Resilience:** Features an automatic `APIKeyManager` that cycles through a pool of API keys if rate limits (429 Resource Exhausted) are hit, ensuring 24/7 training stability.

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Export your Gemini API keys (comma-separated for automatic cycling)
export GEMINI_API_KEYS="your_api_key_1,your_api_key_2"
```

## Running the Pipeline

Run the end-to-end VLM Reward Design training loop:
```bash
python main.py --env BipedalWalker-v3 --timesteps 100000 --iterations 15 --target_reward 300.0
```

Watch a side-by-side visualization of a baseline agent vs your Elite VLM agent:
```bash
# --timesteps 100000 trains a vanilla baseline first so you can visually compare their gaits!
python visualize.py --env BipedalWalker-v3 --timesteps 100000
```

Generate a shareable MP4 video of your Elite Agent:
```bash
python save_video.py
```

## Architecture

*   `main.py`: Orchestrates the outer RDA loop (Environment Setup -> Train -> Evaluate -> Refine).
*   `agent.py`: Handles PPO training, True-Scale evaluation, Video Recording, and Dynamic Prompt generation.
*   `rda.py`: The Gemini VLM client that watches the MP4 and writes the refined Python reward functions.
*   `llm_client.py`: The resilient API manager that handles strict rate-limit cycling and server-side timeouts.
*   `config.py`: Centralized source of truth for all system hyperparameters.
