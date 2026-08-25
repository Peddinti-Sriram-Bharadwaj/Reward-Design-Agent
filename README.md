# Multimodal Reward Design Agent (RDA)

A state-of-the-art framework for automated Reward Design in Reinforcement Learning, utilizing Vision-Language Models (VLMs) to visually debug and eliminate reward hacking behaviors.

Unlike traditional Reward Design agents (e.g., Eureka) that rely purely on text-based numerical feedback, this pipeline explicitly passes **MP4 evaluation videos** to `gemini-1.5/3.6-flash`. This allows the VLM to act as a true human-in-the-loop researcher—visually diagnosing semantic failure modes like "zombie dragging" or "crouching motionless"—and writing targeted Python code to mathematically penalize those specific behaviors.

## Key Features & Novelties

*   **Multimodal Video Feedback (VLM-CaR):** The agent records MP4 evaluation trajectories and uploads them via the Gemini File API. The VLM watches the agent walk and injects Python code (`exec()`) to fix visual anomalies.
*   **Dual-Scale "Alignment Tax" Anchoring:** To prevent the LLM from drifting into a local optima on its own arbitrary reward scale, the pipeline explicitly evaluates the agent on both the *RDA Custom Scale* AND the *True Baseline Scale* side-by-side, forcing the LLM to mathematically confront the "Alignment Tax" in its prompt.
*   **Bipartite Evolutionary Memory:** Solves the RL Credit Assignment problem by forcing the VLM to map visual anomalies to specific code variables in a JSON block. This data is converted into a mathematical trend graph to prevent catastrophic forgetting.
*   **Evolutionary Elitism (Rollback):** The pipeline automatically detects catastrophic divergence (death spirals) and instantly rolls the code back to the last known 'Best' state while injecting a strict system alert into the VLM.
*   **Reward Scale Normalization:** Explicit prompting ensures the VLM anchors its custom generated bonuses to the mathematical magnitude of the true environment scale, stabilizing the PPO Value Network.
*   **Multi-Algorithm Architecture (SB3 + CRPI):** Seamlessly swap between standard `stable-baselines3` algorithms (PPO, SAC, TD3) and research-grade custom PyTorch implementations like **Conservative Reliable Policy Iteration (CRPI)** using the `--algo` flag. Features native Apple Silicon (MPS) acceleration.
*   **Automated Sample Efficiency Benchmarking:** Includes scripts (`benchmark_baseline.py`, `train_crpi_baseline.py`) to directly compare the VLM-aligned models against Vanilla PPO or CRPI agents on the exact same true environment scale.
*   **SDE-Grade Resilience:** Features an automatic `APIKeyManager` that cycles through a pool of API keys if rate limits (429 Resource Exhausted) are hit, ensuring 24/7 training stability.
*   **Bayesian Optimization (Optuna):** Includes `tune_crpi.py` for automated hyperparameter sweeps across 6 dimensions (exploration noise, learning rates, target update rates, etc.) to empirically ground the theoretical bounds of CRPI.
*   **SLURM Cluster Ready:** Includes `run_rda_gpu.sbatch` to instantly deploy the pipeline to High-Performance Computing (HPC) clusters, leveraging 64 CPU cores for environment physics alongside 1 GPU for network updates.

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
python main.py --env BipedalWalker-v3 --timesteps 100000 --iterations 15 --target_reward 300.0 --algo ppo
```
*(Swap `--algo ppo` to `--algo crpi` to engage the custom Conservative Reliable Policy Iteration backend!)*

Benchmark the raw CRPI agent without VLM guidance:
```bash
python train_crpi_baseline.py
```

Run a Bayesian Optimization Hyperparameter Sweep on CRPI using Optuna:
```bash
python tune_crpi.py --n-trials 20
```

Deploy the full pipeline to a SLURM HPC cluster (CUDA + 64 CPU cores):
```bash
sbatch run_rda_gpu.sbatch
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

*   `main.py`: Orchestrates the outer RDA loop (Environment Setup -> Train -> Evaluate -> Refine) and manages Evolutionary Elitism.
*   `agent.py`: Handles PPO training, True-Scale evaluation, Video Recording, and Dynamic Prompt generation.
*   `rda.py`: The Gemini VLM client that watches the MP4 and writes the refined Python reward functions.
*   `memory.py`: Tracks visual-to-code variable mappings and calculates mathematical trends to inject into the VLM prompt.
*   `llm_client.py`: The resilient API manager that handles strict rate-limit cycling and server-side timeouts.
*   `config.py`: Centralized source of truth for all system hyperparameters.

## Citations & Literature Comparison

This repository builds upon and diverges from three foundational papers in LLM-driven Reward Design and RL Theory:

1. **Reward Design with Language Models (RDA)** *(Kwon, Xie, Bullard, Sadigh; 2023)*
2. **Eureka: Human-Level Reward Design via Coding Large Language Models** *(Ma, Liang, Wang, et al.; 2023)*
3. **Reliable Policy Iteration (CRPI)** *(Arunachaleswaran, Thoppe, et al.)* - Provides the mathematical monotonic improvement guarantees used in our custom DDPG backend. [Original Paper](https://arxiv.org/abs/2304.13527) | [Reference Repository](https://github.com/EshwarSR/RPI)

To clarify our novelties, limitations, and design choices, here is a detailed comparison of our pipeline against the state-of-the-art:

| Feature / Aspect | Original RDA (Kwon et al.) | Eureka (Ma et al.) | Our VLM-RDA Implementation | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Model Modality** | Text / LLM | Text / LLM (GPT-4) | **Multimodal / VLM (Gemini 1.5/3.6)** | We utilize native `.mp4` video analysis rather than purely textual feedback. |
| **Reward Representation** | Hierarchical Subtasks | Raw Python Code (`exec`) | **Raw Python Code (`exec`)** | We dropped RDA's heavy subtask hierarchy in favor of Eureka's efficient code-as-reward approach. |
| **Feedback Mechanism** | Language / Numeric | Numeric (Reward Values) | **Video Trajectories + Numeric** | Eureka is "blind" and struggles with semantic visual bugs (e.g., zombie dragging). Our VLM watches the agent. |
| **Alignment Tax Anchoring** | None / Implicit | None / Implicit | **Dual-Scale Explicit Prompting** | **Novel:** We explicitly prompt the VLM with both the inflated custom score AND the true environment score side-by-side to ground the search. |
| **Evolutionary History**| Memory / Summaries | Detailed Code Tracking | **Bipartite Credit Assignment** | **Novel:** We map physical behaviors directly to code variables via JSON, and track statistical trends across iterations. |
| **Evolutionary Batches** | Single trajectory | Large batches (16+ LLM calls/iter) | **Single Trajectory (Resource Constraint)** | *Hardware/Cost Scope:* Eureka spawns massive parallel LLM batches. We use a single trajectory per iteration to keep API costs negligible for open-source users. |
| **LLM Mutation Strategy** | Text-based prompt updates | Evolutionary Search (Crossover/Mutate)| **Dynamic Prompting (Exploit vs Explore)** | **Novel:** We inject strict prompts to freeze core components if `true_score` crosses a success threshold to prevent catastrophic forgetting. |

### Summary of Scope
- **What we dropped:** We dropped the rigid subtask hierarchy from the original RDA paper because it creates unnecessary token bloat. We also dropped the massive evolutionary batch sizes from Eureka (spawning 16 concurrent training environments and 16 LLM API calls per iteration) because it is outside the hardware/budget scope of a standard open-source practitioner.
- **What is novel:** The combination of **Video-to-Code generation**, **Dual-Scale Alignment Anchoring**, and **Bipartite Memory Tracking**.
