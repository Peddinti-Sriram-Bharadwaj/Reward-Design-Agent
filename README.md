# Reward-Design-Agent

A proof of concept "walking skeleton" for a Reward Design Agent framework for Reinforcement Learning. 
This codebase dynamically generates and refines custom reward functions using Large Language Models (Gemini/OpenAI) based on environment feedback.

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
```

## Running the Pipeline

Run the end-to-end RDA training loop:
```bash
python main.py
```

Watch a side-by-side visualization of a baseline agent vs the RDA agent:
```bash
python visualize.py
```
