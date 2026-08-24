import torch

# System & RL Config
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
N_EVAL_EPISODES = 5
VIDEO_FOLDER = "videos"

# LLM / API Config
GEMINI_MODEL_NAME = "gemini-3.6-flash"
API_MAX_RETRIES = 3
API_RETRY_SLEEP_SECONDS = 60
VIDEO_PROCESSING_TIMEOUT_SECONDS = 60
MEMORY_TREND_TOLERANCE = 1 # 1 point on a 1-10 scale is considered noise/stable
