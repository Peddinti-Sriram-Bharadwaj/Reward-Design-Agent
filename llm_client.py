import os
import time
from typing import List, Any
from google import genai
from google.genai.errors import APIError
from logger import setup_logger
from config import API_MAX_RETRIES, API_RETRY_SLEEP_SECONDS

logger = setup_logger("APIKeyManager")

class APIKeyManager:
    """
    Manages multiple Gemini API keys and automatically handles rate limiting
    by cycling through keys when a 429 (Resource Exhausted) error occurs.
    """
    
    def __init__(self):
        # Read keys from environment. Can be a comma-separated list.
        keys_env = os.environ.get("GEMINI_API_KEYS", os.environ.get("GEMINI_API_KEY", ""))
        self.api_keys: List[str] = [k.strip() for k in keys_env.split(",") if k.strip()]
        
        if not self.api_keys:
            raise ValueError("No Gemini API keys found. Please set GEMINI_API_KEYS environment variable.")
            
        self.current_key_idx = 0
        self.client = self._create_client()
        logger.info(f"Initialized with {len(self.api_keys)} keys.")

    def _create_client(self) -> genai.Client:
        """Creates a new GenAI client using the current active key."""
        return genai.Client(api_key=self.api_keys[self.current_key_idx])

    def rotate_key(self) -> None:
        """Switches to the next API key in the list."""
        old_idx = self.current_key_idx
        self.current_key_idx = (self.current_key_idx + 1) % len(self.api_keys)
        self.client = self._create_client()
        logger.info(f"Switched API Key from index {old_idx} to {self.current_key_idx}.")

    def generate_content_with_retry(self, model: str, contents: Any, max_retries: int = API_MAX_RETRIES) -> Any:
        """Wraps the generate_content call with automatic key rotation and retries."""
        retries = 0
        while retries < max_retries:
            try:
                return self.client.models.generate_content(model=model, contents=contents)
            except APIError as e:
                # 429 represents "Resource Exhausted" / Rate Limit
                if getattr(e, 'code', None) == 429 or "429" in str(e):
                    logger.warning(f"Rate limit hit on key {self.current_key_idx} (429).")
                    if len(self.api_keys) > 1:
                        self.rotate_key()
                        logger.info("Retrying with new key...")
                    else:
                        logger.warning(f"Only 1 key available. Sleeping for {API_RETRY_SLEEP_SECONDS} seconds before retry...")
                        time.sleep(API_RETRY_SLEEP_SECONDS)
                    retries += 1
                else:
                    # If it's not a rate limit error, raise it immediately
                    raise e
        
        raise RuntimeError(f"Failed to generate content after {max_retries} retries.")
        
    def upload_file_with_retry(self, file_path: str, max_retries: int = API_MAX_RETRIES) -> Any:
        """Wraps the file upload call with automatic key rotation and retries."""
        retries = 0
        while retries < max_retries:
            try:
                return self.client.files.upload(file=file_path)
            except APIError as e:
                if getattr(e, 'code', None) == 429 or "429" in str(e):
                    logger.warning(f"Rate limit hit on key {self.current_key_idx} (429) during upload.")
                    if len(self.api_keys) > 1:
                        self.rotate_key()
                    else:
                        logger.warning("Sleeping for 60s...")
                        time.sleep(60)
                    retries += 1
                else:
                    raise e
        raise RuntimeError(f"Failed to upload file after {max_retries} retries.")

    def get_file_with_retry(self, file_name: str, max_retries: int = API_MAX_RETRIES) -> Any:
        """Wraps the file get call with automatic key rotation and retries."""
        retries = 0
        while retries < max_retries:
            try:
                return self.client.files.get(name=file_name)
            except APIError as e:
                if getattr(e, 'code', None) == 429 or "429" in str(e):
                    logger.warning(f"Rate limit hit on key {self.current_key_idx} (429) during get_file.")
                    if len(self.api_keys) > 1:
                        self.rotate_key()
                    else:
                        logger.warning("Sleeping for 60s...")
                        time.sleep(60)
                    retries += 1
                else:
                    raise e
        raise RuntimeError(f"Failed to get file after {max_retries} retries.")
