import logging
import sys

def setup_logger(name: str) -> logging.Logger:
    """
    Sets up a standardized logger for the RDA pipeline.
    Logs are written to both the console and 'rda_pipeline.log'.
    """
    logger = logging.getLogger(name)
    
    # Only configure if it doesn't already have handlers to avoid duplicate logs
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Create formatter: [Timestamp] | [Module] | [Level] | Message
        formatter = logging.Formatter('%(asctime)s | %(name)s | %(levelname)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler
        file_handler = logging.FileHandler('rda_pipeline.log')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger
