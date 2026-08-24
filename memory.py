import json
from typing import Dict, List, Any
from logger import setup_logger
from config import MEMORY_TREND_TOLERANCE

logger = setup_logger("MemoryTracker")

class MemoryTracker:
    """
    Tracks the mapping between Desired Visual Aspects and Code Variables.
    Calculates trends across iterations to prevent catastrophic forgetting.
    """
    def __init__(self):
        # Maps aspect_name -> {"code_vars": set, "scores": list}
        self.graph: Dict[str, Dict[str, Any]] = {}
        
    def update(self, parsed_json: List[Dict[str, Any]]) -> None:
        """
        Updates the bipartite graph with new analysis from the VLM.
        Expects format: [{"name": "Forward Velocity", "score_1_to_10": 8, "associated_code": ["vel_bonus"]}]
        """
        if not parsed_json:
            return
            
        for aspect in parsed_json:
            name = aspect.get("name")
            score = aspect.get("score_1_to_10")
            code_vars = aspect.get("associated_code", [])
            
            if not name or score is None:
                continue
                
            if name not in self.graph:
                self.graph[name] = {"code_vars": set(), "scores": []}
                
            self.graph[name]["scores"].append(score)
            
            # Keep a sliding window of the last 5 scores to calculate trends
            if len(self.graph[name]["scores"]) > 5:
                self.graph[name]["scores"].pop(0)
                
            # Update the set of code variables associated with this aspect
            self.graph[name]["code_vars"].update(code_vars)
            
        logger.info(f"Updated Evolutionary Memory with {len(parsed_json)} visual aspects.")
            
    def _calculate_trend(self, scores: List[int]) -> str:
        """Calculates the derivative (trend) of the last two scores, with statistical tolerance."""
        if len(scores) < 2:
            return "New"
        
        diff = scores[-1] - scores[-2]
        if abs(diff) <= MEMORY_TREND_TOLERANCE:
            return f"Stable (Noisy {diff})"
        elif diff > MEMORY_TREND_TOLERANCE:
            return f"📈 Improving (+{diff})"
        else:
            return f"📉 Degrading ({diff})"
            
    def get_memory_prompt(self) -> str:
        """Generates a highly compressed Markdown table representing the memory graph."""
        if not self.graph:
            return "No evolutionary history yet. This is the first refinement."
            
        prompt = "### Evolutionary Memory Tracker\n"
        prompt += "| Desired Aspect | Code Variables Responsible | Current Score (1-10) | Trend (Last Iteration) |\n"
        prompt += "| :--- | :--- | :--- | :--- |\n"
        
        for name, data in self.graph.items():
            vars_str = ", ".join([f"`{v}`" for v in data["code_vars"]])
            if not vars_str:
                vars_str = "None identified"
                
            current_score = data["scores"][-1]
            trend = self._calculate_trend(data["scores"])
            
            prompt += f"| {name} | {vars_str} | {current_score}/10 | {trend} |\n"
            
        prompt += "\n**INSTRUCTION (CRITICAL):** Focus on fixing aspects that are '📉 Degrading' or have low scores. **DO NOT** alter the code variables associated with 'Stable' or '📈 Improving' aspects that already have high scores. This is crucial to prevent catastrophic forgetting.\n"
        
        return prompt
