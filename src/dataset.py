import json
import random
import os

def load_strategyqa(num_questions=150, seed=42):
    """Load StrategyQA dataset. Try HuggingFace first, fall back to local cache."""
    cache_path = os.path.join("data", "strategyqa.json")

    if os.path.exists(cache_path):
        with open(cache_path) as f:
            data = json.load(f)
    else:
        try:
            from datasets import load_dataset
            ds = load_dataset("google/strategyqa", split="train", trust_remote_code=True)
            data = [{"question": row["question"], "answer": row["answer"]} for row in ds]
        except Exception:
            # Fallback: download raw from GitHub
            import requests
            url = "https://raw.githubusercontent.com/google/BIG-bench/main/bigbench/benchmark_tasks/strategyqa/task.json"
            resp = requests.get(url, timeout=30)
            task = resp.json()
            data = [{"question": ex["input"], "answer": ex["target_scores"]["Yes"] == 1}
                    for ex in task["examples"]]

        os.makedirs("data", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(data, f)

    random.seed(seed)
    random.shuffle(data)
    subset = data[:num_questions]

    # Normalize answers to boolean
    for item in subset:
        if isinstance(item["answer"], str):
            item["answer"] = item["answer"].lower().strip() in ("yes", "true", "1")

    return subset
