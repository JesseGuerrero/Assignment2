#!/usr/bin/env python3
"""Main experiment runner for Debate + Judge pipeline."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

from src.llm_client import load_config
from src.dataset import load_strategyqa
from src.orchestrator import run_debate
from src.baselines import direct_qa, self_consistency

def run_all(config_path="config.yaml"):
    config = load_config(config_path)
    num_q = config["experiment"]["num_questions"]
    seed = config["experiment"]["seed"]
    log_dir = config["logging"]["output_dir"]
    os.makedirs(log_dir, exist_ok=True)

    print(f"Loading StrategyQA dataset ({num_q} questions, seed={seed})...")
    questions = load_strategyqa(num_q, seed)
    print(f"Loaded {len(questions)} questions.")

    results = {"debate": [], "direct_qa": [], "self_consistency": []}
    timestamp = int(time.time())

    for i, item in enumerate(tqdm(questions, desc="Running experiments")):
        q = item["question"]
        gt = item["answer"]
        print(f"\n[{i+1}/{len(questions)}] {q} (GT: {'Yes' if gt else 'No'})")

        # Run all 3 methods in parallel
        with ThreadPoolExecutor(max_workers=3) as pool:
            fut_dqa = pool.submit(direct_qa, q, config)
            fut_sc = pool.submit(self_consistency, q, config, config["self_consistency"]["num_samples"])
            fut_debate = pool.submit(run_debate, q, config)

            # Collect Direct QA
            try:
                dqa = fut_dqa.result()
                results["direct_qa"].append({"question": q, "ground_truth": gt, "log": dqa})
                print(f"  Direct QA: {dqa['answer']}")
            except Exception as e:
                print(f"  Direct QA error: {e}")
                results["direct_qa"].append({"question": q, "ground_truth": gt, "log": {"answer": "Error", "reasoning": str(e)}})

            # Collect Self-Consistency
            try:
                sc = fut_sc.result()
                results["self_consistency"].append({"question": q, "ground_truth": gt, "log": sc})
                print(f"  Self-Consistency: {sc['majority_vote']} ({sc['vote_counts']})")
            except Exception as e:
                print(f"  Self-Consistency error: {e}")
                results["self_consistency"].append({"question": q, "ground_truth": gt, "log": {"majority_vote": "Error", "answers": [], "vote_counts": {}}})

            # Collect Debate
            try:
                debate_log = fut_debate.result()
                results["debate"].append({"question": q, "ground_truth": gt, "log": debate_log})
                print(f"  Debate verdict: {debate_log['judge']['verdict']} (confidence: {debate_log['judge']['confidence']})")
            except Exception as e:
                print(f"  Debate error: {e}")
                results["debate"].append({"question": q, "ground_truth": gt, "log": {
                    "judge": {"verdict": "Error", "confidence": 0},
                    "consensus_early": False, "rounds": []
                }})

        # Save incrementally every 5 questions
        if (i + 1) % 5 == 0 or i == len(questions) - 1:
            out_path = os.path.join(log_dir, f"experiment_{timestamp}.json")
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"  [Saved progress to {out_path}]")

    print("\n=== Experiment Complete ===")
    print(f"Results saved to {log_dir}/experiment_{timestamp}.json")

    for method in ["direct_qa", "self_consistency", "debate"]:
        items = results[method]
        if not items:
            continue
        correct = 0
        for item in items:
            gt_str = "Yes" if item["ground_truth"] else "No"
            if method == "debate":
                pred = item["log"]["judge"]["verdict"]
            elif method == "direct_qa":
                pred = item["log"]["answer"]
            else:
                pred = item["log"]["majority_vote"]
            if pred == gt_str:
                correct += 1
        print(f"  {method}: {correct}/{len(items)} = {correct/len(items):.1%}")

if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    run_all(config_path)
