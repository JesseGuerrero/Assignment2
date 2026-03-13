import json
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

def load_logs(log_dir="logs"):
    """Load all experiment logs from directory."""
    results = {"debate": [], "direct_qa": [], "self_consistency": []}
    for path in sorted(glob.glob(os.path.join(log_dir, "experiment_*.json"))):
        with open(path) as f:
            data = json.load(f)
        results["debate"].extend(data.get("debate", []))
        results["direct_qa"].extend(data.get("direct_qa", []))
        results["self_consistency"].extend(data.get("self_consistency", []))
    return results

def compute_accuracy(results, method):
    """Compute accuracy for a given method."""
    items = results[method]
    if not items:
        return 0.0, 0
    correct = 0
    for item in items:
        gt = "Yes" if item["ground_truth"] else "No"
        if method == "debate":
            pred = item["log"]["judge"]["verdict"]
        elif method == "direct_qa":
            pred = item["log"]["answer"]
        elif method == "self_consistency":
            pred = item["log"]["majority_vote"]
        else:
            continue
        if pred == gt:
            correct += 1
    return correct / len(items), len(items)

def compute_confidence_stats(results):
    """Compute judge confidence statistics for debate results."""
    confs = [item["log"]["judge"]["confidence"] for item in results["debate"]
             if item["log"]["judge"]]
    if not confs:
        return {}
    return {
        "mean": np.mean(confs),
        "std": np.std(confs),
        "distribution": {i: confs.count(i) for i in range(1, 6)},
    }

def mcnemar_test(results):
    """McNemar's test comparing debate vs direct_qa."""
    debate = results["debate"]
    direct = results["direct_qa"]
    n = min(len(debate), len(direct))
    if n == 0:
        return None

    # Build contingency
    b = 0  # debate correct, direct wrong
    c = 0  # debate wrong, direct correct
    for i in range(n):
        gt = "Yes" if debate[i]["ground_truth"] else "No"
        d_correct = debate[i]["log"]["judge"]["verdict"] == gt
        q_correct = direct[i]["log"]["answer"] == gt
        if d_correct and not q_correct:
            b += 1
        elif not d_correct and q_correct:
            c += 1

    if b + c == 0:
        return {"statistic": 0, "p_value": 1.0, "b": b, "c": c}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - stats.chi2.cdf(stat, df=1)
    return {"statistic": round(stat, 4), "p_value": round(p_value, 4), "b": b, "c": c}

def consensus_rate(results):
    """What fraction of debates reached early consensus."""
    debates = results["debate"]
    if not debates:
        return 0.0
    early = sum(1 for d in debates if d["log"].get("consensus_early", False))
    return early / len(debates)

def rounds_distribution(results):
    """Distribution of actual debate rounds used."""
    debates = results["debate"]
    counts = [len(d["log"].get("rounds", [])) for d in debates]
    return {"mean": np.mean(counts) if counts else 0, "counts": counts}

def generate_report(log_dir="logs", output_dir="figures"):
    """Generate all figures and print summary table."""
    os.makedirs(output_dir, exist_ok=True)
    results = load_logs(log_dir)

    # Accuracy table
    methods = ["direct_qa", "self_consistency", "debate"]
    labels = ["Direct QA (CoT)", "Self-Consistency", "Debate + Judge"]
    accuracies = []
    for m in methods:
        acc, n = compute_accuracy(results, m)
        accuracies.append({"Method": labels[methods.index(m)], "Accuracy": f"{acc:.1%}", "N": n})
    df = pd.DataFrame(accuracies)
    print("\n=== Accuracy Results ===")
    print(df.to_string(index=False))

    # Bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    accs = [compute_accuracy(results, m)[0] * 100 for m in methods]
    bars = ax.bar(labels, accs, color=["#4A90D9", "#7BC47F", "#E8644A"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("StrategyQA: Debate + Judge vs Baselines")
    ax.set_ylim(0, 100)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{acc:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_comparison.png"), dpi=150)
    plt.close()

    # Confidence distribution
    conf_stats = compute_confidence_stats(results)
    if conf_stats:
        fig, ax = plt.subplots(figsize=(6, 4))
        dist = conf_stats["distribution"]
        ax.bar([str(k) for k in range(1, 6)], [dist.get(k, 0) for k in range(1, 6)],
               color="#4A90D9")
        ax.set_xlabel("Confidence Score")
        ax.set_ylabel("Count")
        ax.set_title(f"Judge Confidence Distribution (mean={conf_stats['mean']:.2f})")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "confidence_distribution.png"), dpi=150)
        plt.close()

    # McNemar's test
    mc = mcnemar_test(results)
    if mc:
        print(f"\n=== McNemar's Test (Debate vs Direct QA) ===")
        print(f"Statistic: {mc['statistic']}, p-value: {mc['p_value']}")
        print(f"Debate correct & Direct wrong: {mc['b']}")
        print(f"Debate wrong & Direct correct: {mc['c']}")

    # Consensus rate
    cr = consensus_rate(results)
    print(f"\n=== Consensus Rate: {cr:.1%} ===")

    # Rounds distribution
    rd = rounds_distribution(results)
    print(f"=== Average rounds: {rd['mean']:.1f} ===")

    # Confidence vs accuracy
    debates = results["debate"]
    if debates:
        conf_groups = {}
        for d in debates:
            gt = "Yes" if d["ground_truth"] else "No"
            conf = d["log"]["judge"]["confidence"]
            correct = d["log"]["judge"]["verdict"] == gt
            conf_groups.setdefault(conf, []).append(correct)

        fig, ax = plt.subplots(figsize=(6, 4))
        xs = sorted(conf_groups.keys())
        ys = [np.mean(conf_groups[x]) * 100 for x in xs]
        ns = [len(conf_groups[x]) for x in xs]
        ax.bar([str(x) for x in xs], ys, color="#E8644A")
        for i, (x, y, n) in enumerate(zip(xs, ys, ns)):
            ax.text(i, y + 1, f"n={n}", ha="center", fontsize=9)
        ax.set_xlabel("Judge Confidence")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Accuracy by Judge Confidence Level")
        ax.set_ylim(0, 105)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "confidence_vs_accuracy.png"), dpi=150)
        plt.close()

    print(f"\nFigures saved to {output_dir}/")
    return results

if __name__ == "__main__":
    generate_report()
