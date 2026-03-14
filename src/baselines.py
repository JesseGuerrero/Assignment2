from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from src.llm_client import chat
from src.debater import parse_answer

def load_prompt(path):
    with open(path) as f:
        return f.read()

def direct_qa(question, config):
    """Baseline 1: Single LLM with CoT prompting."""
    prompt = load_prompt("prompts/direct_qa.txt").format(question=question)
    response = chat([{"role": "user", "content": prompt}], config)
    answer = parse_answer(response)
    return {"reasoning": response, "answer": answer}

def self_consistency(question, config, num_samples=7):
    """Baseline 2: Sample N answers and majority vote (parallel)."""
    prompt = load_prompt("prompts/direct_qa.txt").format(question=question)

    def sample(_):
        response = chat([{"role": "user", "content": prompt}], config, temperature=0.9)
        return response, parse_answer(response)

    with ThreadPoolExecutor(max_workers=num_samples) as pool:
        results = list(pool.map(sample, range(num_samples)))

    responses = [r[0] for r in results]
    answers = [r[1] for r in results]
    counts = Counter(answers)
    majority = counts.most_common(1)[0][0]
    return {
        "samples": responses,
        "answers": answers,
        "majority_vote": majority,
        "vote_counts": dict(counts),
    }
