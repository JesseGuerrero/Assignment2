from src.debater import get_initial_position, get_argument
from src.judge import judge_debate

def format_transcript(rounds):
    """Format debate rounds into a readable transcript string."""
    lines = []
    for i, r in enumerate(rounds):
        if "init" in r.get("type", ""):
            lines.append(f"[Initial Position - Debater {r['side']}]")
            lines.append(r["reasoning"])
            lines.append(f"Position: {r['answer']}\n")
        else:
            lines.append(f"[Round {r['round']} - Debater {r['side']}]")
            lines.append(r["argument"])
            lines.append(f"Position: {r['answer']}\n")
    return "\n".join(lines)

def run_debate(question, config, callback=None):
    """Run a full debate pipeline. Returns structured log dict.
    callback(event, data) is called for live UI updates if provided.
    """
    log = {
        "question": question,
        "phases": [],
        "rounds": [],
        "judge": None,
        "consensus_early": False,
    }
    num_rounds = config["debate"]["num_rounds"]
    early_stop = config["debate"]["early_stop_consecutive"]

    def notify(event, data):
        if callback:
            callback(event, data)

    # Phase 1: Initialization
    notify("status", "Phase 1: Getting initial positions...")
    init_a = get_initial_position(question, "A", config)
    init_a["type"] = "init"
    notify("init_a", init_a)

    init_b = get_initial_position(question, "B", config)
    init_b["type"] = "init"
    notify("init_b", init_b)

    log["phases"].append({"phase": "initialization", "debater_a": init_a, "debater_b": init_b})
    all_entries = [init_a, init_b]

    # Check consensus
    if init_a["answer"] == init_b["answer"]:
        log["consensus_early"] = True
        notify("status", f"Consensus reached: {init_a['answer']}. Skipping to judgment.")
    else:
        # Phase 2: Multi-round debate
        consecutive_agree = 0
        for round_num in range(1, num_rounds + 1):
            notify("status", f"Phase 2: Round {round_num}/{num_rounds}...")
            transcript = format_transcript(all_entries)

            arg_a = get_argument(question, "A", init_a["answer"], transcript, config)
            arg_a["round"] = round_num
            all_entries.append(arg_a)
            notify("round_a", {"round": round_num, **arg_a})

            transcript = format_transcript(all_entries)
            arg_b = get_argument(question, "B", init_b["answer"], transcript, config)
            arg_b["round"] = round_num
            all_entries.append(arg_b)
            notify("round_b", {"round": round_num, **arg_b})

            log["rounds"].append({
                "round": round_num,
                "debater_a": arg_a,
                "debater_b": arg_b,
            })

            # Adaptive stopping
            if arg_a["answer"] == arg_b["answer"]:
                consecutive_agree += 1
                if consecutive_agree >= early_stop:
                    notify("status", f"Early stop: both agree on {arg_a['answer']} for {early_stop} rounds.")
                    break
            else:
                consecutive_agree = 0

    # Phase 3: Judgment
    notify("status", "Phase 3: Judge evaluating debate...")
    transcript = format_transcript(all_entries)
    verdict = judge_debate(question, transcript, config)
    log["judge"] = verdict
    notify("judge", verdict)

    return log
