#!/usr/bin/env python3
"""Flask web UI for the Debate + Judge pipeline."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import threading
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from src.llm_client import load_config
from src.orchestrator import run_debate
from src.baselines import direct_qa

app = Flask(__name__)
CORS(app)

config = load_config(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml"))

# Store for live updates
debate_state = {"running": False, "events": [], "result": None}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/debate", methods=["POST"])
def start_debate():
    data = request.json
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400
    if debate_state["running"]:
        return jsonify({"error": "Debate already running"}), 409

    debate_state["running"] = True
    debate_state["events"] = []
    debate_state["result"] = None

    def run():
        def callback(event, data):
            debate_state["events"].append({"event": event, "data": data})

        try:
            result = run_debate(question, config, callback=callback)
            debate_state["result"] = result
        except Exception as e:
            debate_state["events"].append({"event": "error", "data": str(e)})
        finally:
            debate_state["running"] = False

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return jsonify({"status": "started"})

@app.route("/api/direct", methods=["POST"])
def run_direct():
    data = request.json
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400
    try:
        result = direct_qa(question, config)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/events")
def get_events():
    since = int(request.args.get("since", 0))
    events = debate_state["events"][since:]
    return jsonify({
        "events": events,
        "running": debate_state["running"],
        "result": debate_state["result"] if not debate_state["running"] else None,
        "total": len(debate_state["events"]),
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
