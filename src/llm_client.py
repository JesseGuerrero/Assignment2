import os
import re
import openai
import yaml

def _resolve_env(value):
    """Replace ${VAR} with environment variable."""
    if isinstance(value, str):
        return re.sub(r'\$\{(\w+)\}', lambda m: os.environ.get(m.group(1), m.group(0)), value)
    return value

def load_config(path="config.yaml"):
    with open(path) as f:
        config = yaml.safe_load(f)
    # Resolve env vars in llm section
    for key in config.get("llm", {}):
        config["llm"][key] = _resolve_env(config["llm"][key])
    return config

def get_client(config=None):
    if config is None:
        config = load_config()
    return openai.OpenAI(
        base_url=config["llm"]["api_url"],
        api_key=config["llm"]["api_key"],
    )

def chat(messages, config=None, temperature=None, max_tokens=None):
    if config is None:
        config = load_config()
    client = get_client(config)
    resp = client.chat.completions.create(
        model=config["llm"]["model"],
        messages=messages,
        temperature=temperature or config["llm"]["temperature"],
        max_tokens=max_tokens or config["llm"]["max_tokens"],
    )
    return resp.choices[0].message.content
