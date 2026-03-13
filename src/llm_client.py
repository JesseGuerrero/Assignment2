import openai
import yaml

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)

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
