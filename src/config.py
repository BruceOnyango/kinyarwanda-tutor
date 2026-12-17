"""Config loader. Principles: FORGE-E (externalized config), SAFE-S (secrets from env)."""
import os
import yaml
from dotenv import load_dotenv

load_dotenv()  # reads .env into the environment; .env is gitignored (SAFE-S)


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["hf_token"] = os.environ.get("HF_TOKEN")  # secrets from env, never YAML
    return cfg