"""Make one OpenAI call using the key from .env. Run: python scripts/check_openai.py"""
import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

if not os.getenv("OPENAI_API_KEY", "").startswith("sk-") or "your-key" in os.environ["OPENAI_API_KEY"]:
    sys.exit("OPENAI_API_KEY missing or still the placeholder. Copy .env.example to .env and set it.")

model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
try:
    reply = ChatOpenAI(model=model, max_tokens=10, timeout=30).invoke("Reply with exactly: OK")
except Exception as e:
    sys.exit(f"OpenAI call failed ({model}): {e}")

print(f"OpenAI reachable. Model {model} replied: {reply.content}")
