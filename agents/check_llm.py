"""
agents/check_llm.py
Checks that the evidence-report layer can reach the language-model provider, before the interface is used.

    python -m agents.check_llm              # key present? models reachable? one short completion
    python -m agents.check_llm --list       # also print every model id the key can use

The key is read from the GROQ_API_KEY environment variable (or an optional .env). This script never
prints the key, never writes it to a file and never sends it anywhere except the provider's API.
Nothing here affects a prediction: the report layer narrates evidence that the pipeline has already
computed, and every number in the manuscript is produced with this layer switched off.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import GROQ_API_KEY, LLM_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print the model ids available to this key")
    ap.add_argument("--model", default=LLM_MODEL, help="model id to test")
    ap.add_argument("--max-tokens", type=int, default=400, help="completion budget for the test call")
    a = ap.parse_args()

    key = os.environ.get("GROQ_API_KEY", GROQ_API_KEY)
    if not key or key == "your-key-here":
        raise SystemExit("GROQ_API_KEY is not set.\n"
                         "  PowerShell, this session:  $env:GROQ_API_KEY='<key>'\n"
                         "  PowerShell, permanently:   setx GROQ_API_KEY \"<key>\"   (then open a new window)\n"
                         "Do not put the key in a source file.")
    print(f"key found: {len(key)} characters, ends with ...{key[-4:]}")   # never the whole key

    try:
        from groq import Groq
    except ImportError:
        raise SystemExit("The groq package is missing:  pip install groq")
    client = Groq(api_key=key)

    try:
        ids = sorted(m.id for m in client.models.list().data)
    except Exception as e:
        raise SystemExit(f"Could not reach the provider: {e}")
    print(f"models available to this key: {len(ids)}")
    if a.list:
        for i in ids:
            print(f"   {i}")
    if a.model not in ids:
        print(f"\n'{a.model}' is NOT in the list. Pick one of the ids above and set it with\n"
              f"  $env:AGENTGPCR_LLM='<model id>'\nor the report layer will fail.")
        raise SystemExit(1)

    r = client.chat.completions.create(
        model=a.model, max_tokens=a.max_tokens, temperature=0,
        messages=[{"role": "user", "content": "Reply with exactly: connection ok"}])
    msg = r.choices[0].message
    text = (msg.content or "").strip()
    reasoning = (getattr(msg, "reasoning", None) or "")
    u = getattr(r, "usage", None)
    print(f"\n{a.model} replied: {text!r}")
    if reasoning:
        print(f"(the model also produced {len(reasoning)} characters of reasoning, which the pipeline ignores)")
    if u:
        print(f"tokens: prompt {u.prompt_tokens}, completion {u.completion_tokens} of {a.max_tokens} allowed")
    if not text:
        raise SystemExit("\nThe reply carried no text. A reasoning model can spend the whole completion budget on\n"
                         "its reasoning; retry with a larger budget, e.g. --max-tokens 1000. If the text stays\n"
                         "empty, choose another model id with --list and set it with $env:AGENTGPCR_LLM.")
    print("\nThe evidence-report tab of the interface is ready to use.")


if __name__ == "__main__":
    main()
