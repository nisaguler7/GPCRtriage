"""
data/probe_gpcrdb_residues.py
The GPCRdb API reference does not define the response fields of /services/residues/..., so this script
only DOWNLOADS one receptor and PRINTS the raw structure; nothing is parsed or assumed.

    python -m data.probe_gpcrdb_residues
"""
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import RAW_DIR

BASE = "https://gpcrdb.org/services"
ENTRY = "adrb2_human"


def main():
    for path in (f"residues/{ENTRY}/", f"residues/extended/{ENTRY}/"):
        r = requests.get(f"{BASE}/{path}", headers={"Accept": "application/json"}, timeout=60)
        print(f"\n=== GET /services/{path} -> HTTP {r.status_code}, {len(r.content)} bytes")
        if r.status_code != 200:
            print(r.text[:300])
            continue
        data = r.json()
        (RAW_DIR / f"gpcrdb_probe_{path.replace('/', '_')}.json").write_text(json.dumps(data, indent=1))
        print("top-level type:", type(data).__name__, "| length:", len(data))
        first = data[0] if isinstance(data, list) else data
        print("first item:", json.dumps(first, ensure_ascii=False)[:600])
        if isinstance(data, list) and isinstance(first, dict):
            print("keys:", sorted(first.keys()))
            for k in first:
                if "segment" in k.lower():
                    vals = []
                    for d in data:
                        v = d.get(k)
                        if v not in vals:
                            vals.append(v)
                    print(f"distinct values of '{k}' (in order): {vals}")


if __name__ == "__main__":
    main()
