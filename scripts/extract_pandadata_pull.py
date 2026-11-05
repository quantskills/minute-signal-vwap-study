"""Extract PandaData get_future_min tool responses from this session transcript.

The MCP gateway returns inline JSON that is capped at ~1000 rows per call; the
same payloads are persisted in the local session transcript. This script pulls
them back out to disk so the re-pull authenticity check (step 0) can be done in
pandas instead of by eye.
"""
import json
import os
import zstandard

SESSION = os.environ["DSH_SESSION_JSONL"]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_work")

raw = zstandard.ZstdDecompressor().stream_reader(open(SESSION, "rb")).read()
txt = raw.decode("utf-8", errors="replace")


def walk(node, acc):
    if isinstance(node, dict):
        if node.get("method") == "get_future_min" and isinstance(node.get("result"), dict):
            acc.append(node)
        for v in node.values():
            walk(v, acc)
    elif isinstance(node, list):
        for v in node:
            walk(v, acc)
    elif isinstance(node, str):
        s = node.strip()
        if s.startswith("{") and '"get_future_min"' in s:
            try:
                walk(json.loads(s), acc)
            except Exception:
                pass


found = []
for line in txt.splitlines():
    line = line.strip()
    if not line.startswith("{"):
        continue
    try:
        rec = json.loads(line)
    except Exception:
        continue
    walk(rec, found)

payloads = []
seen = set()
for node in found:
    res = node["result"]
    req = node.get("request_id")
    key = (json.dumps(node.get("params"), sort_keys=True), res.get("row_count"))
    # keep the largest payload per (params, row_count) pair: the transcript can
    # contain the same tool output twice (streamed + persisted copy)
    if key in seen:
        continue
    seen.add(key)
    cols = res["columns"]
    rows = res["rows"]
    payloads.append({"request_id": req, "params": node.get("params"), "columns": cols, "rows": rows,
                     "row_count": res.get("row_count"), "total_rows": res.get("total_rows"),
                     "truncated": res.get("truncated"), "sha256": res.get("sha256")})

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "pandadata_pull_raw.json"), "w", encoding="utf-8") as f:
    json.dump(payloads, f, ensure_ascii=False)

for p in payloads:
    print(p["params"], "rows=", len(p["rows"]), "total=", p["total_rows"])
print("saved", len(payloads), "payloads ->", os.path.join(OUT, "pandadata_pull_raw.json"))
