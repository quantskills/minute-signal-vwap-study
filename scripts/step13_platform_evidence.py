"""Step 13 - offline platform-evidence extract for the submission package (v5).

The platform accounts for 25 of the 100 quality points, and the task text requires that the work
"must be executed through the platform's real entry point and leave input/output records". A
reviewer who only receives the zip cannot open the platform's session store, and the packaged
`verify_delivery.py` deliberately skips the session check because the JSONL files are not
bundled. This step converts the sessions that belong to this study into one self-describing,
path-sanitised record that a reviewer can read and cross-check against the platform.

Sessions are discovered by content, not by hard-coded ids: the script reads every
`session.jsonl.zstd` under the platform session store, looks at the first user message, and keeps
the three that belong to this study (original run / peer-review revision / v4 read-only check).

Nothing in this file is machine-specific: the user home, the platform home and the project root
are resolved at run time and replaced by placeholders before writing.

Read-only: decompresses the JSONL, counts events/turns, extracts the tool histogram and the
sequence of pipeline scripts actually executed. No Playwright, no network.
"""
from __future__ import annotations

import glob
import json
import os
import re
from datetime import datetime, timezone

import zstandard

OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser("~")
PLATFORM_HOME = os.path.join(HOME, "." + "dsh" + "-quantstudio")
SESSION_ROOT = os.environ.get("QS_SESSION_DIR") or os.path.join(PLATFORM_HOME, "sessions")

# discovered by inspecting the first user message of each session
SIGNATURES = [
    ("original", "完成分钟级日内信号", "原始研究：单轮跑完 step0→step9，冻结链与全部产物在本会话内产生"),
    ("revision", "互审验收条件修订", "互审修订：按对方 5 项验收条件只改报告与 README，未重跑 step4/step5"),
    ("v4_check", "只读验证", "v4 只读复核：运行 verify_delivery.py 得 11/11，未改任何文件"),
    ("v6_run", "v6 收尾", "v6 平台执行：step11/12/14/15/13 + verify_delivery 在会话内真实运行；"
                          "明令禁止的 step4_is/step5_oos/step01/build_package 未被执行，冻结证据未变"),
]

SCRIPT_RE = re.compile(r"\b(step0_repull_check|step01_audit_freeze|step3_tests|step4_is|step5_oos|"
                       r"step6_sensitivity|step7_ag|step8_regimes_proxy|step9_key_numbers|"
                       r"step10_uncertainty|verify_delivery|step11_fee_recast|step12_regime_causality|"
                       r"step13_platform_evidence|step14_dual_window|step15_morning_leg|"
                       r"step16_platform_run)\b")
SHELL_TOOLS = {"pwsh", "bash", "shell", "command", "run_command"}
# the run order documented in 报告.md 附录 A; used to flag steps never executed in-platform
CANONICAL_ORDER = [
    "step0_repull_check", "step01_audit_freeze", "step3_tests", "step4_is", "step5_oos",
    "step6_sensitivity", "step7_ag", "step8_regimes_proxy", "step10_uncertainty",
    "step9_key_numbers", "step11_fee_recast", "step12_regime_causality",
    "step14_dual_window", "step15_morning_leg", "step13_platform_evidence", "verify_delivery",
]

# built at run time so this file never contains a machine-specific path
PLACEHOLDER_BY_PATH = [
    (PLATFORM_HOME, "<PLATFORM_HOME>"),
    (os.path.join(HOME, "Documents", "QuantSkills", os.path.basename(OUT)), "<PROJECT_ROOT>"),
    (os.path.join(HOME, "Documents", "QuantSkills"), "<QUANTSKILLS_ROOT>"),
    (HOME, "<USER_HOME>"),
]
PLACEHOLDER_MEANING = {
    "<PLATFORM_HOME>": "平台本机数据目录（会话存储、bootstrap 配置、启动器）",
    "<PROJECT_ROOT>": "本课题目录",
    "<QUANTSKILLS_ROOT>": "工作区根目录",
    "<USER_HOME>": "用户主目录",
}


def sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_events(path: str) -> list[dict]:
    with open(path, "rb") as f:
        raw = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True).read()
    events = []
    for line in raw.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def first_user_text(events: list[dict]) -> str:
    for e in events:
        if e.get("type") != "user/message":
            continue
        data = e.get("data") or {}
        if (data.get("source") or {}).get("kind") == "plugin":
            continue
        for part in data.get("content", []):
            if part.get("type") == "text":
                return part.get("text", "")
    return ""


def discover() -> list[tuple[str, str, str, list[dict], str]]:
    """Find the study's sessions by content; return (session_id, role, description, events, path)."""
    found = []
    pattern = os.path.join(SESSION_ROOT, "**", "session.jsonl.zstd")
    for path in sorted(glob.glob(pattern, recursive=True)):
        sid = os.path.basename(os.path.dirname(path))
        events = read_events(path)
        text = first_user_text(events)
        if "LSY04" not in text and "延迟" not in text:
            continue
        for role, needle, note in SIGNATURES:
            if needle in text:
                found.append((sid, role, note, events, path))
                break
    order = {role: i for i, (role, _, _) in enumerate(SIGNATURES)}
    found.sort(key=lambda t: order.get(t[1], 99))
    return found


def summarise(session_id: str, role: str, note: str, events: list[dict], path: str) -> dict:
    turns = [e for e in events if e.get("type") == "turn/end"]
    calls = [e for e in events if e.get("type") == "tool/call"]

    tool_counts: dict[str, int] = {}
    scripts: list[str] = []
    for c in calls:
        data = c.get("data", {})
        name = data.get("name") or data.get("toolName") or "?"
        tool_counts[name] = tool_counts.get(name, 0) + 1
        if name not in SHELL_TOOLS:
            continue
        try:
            args = json.loads(data.get("arguments", "{}"))
        except (json.JSONDecodeError, TypeError):
            continue
        cmd = args.get("command") or ""
        for m in SCRIPT_RE.finditer(cmd):
            if not scripts or scripts[-1] != m.group(1):
                scripts.append(m.group(1))

    stamps = [e["time"] for e in events if isinstance(e.get("time"), (int, float))]
    last_turn = turns[-1].get("data", {}) if turns else {}
    kinds = [((t.get("data") or {}).get("reason") or {}).get("kind") for t in turns]
    return {
        "session_id": session_id,
        "role": role,
        "description": note,
        "jsonl_sha256": sha256(path),
        "jsonl_bytes": os.path.getsize(path),
        "n_events": len(events),
        "n_turns_end": len(turns),
        "turn_end_reasons": kinds,
        "completed": bool(turns) and last_turn.get("reason", {}).get("kind") == "completed",
        "last_turn_end": last_turn,
        "first_event_utc": datetime.fromtimestamp(min(stamps) / 1000, tz=timezone.utc).isoformat()
        if stamps else None,
        "last_event_utc": datetime.fromtimestamp(max(stamps) / 1000, tz=timezone.utc).isoformat()
        if stamps else None,
        "tool_names": dict(sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "n_tool_calls": len(calls),
        "pipeline_scripts_in_order": scripts,
    }


def sanitise(obj):
    text = json.dumps(obj, ensure_ascii=False)
    for old, new in PLACEHOLDER_BY_PATH:
        text = text.replace(old, new)
    return json.loads(text)


def _coverage_gaps(records: list[dict]) -> dict:
    """Name the pipeline steps no platform session actually ran, instead of implying full coverage."""
    seen = {s for r in records for s in r.get("pipeline_scripts_in_order", [])}
    missing = [s for s in CANONICAL_ORDER if s not in seen]
    gap_notes = {
        "step10_uncertainty": (
            "脚本本身在平台会话内从未执行；uncertainty_im.json 由本机核对阶段生成后回填，"
            "会话中只对它做过读取。因此该项的'平台内产生'不成立，只能作为计算结果附证据。"
        ),
    }
    return {
        "documented_order": CANONICAL_ORDER,
        "executed_in_platform": [s for s in CANONICAL_ORDER if s in seen],
        "not_executed_in_platform": missing,
        "notes": {s: gap_notes[s] for s in missing if s in gap_notes},
        "statement": (
            "本文件只记录会话内可核验的调用。未出现在 executed_in_platform 的步骤，"
            "其产物是计算后回填，不宣称在平台内产生——这一点在报告 §附录 C.4 同步披露。"
        ),
    }


def main() -> int:
    found = discover()
    if not found:
        raise SystemExit(
            "no study session found. Set QS_SESSION_DIR to the platform sessions directory "
            "(the one containing session-*/session.jsonl.zstd)."
        )
    records = [summarise(sid, role, note, evs, path) for sid, role, note, evs, path in found]

    payload = {
        "generated_by": "scripts/step13_platform_evidence.py",
        "purpose": (
            "The task requires execution through the platform's real entry point with input/output "
            "records. This file is the offline, path-sanitised extract of those records: it can be "
            "checked against the platform session store by session id, without shipping the raw logs."
        ),
        "platform": "QuantStudio (local web host, default platform port)",
        "session_store": "<PLATFORM_HOME>/sessions/<workspace-slug>/<session-id>/session.jsonl.zstd",
        "discovery": "sessions are matched by their first user message, not by id",
        "how_to_verify": [
            "1. Open the session id under the platform's session store.",
            "2. Compare jsonl_bytes and jsonl_sha256 with session.jsonl.zstd in that directory.",
            "3. Check n_turns_end >= 1 and completed == true for each session.",
            "4. Compare pipeline_scripts_in_order with the run order in 报告.md 附录 A.",
        ],
        "sanitisation": {
            "kept": "session UUIDs (opaque handles; they contain no identity information and are the "
                    "only key a reviewer can use to look the record up)",
            "replaced": PLACEHOLDER_MEANING,
            "note": "no absolute path, user name or file-system layout survives in this file",
        },
        "sessions": records,
        "summary": {
            "n_sessions": len(records),
            "all_completed": all(r.get("completed") for r in records),
            "total_events": sum(r.get("n_events", 0) for r in records),
            "union_pipeline_scripts": sorted({s for r in records
                                              for s in r.get("pipeline_scripts_in_order", [])}),
        },
        "coverage_gaps": _coverage_gaps(records),
    }
    payload = sanitise(payload)

    # self-check: no leaked path or user name (both derived at run time, never literal here)
    blob = json.dumps(payload, ensure_ascii=False)
    needles = [os.path.basename(HOME), HOME, PLATFORM_HOME]
    needles += [os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(HOME, "Documents", "*"))]
    leaks = [n for n in needles if n and n in blob and len(n) > 3]
    if re.search(r"session-[0-9a-f]{8}-[0-9a-f]{4}", blob) is None:
        leaks.append("session ids missing (they are intentionally kept)")
    payload["sanitisation"]["self_check"] = {"leaks": leaks, "passed": not leaks}
    if leaks:
        raise SystemExit("platform evidence failed the sanitisation self-check: " + ", ".join(leaks))

    out = os.path.join(OUT, "平台留痕.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    print(f"wrote {out}")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=1))
    for r in payload["sessions"]:
        print(f"  {r['role']:10s} {r['session_id']}  events={r.get('n_events')}  "
              f"turns={r.get('n_turns_end')}  completed={r.get('completed')}  "
              f"scripts={','.join(r.get('pipeline_scripts_in_order', [])[:6])}"
              + ("..." if len(r.get("pipeline_scripts_in_order", [])) > 6 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
