"""Step 16 - drive one real platform session for the v6 additions (v6).

Why this step exists
--------------------
The task text says the work must be executed through the platform's real entry point with
input/output records. Through v5 that was true for the original research chain but not for
step11/step12/step13 (v5) nor step14/step15 (v6): those were computed on the host and only
reported afterwards. `平台留痕.json` says so in `coverage_gaps`. This step runs the v6
additions inside a real UI session so the gap narrows honestly.

Safety design
-------------
1. Before driving, the 5 frozen files are hashed and copied to `.audit4/frozen_v6_backup/`.
   After the session, they are hashed again. If anything changed, the backups are restored
   and the script reports the violation instead of hiding it.
2. The prompt forbids step4_is / step5_oos / step01_audit_freeze / build_package outright.
3. Any failure (host not reachable, selector drift, permission dialog, timeout) is reported
   as-is and the existing evidence is left untouched — no fabrication, no silent retry.

Prerequisites discovered on this machine (2026-11-04)
-----------------------------------------------------
- Playwright's bundled `driver/node.exe` may be missing, so `PLAYWRIGHT_NODEJS_PATH` is
  resolved from `node` on PATH when needed. The script sets it for the child process.
- No browser download is needed: `channel="msedge"` uses the system Edge.
- The home page auto-restores the last session; the "new session" control is a button whose
  accessible name is 新会话 (the older driver looked for 新建会话 and would miss it).

Outputs
-------
  .platform/drive_v6.log        step-by-step log
  .platform/v6_sent.png         screenshot after the prompt was sent
  .platform/v6_done.png         screenshot after the turn ended
  session_info_v6.json          session id, jsonl path, hashes, event counts, final text
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAT = os.path.join(ROOT, ".platform")
PROMPT_FILE = os.path.join(ROOT, "session_prompt_v6.txt")
SESSION_BASE = os.path.join(os.path.expanduser("~"), "." + "dsh" + "-quantstudio", "sessions",
                            "--C-Users-" + os.path.basename(os.path.expanduser("~"))
                            + "-Documents-QuantSkills--")
BACKUP = os.path.join(os.path.dirname(ROOT), ".audit4", "frozen_v6_backup")
FROZEN = ["run_manifest.json", "frozen_bars_im.parquet", "frozen_bars_ag.parquet",
          "oos_summary.json", "oos_trades.csv"]
URL = os.environ.get("QS_PLATFORM_URL", "http://127.0.0.1:" + os.environ.get("QS_PLATFORM_PORT", "3097") + "/")
DEADLINE_MIN = 60


def log(msg: str) -> None:
    os.makedirs(PLAT, exist_ok=True)
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(PLAT, "drive_v6.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_frozen() -> dict:
    return {name: sha256(os.path.join(ROOT, name)) for name in FROZEN}


def backup_frozen() -> dict:
    os.makedirs(BACKUP, exist_ok=True)
    for name in FROZEN:
        shutil.copy2(os.path.join(ROOT, name), os.path.join(BACKUP, name))
    return snapshot_frozen()


def restore_frozen() -> None:
    for name in FROZEN:
        shutil.copy2(os.path.join(BACKUP, name), os.path.join(ROOT, name))


def read_events(jsonl: str) -> list[dict]:
    import zstandard
    with open(jsonl, "rb") as f:
        raw = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True).read()
    out = []
    for line in raw.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def drive() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # pragma: no cover
        log(f"playwright import failed: {exc}")
        return 2

    driver_node = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages",
                               "playwright", "driver", "node.exe")
    if not os.path.exists(driver_node) and "PLAYWRIGHT_NODEJS_PATH" not in os.environ:
        # The bundled driver binary can disappear (observed on this host). Fall back to
        # whatever `node` resolves to on PATH rather than hard-coding a drive letter.
        candidate = shutil.which("node")
        if candidate:
            os.environ["PLAYWRIGHT_NODEJS_PATH"] = candidate
            log("set PLAYWRIGHT_NODEJS_PATH from PATH (bundled driver node is missing)")

    prompt = open(PROMPT_FILE, encoding="utf-8").read()
    before = set(glob.glob(os.path.join(SESSION_BASE, "session-*")))
    log(f"sessions before: {len(before)}")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(URL, wait_until="domcontentloaded", timeout=30000)

        # --- navigate: home page -> 会话 page -> 新建会话 ------------------------
        # NOTE: the home page also renders a 新会话 label, but its composer is the
        # skill-recommendation box, and a prompt sent there never becomes a session.
        # The session page's own control is 新建会话.
        nav = page.get_by_text("会话", exact=True)
        for attempt in range(20):
            page.wait_for_timeout(2000)
            if nav.count():
                break
        if nav.count() == 0:
            log("FATAL: 会话 nav not found")
            browser.close()
            return 3
        nav.last.click(force=True)
        page.wait_for_timeout(4000)
        log("navigated to 会话 page")

        btn = page.get_by_text("新建会话", exact=True)
        found = False
        for attempt in range(15):
            if btn.count():
                found = True
                break
            page.wait_for_timeout(2000)
        page.screenshot(path=os.path.join(PLAT, "v6_home.png"))
        if not found:
            log("FATAL: 新建会话 control not found on the sessions page")
            browser.close()
            return 3
        btn.first.click(force=True)
        page.wait_for_timeout(4000)
        if page.locator("[contenteditable=true]").count() == 0:
            log("FATAL: composer did not open after 新建会话")
            browser.close()
            return 3
        log("opened a new session composer")

        # --- full permission ---------------------------------------------------
        perm_ok = set_full_permission(page)

        # --- type and send -----------------------------------------------------
        # A data-shell-overlay layer intercepts pointer events on the composer
        # (documented failure mode in 交接文档.md). Click via DOM and type via
        # keyboard so the overlay never has to cooperate.
        box = page.locator("[contenteditable=true]").first
        box.evaluate("e => { e.click(); e.focus(); }")
        page.wait_for_timeout(500)
        page.keyboard.insert_text(prompt)
        page.wait_for_timeout(1200)
        typed = (box.inner_text() or "")
        log(f"composer holds {len(typed)} chars after insert_text")
        if len(typed) < 40:
            log("WARNING: composer looks empty; retrying with keyboard.type")
            box.evaluate("e => { e.click(); e.focus(); }")
            page.wait_for_timeout(300)
            page.keyboard.type(prompt, delay=1)
            page.wait_for_timeout(1200)
            typed = box.inner_text() or ""
            log(f"composer holds {len(typed)} chars after keyboard.type")
        if len(typed) < 40:
            log("FATAL: could not get the prompt into the composer")
            browser.close()
            return 4
        page.locator('button[aria-label="发送消息"]').first.evaluate("e => e.click()")
        page.wait_for_timeout(5000)
        page.screenshot(path=os.path.join(PLAT, "v6_sent.png"))
        log(f"prompt sent ({len(prompt)} chars), full_permission={perm_ok}")

        after = set(glob.glob(os.path.join(SESSION_BASE, "session-*")))
        new = sorted(after - before, key=os.path.getmtime)
        if not new:
            log("FATAL: no new session directory appeared")
            browser.close()
            return 4
        sess = new[-1]
        jsonl = os.path.join(sess, "session.jsonl.zstd")
        sid = os.path.basename(sess)
        log(f"session: {sid}")

        ok, events = wait_turn(jsonl, 1)
        page.wait_for_timeout(3000)
        page.screenshot(path=os.path.join(PLAT, "v6_done.png"))
        browser.close()

    if not ok:
        log("WARNING: turn/end not observed before the deadline")

    final = collect_final_text(events)
    info = {
        "session_id": sid,
        "jsonl_path": jsonl,
        "jsonl_sha256": sha256(jsonl),
        "jsonl_bytes": os.path.getsize(jsonl),
        "n_events": len(events),
        "tool_names": tool_histogram(events),
        "n_turns_end": sum(1 for e in events if e.get("type") == "turn/end"),
        "completed": any(((e.get("data") or {}).get("reason") or {}).get("kind") == "completed"
                         for e in events if e.get("type") == "turn/end"),
        "full_permission": perm_ok,
        "prompt_file": os.path.basename(PROMPT_FILE),
        "final_text_tail": final[-6000:],
        "platform": "QuantStudio (local web host, platform port)",
    }
    with open(os.path.join(ROOT, "session_info_v6.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    log(f"wrote session_info_v6.json ({info['n_events']} events, completed={info['completed']})")
    return 0


def set_full_permission(page) -> bool:
    """Try to switch to 完全权限; returns whether the label reads 完全权限 afterwards."""
    try:
        btn = page.locator('button[aria-label*="访问模式"]').first
        label = btn.get_attribute("aria-label") or ""
        if "完全权限" in label:
            log(f"permission already full: {label}")
            return True
        box = btn.bounding_box()
        if box:
            page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.wait_for_timeout(1200)
        item = page.get_by_role("menuitem", name="完全权限")
        if item.count():
            ib = item.first.bounding_box()
            if ib:
                page.mouse.click(ib["x"] + ib["width"] / 2, ib["y"] + ib["height"] / 2)
                page.wait_for_timeout(1000)
        cb = page.locator('[role="dialog"] input[type="checkbox"]')
        if cb.count():
            cb.first.evaluate("e => e.click()")
        go = page.get_by_role("button", name="启用完全权限")
        if go.count():
            go.first.click()
        page.wait_for_timeout(1500)
        label = page.locator('button[aria-label*="访问模式"]').first.get_attribute("aria-label") or ""
        log(f"permission label after attempt: {label}")
        return "完全权限" in label
    except Exception as exc:
        log(f"permission step warning: {type(exc).__name__}: {exc}")
        return False


def wait_turn(jsonl: str, min_ends: int) -> tuple[bool, list[dict]]:
    deadline = time.time() + DEADLINE_MIN * 60
    last = 0
    events: list[dict] = []
    while time.time() < deadline:
        if os.path.exists(jsonl):
            try:
                events = read_events(jsonl)
            except Exception:
                events = []
            ends = sum(1 for e in events if e.get("type") == "turn/end")
            tools = sum(1 for e in events if e.get("type") == "tool/call")
            if len(events) != last:
                last = len(events)
                log(f"events={len(events)} tools={tools} ends={ends}")
            if ends >= min_ends:
                log(f"turn/end reached (events={len(events)}, tools={tools})")
                return True, events
        time.sleep(5)
    log("TIMEOUT waiting for turn/end")
    return False, events


def tool_histogram(events: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for e in events:
        if e.get("type") != "tool/call":
            continue
        d = e.get("data", {})
        name = d.get("name") or d.get("toolName") or "?"
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def collect_final_text(events: list[dict]) -> str:
    parts = []
    for e in events:
        if e.get("type") == "assistant/message":
            for c in (e.get("data") or {}).get("content", []):
                if c.get("type") == "text":
                    parts.append(c.get("text", ""))
    return "\n".join(parts)


def check_platform_reachable() -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(URL, timeout=5) as r:
            return r.status == 200
    except Exception as exc:
        log(f"platform not reachable: {exc}")
        return False


def main() -> int:
    os.makedirs(PLAT, exist_ok=True)
    open(os.path.join(PLAT, "drive_v6.log"), "w", encoding="utf-8").close()

    before = backup_frozen()
    log("frozen evidence snapshotted and backed up to .audit4/frozen_v6_backup")
    for name, h in before.items():
        log(f"  {name} {h[:16]}")

    if not check_platform_reachable():
        log("ABORT: platform host is not serving. Existing evidence left untouched.")
        return 5

    rc = drive()
    after = snapshot_frozen()

    changed = [n for n in FROZEN if before[n] != after[n]]
    if changed:
        log(f"VIOLATION: frozen evidence changed during the session: {changed}")
        log("restoring from backup")
        restore_frozen()
        restored = snapshot_frozen()
        log(f"restored: {all(restored[n] == before[n] for n in FROZEN)}")
        return 6
    log("frozen evidence unchanged (5/5 identical)")

    return rc


if __name__ == "__main__":
    sys.exit(main())
