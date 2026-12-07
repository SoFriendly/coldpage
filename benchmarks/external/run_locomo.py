"""External public benchmark runner: LoCoMo-MC10 (Percena/locomo-mc10) on local Ollama.

Evaluates frontier_vm vs naive_rag vs sliding vs full on 10-way multiple-choice questions
spanning long multi-session conversations (100% deterministic objective grading).
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from coldpage.session import estimate_request_tokens, estimate_tokens  # noqa: E402
from coldpage.vm import (  # noqa: E402
    ColdPageStore,
    ContextVirtualMemory,
    Page,
    extract_entities,
    tokenize_bm25,
)

DEFAULT_DATA = Path(
    os.environ.get("COLDPAGE_LOCOMO_DATA", "data/locomo_mc10_with_name.json")
)

SYSTEM_PROMPT = (
    "You are answering multiple-choice questions about a long multi-session conversation between two people. "
    "Use the conversation history and any recalled excerpts to choose the single best option. "
    "Respond ONLY with the option letter A through J (for example: A)."
)

LETTERS = "ABCDEFGHIJ"
CHOICE_RE = re.compile(r"\b([A-J])\b")


def flatten_conversation(row: dict) -> list[dict]:
    """Flatten multi-session LoCoMo dialogue into chat messages with speaker names and session dates."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    sessions = row["haystack_sessions"]
    dates = row.get("haystack_session_datetimes") or [""] * len(sessions)
    for idx, (sess, dt) in enumerate(zip(sessions, dates), 1):
        date_prefix = f"[Session {idx} | {dt}]\n" if dt else f"[Session {idx}]\n"
        for m_idx, m in enumerate(sess):
            speaker = m.get("name") or m.get("role", "speaker")
            text = f"{speaker}: {m.get('content', '')}"
            if m_idx == 0:
                text = date_prefix + text
            msgs.append({"role": m.get("role", "user"), "content": text})
    return msgs


def format_mc_question(row: dict) -> str:
    lines = [f"Question: {row['question']}", "Options:"]
    for letter, choice in zip(LETTERS, row["choices"]):
        lines.append(f"{letter}. {choice}")
    lines.append("Reply with only the single letter (A-J) of the best answer.")
    return "\n".join(lines)


def parse_choice(reply: str, choices: list[str]) -> int:
    text = reply.strip()
    if text and text[0].upper() in LETTERS and (len(text) == 1 or text[1] in ".): \n"):
        return LETTERS.index(text[0].upper())
    m = CHOICE_RE.search(text)
    if m:
        return LETTERS.index(m.group(1))
    # Fallback: exact choice text match
    low = text.lower()
    for i, c in enumerate(choices):
        if str(c).lower() in low:
            return i
    return -1


def sliding_window_messages(messages: list[dict], max_tokens: int) -> list[dict]:
    sys_msgs = [m for m in messages[:1] if m.get("role") == "system"]
    rest = messages[len(sys_msgs) :]
    kept = []
    used = estimate_request_tokens(sys_msgs)
    for msg in reversed(rest):
        cost = estimate_tokens(msg.get("content") or "") + 8
        if used + cost > max_tokens and kept:
            break
        kept.append(msg)
        used += cost
    kept.reverse()
    return sys_msgs + kept


def build_rag_store(messages: list[dict], evicted_end: int) -> ColdPageStore:
    store = ColdPageStore()
    for idx in range(1, evicted_end):
        c = messages[idx].get("content") or ""
        store.add(
            Page(
                page_id=f"r{idx:04d}",
                turn_index=idx,
                role=messages[idx].get("role", "user"),
                content=c,
                compact_view=c[:900],
                entities=extract_entities(c),
                terms=tokenize_bm25(c),
                tokens=estimate_tokens(c),
            )
        )
    return store


def ollama_chat(url: str, model: str, messages: list[dict], num_ctx: int) -> dict:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    for include_think in (True, False):
        conn = http.client.HTTPConnection(host, port, timeout=900)
        try:
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"num_ctx": num_ctx, "temperature": 0, "seed": 42, "num_predict": 32},
            }
            if include_think:
                payload["think"] = False
            conn.request("POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status == 400 and include_think:
                err_body = resp.read(300)
                if b"think" in err_body.lower():
                    continue
                raise RuntimeError(f"Ollama HTTP 400: {err_body!r}")
            if resp.status != 200:
                raise RuntimeError(f"Ollama HTTP {resp.status}: {resp.read(300)!r}")
            return json.load(resp)
        finally:
            conn.close()
    raise RuntimeError("Ollama request failed")


def load_stratified_sample(path: Path, per_type: int) -> list[dict]:
    """Deterministically select up to `per_type` questions per category spread across conversations."""
    by_type = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            by_type[row["question_type"]].append(row)
    selected = []
    for qtype in sorted(by_type):
        items = by_type[qtype]
        step = max(1, len(items) // max(1, per_type))
        selected.extend(items[::step][:per_type])
    return selected


def conv_key(row: dict) -> str:
    dates = row.get("haystack_session_datetimes") or []
    first_msg = row["haystack_sessions"][0][0].get("content", "") if row.get("haystack_sessions") else ""
    raw = json.dumps([dates[:3], first_msg[:80]]).encode("utf-8")
    return hashlib.blake2s(raw, digest_size=6).hexdigest()


def run_arm(
    arm: str,
    rows: list[dict],
    *,
    model: str,
    ollama_url: str,
    budget: int,
    num_ctx: int,
):
    # Group questions by conversation so we ingest each dialogue ONCE per arm (just like a live session!)
    grouped = defaultdict(list)
    for row in rows:
        grouped[conv_key(row)].append(row)

    results = []
    total_pt = 0
    total_gt = 0
    peak_pt = 0
    total_wall = 0.0
    total_ov_ms = 0.0

    for ckey, qrows in grouped.items():
        base_msgs = flatten_conversation(qrows[0])
        vm = None
        rag_window = None
        rag_store = None
        slide_window = None

        t_prep = time.perf_counter()
        if arm in ("coldpage", "frontier_vm", "paged_rag"):
            vm = ContextVirtualMemory(
                epoch_trigger=int(budget * 0.80),
                working_target=int(budget * 0.32),
                hard_limit=budget,
                epoch_budget=int(budget * 0.28),
                recall_budget=min(2000, int(budget * 0.30)),
                keep_recent=4,
                epistemic=(arm == "frontier_vm"),
                supersession_hint=(arm == "coldpage"),
                max_recall_pages=5,
                min_recall_score=1.8,
            )
            # Ingest conversation in session chunks
            for end in range(2, len(base_msgs) + 1):
                if base_msgs[end - 1].get("role") == "user" or end == len(base_msgs):
                    vm.assemble(base_msgs[:end])
        elif arm == "naive_rag":
            recall_toks = min(2000, int(budget * 0.30))
            rag_window = sliding_window_messages(base_msgs, budget - recall_toks - 180)
            live_count = len(rag_window) - 1
            evicted_end = max(1, len(base_msgs) - live_count)
            rag_store = build_rag_store(base_msgs, evicted_end)
        elif arm == "sliding":
            slide_window = sliding_window_messages(base_msgs, budget - 180)
        total_ov_ms += (time.perf_counter() - t_prep) * 1000.0

        for row in qrows:
            q_text = format_mc_question(row)
            t_ov = time.perf_counter()
            if arm == "full":
                active = base_msgs + [{"role": "user", "content": q_text}]
            elif arm == "sliding":
                active = slide_window + [{"role": "user", "content": q_text}]
            elif arm == "naive_rag":
                recall_toks = min(2000, int(budget * 0.30))
                hits = rag_store.retrieve(
                    q_text, exclude_turns=set(), max_pages=5, max_tokens=recall_toks, min_score=1.8
                )
                msg = {"role": "user", "content": q_text}
                if hits:
                    chunks = [f"[turn {p.turn_index}]\n{p.content[:600]}" for p, _ in hits]
                    msg["content"] = "[RETRIEVED EXCERPTS]\n" + "\n---\n".join(chunks) + "\n[END]\n\n" + q_text
                active = rag_window + [msg]
            elif arm in ("coldpage", "frontier_vm", "paged_rag"):
                # Query cleanly against the pre-warmed conversation without polluting subsequent independent Qs
                asm = vm.assemble(base_msgs + [{"role": "user", "content": q_text}])
                active = asm.messages
                # Restore raw hash length so independent MC questions evaluate cleanly on the same base conversation
                vm._raw_hashes = vm._raw_hashes[:-1]
            else:
                raise ValueError(arm)
            ov_ms = (time.perf_counter() - t_ov) * 1000.0
            total_ov_ms += ov_ms

            t_req = time.perf_counter()
            resp = ollama_chat(ollama_url, model, active, num_ctx=num_ctx)
            wall_s = time.perf_counter() - t_req
            reply = (resp["message"]["content"] or "").strip()
            pt = int(resp.get("prompt_eval_count") or estimate_request_tokens(active))
            gt = int(resp.get("eval_count") or 0)
            pred = parse_choice(reply, row["choices"])
            gold = int(row["correct_choice_index"])
            passed = pred == gold

            total_pt += pt
            total_gt += gt
            peak_pt = max(peak_pt, pt)
            total_wall += wall_s
            results.append(
                {
                    "question_id": row["question_id"],
                    "type": row["question_type"],
                    "passed": passed,
                    "pred": pred,
                    "gold": gold,
                    "prompt_tokens": pt,
                    "generated_tokens": gt,
                    "wall_seconds": round(wall_s, 2),
                    "reply": reply,
                }
            )
            print(
                f"  [{arm:11s}] {row['question_type']:18s} pass={str(passed):5s} "
                f"pred={pred} gold={gold} pt={pt:5d} wall={wall_s:4.1f}s | {reply[:30]!r}",
                flush=True,
            )

    correct = sum(1 for r in results if r["passed"])
    total_tokens = total_pt + total_gt
    by_type = defaultdict(lambda: [0, 0])
    for r in results:
        by_type[r["type"]][0] += int(r["passed"])
        by_type[r["type"]][1] += 1
    return {
        "arm": arm,
        "correct": correct,
        "total": len(results),
        "accuracy": round(correct / max(1, len(results)), 4),
        "by_type": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_type.items())},
        "peak_prompt_tokens": peak_pt,
        "total_tokens": total_tokens,
        "tokens_per_correct": round(total_tokens / correct, 1) if correct else None,
        "total_wall_seconds": round(total_wall, 2),
        "total_overhead_ms": round(total_ov_ms, 2),
        "questions": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--arms", nargs="+", default=["coldpage", "naive_rag", "sliding", "full"])
    ap.add_argument("--per-type", type=int, default=8, help="questions sampled per LoCoMo category (5 categories)")
    ap.add_argument("--budget", type=int, default=5000, help="bounded prompt ceiling in tokens")
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    rows = load_stratified_sample(args.data, args.per_type)
    print(f"LoCoMo-MC10 stratified sample: {len(rows)} questions ({args.per_type}/category), model={args.model}", flush=True)

    report = (
        json.loads(args.out.read_text())
        if args.out and args.out.exists()
        else {
            "dataset": "Percena/locomo-mc10",
            "model": args.model,
            "sample_size": len(rows),
            "per_type": args.per_type,
            "budget": args.budget,
            "num_ctx": args.num_ctx,
            "arms": {},
        }
    )
    # Warm model once so arm #1 does not pay cold model-load latency
    ollama_chat(args.ollama_url, args.model, [{"role": "user", "content": "OK"}], num_ctx=4096)

    for arm in args.arms:
        if arm in report["arms"]:
            r = report["arms"][arm]
            print(f"{arm:12s} | (resumed) {r['correct']}/{r['total']} ({r['accuracy']*100:.1f}%)", flush=True)
            continue
        res = run_arm(
            arm,
            rows,
            model=args.model,
            ollama_url=args.ollama_url,
            budget=args.budget,
            num_ctx=args.num_ctx,
        )
        report["arms"][arm] = res
        print(
            f"{arm:12s} | score={res['correct']:2d}/{res['total']} ({res['accuracy']*100:5.1f}%) "
            f"| peak={res['peak_prompt_tokens']:5d} | total_toks={res['total_tokens']:7d} "
            f"| toks/correct={res['tokens_per_correct']} | wall={res['total_wall_seconds']:5.1f}s "
            f"| {res['by_type']}",
            flush=True,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(args.out)


if __name__ == "__main__":
    main()
