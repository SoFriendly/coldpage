"""External public benchmark runner: LongMemEval (xiaowu0162/longmemeval-cleaned) on local Ollama.

Tests long-horizon knowledge-update (revised facts) and multi-session recall across ~115,000-token
conversations that exceed typical small-model context windows.
"""

import argparse
import http.client
import json
import os
import re
import sys
import time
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
    os.environ.get("COLDPAGE_LONGMEMEVAL_DATA", "data/longmemeval_s_cleaned.json")
)

SYSTEM_PROMPT = (
    "You are answering a question about a user's long multi-session conversation history. "
    "When a fact or number changed over time, always report the LATEST confirmed value. "
    "Answer concisely in one short phrase or sentence. If unknown, reply UNKNOWN."
)

STOP = frozenset(
    "a an and are as at be by for from in is it of on or that the to was were with my your i".split()
)
NUM_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def flatten_sessions(item: dict) -> tuple[list[dict], list[int]]:
    """Flatten LongMemEval sessions into chat messages, returning (messages, session_end_indices)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    session_ends = []
    sessions = item["haystack_sessions"]
    dates = item.get("haystack_dates") or [""] * len(sessions)
    for idx, (sess, dt) in enumerate(zip(sessions, dates), 1):
        prefix = f"[Session {idx} | {dt}]\n" if dt else f"[Session {idx}]\n"
        for m_idx, m in enumerate(sess):
            content = m.get("content") or ""
            if m_idx == 0:
                content = prefix + content
            msgs.append({"role": m.get("role", "user"), "content": content})
        session_ends.append(len(msgs))
    return msgs, session_ends


def _norm_tokens(text: str) -> set[str]:
    low = text.lower().replace(",", "")
    toks = re.findall(r"[a-z0-9:$-]+", low)
    out = set()
    for t in toks:
        t = t.strip(".,;:!?()[]'\"")
        if not t or t in STOP:
            continue
        out.add(NUM_WORDS.get(t, t))
    return out


def grade_open_answer(reply: str, reference: str, question_id: str = "") -> bool:
    """Deterministic recall-oriented check against LongMemEval's short reference answer."""
    low_reply = reply.lower().replace(",", "")
    if question_id.endswith("_abs"):
        return any(
            cue in low_reply
            for cue in ("unknown", "not enough", "not provided", "no information", "cannot answer", "don't know")
        )
    if "unknown" in low_reply and len(low_reply) < 30:
        return False
    ref = str(reference).strip()
    # Handle parenthetical alternates like "25 minutes and 50 seconds (or 25:50)"
    variants = [ref]
    m = re.search(r"\(or\s+([^)]+)\)", ref, re.I)
    if m:
        variants.append(m.group(1).strip())
        variants.append(ref[: m.start()].strip())
    reply_toks = _norm_tokens(reply)
    for var in variants:
        v_low = var.lower().replace(",", "").strip(".")
        if v_low and v_low in low_reply:
            return True
        v_toks = _norm_tokens(var)
        if v_toks and v_toks.issubset(reply_toks):
            return True
    return False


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
                "options": {"num_ctx": num_ctx, "temperature": 0, "seed": 42, "num_predict": 96},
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


def run_arm(
    arm: str,
    items: list[dict],
    *,
    model: str,
    ollama_url: str,
    budget: int,
    num_ctx: int,
):
    results = []
    total_pt = 0
    total_gt = 0
    peak_pt = 0
    total_wall = 0.0
    total_ov_ms = 0.0

    for item in items:
        msgs, session_ends = flatten_sessions(item)
        q_text = f"[Question date: {item.get('question_date', '')}]\n{item['question']}"
        t_ov = time.perf_counter()

        if arm in ("frontier_vm", "paged_rag", "paged_dated", "coldpage"):
            vm = ContextVirtualMemory(
                epoch_trigger=int(budget * 0.80),
                working_target=int(budget * 0.30),
                hard_limit=budget,
                epoch_budget=int(budget * 0.28),
                recall_budget=min(2400, int(budget * 0.38)),
                keep_recent=4,
                epistemic=(arm == "frontier_vm"),
                supersession_hint=(arm in ("paged_dated", "coldpage")),
                max_recall_pages=5,
                min_recall_score=1.8,
            )
            for end in session_ends:
                vm.assemble(msgs[:end])
            asm = vm.assemble(msgs + [{"role": "user", "content": q_text}])
            active = asm.messages
        elif arm == "naive_rag":
            recall_toks = min(2400, int(budget * 0.38))
            win = sliding_window_messages(msgs, budget - recall_toks - 180)
            live_count = len(win) - 1
            evicted_end = max(1, len(msgs) - live_count)
            store = ColdPageStore()
            for idx in range(1, evicted_end):
                c = msgs[idx].get("content") or ""
                store.add(
                    Page(
                        page_id=f"r{idx:04d}",
                        turn_index=idx,
                        role=msgs[idx].get("role", "user"),
                        content=c,
                        compact_view=c[:900],
                        entities=extract_entities(c),
                        terms=tokenize_bm25(c),
                        tokens=estimate_tokens(c),
                    )
                )
            hits = store.retrieve(
                q_text, exclude_turns=set(), max_pages=5, max_tokens=recall_toks, min_score=1.8
            )
            q_msg = {"role": "user", "content": q_text}
            if hits:
                chunks = [f"[turn {p.turn_index}]\n{p.content[:900]}" for p, _ in hits]
                q_msg["content"] = "[RETRIEVED EXCERPTS]\n" + "\n---\n".join(chunks) + "\n[END]\n\n" + q_text
            active = win + [q_msg]
        elif arm == "sliding":
            active = sliding_window_messages(msgs, budget - 180) + [{"role": "user", "content": q_text}]
        elif arm == "full":
            # Whole history, unbounded: only meaningful for models whose window holds ~115k-token chats.
            active = msgs + [{"role": "user", "content": q_text}]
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
        passed = grade_open_answer(reply, item["answer"], item["question_id"])

        total_pt += pt
        total_gt += gt
        peak_pt = max(peak_pt, pt)
        total_wall += wall_s
        results.append(
            {
                "question_id": item["question_id"],
                "question": item["question"],
                "answer": item["answer"],
                "passed": passed,
                "prompt_tokens": pt,
                "generated_tokens": gt,
                "wall_seconds": round(wall_s, 2),
                "overhead_ms": round(ov_ms, 1),
                "prompt_seconds": round((resp.get("prompt_eval_duration") or 0) / 1e9, 2),
                "reply": reply,
            }
        )
        print(
            f"  [{arm:11s}] {item['question_id']} pass={str(passed):5s} pt={pt:5d} wall={wall_s:4.1f}s "
            f"| ans={str(item['answer'])[:28]!r} | got={reply[:45]!r}",
            flush=True,
        )

    correct = sum(1 for r in results if r["passed"])
    total_tokens = total_pt + total_gt
    return {
        "arm": arm,
        "correct": correct,
        "total": len(results),
        "accuracy": round(correct / max(1, len(results)), 4),
        "peak_prompt_tokens": peak_pt,
        "total_tokens": total_tokens,
        "tokens_per_correct": round(total_tokens / correct, 1) if correct else None,
        "total_wall_seconds": round(total_wall, 2),
        "total_overhead_ms": round(total_ov_ms, 1),
        "total_prompt_seconds": round(sum(r["prompt_seconds"] for r in results), 2),
        "questions": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--question-type", default="knowledge-update")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument(
        "--offset", type=int, default=0,
        help="start index within the strided sample; offset 1, 2 gives held-out sets disjoint from offset 0",
    )
    ap.add_argument(
        "--step", type=int, default=None,
        help="override stride (default: len(filtered)//limit); pass --offset 60 --step 1 for the remaining 18 tail items",
    )
    ap.add_argument(
        "--heldout-all",
        action="store_true",
        help="run all 58 held-out knowledge-update items (everything outside the 20-item offset-0 dev split)",
    )
    ap.add_argument("--arms", nargs="+", default=["coldpage", "naive_rag", "sliding"])
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    raw = json.loads(args.data.read_text())
    filtered = [x for x in raw if x["question_type"] == args.question_type]
    if args.heldout_all:
        dev_ids = {x["question_id"] for x in filtered[0::3][:20]}
        items = [x for x in filtered if x["question_id"] not in dev_ids]
    else:
        step = args.step if args.step is not None else max(1, len(filtered) // max(1, args.limit))
        items = filtered[args.offset :: step][: args.limit]
    print(
        f"LongMemEval ({args.question_type}): {len(items)}/{len(filtered)} items (~115k tokens each), model={args.model}",
        flush=True,
    )

    report = (
        json.loads(args.out.read_text())
        if args.out and args.out.exists()
        else {
            "dataset": "xiaowu0162/longmemeval-cleaned",
            "question_type": args.question_type,
            "model": args.model,
            "sample_size": len(items),
            "offset": args.offset,
            "budget": args.budget,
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
            arm, items, model=args.model, ollama_url=args.ollama_url, budget=args.budget, num_ctx=args.num_ctx
        )
        report["arms"][arm] = res
        print(
            f"{arm:12s} | score={res['correct']:2d}/{res['total']} ({res['accuracy']*100:5.1f}%) "
            f"| peak={res['peak_prompt_tokens']:5d} | total_toks={res['total_tokens']:7d} "
            f"| wall={res['total_wall_seconds']:5.1f}s | ov={res['total_overhead_ms']:.0f}ms",
            flush=True,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(args.out)


if __name__ == "__main__":
    main()
