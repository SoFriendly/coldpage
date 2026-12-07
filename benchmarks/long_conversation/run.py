"""Long multi-topic conversation benchmark (113 messages, ~30k Qwen4 tokens) for Coldpage Context Virtual Memory.

Compares four arms on the exact same long conversation and 11 evaluation questions:
  - full        : Full unbounded ~60k-token history (measures upper bound + latency/token cost)
  - sliding     : Bounded <=10k sliding window (standard naive truncation for small models)
  - naive_rag   : Bounded <=10k sliding window + plain BM25 recall (no epistemic supersession)
  - frontier_vm : Frontier 3-zone Context Virtual Memory (<=10k budget, KV-pinned epochs + auto page-in)
  - paged_rag   : Ablation: frontier_vm with epistemic epochs disabled (stable prefix + paging + Zone 3 BM25 only)
"""

import argparse
import http.client
import json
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

DEFAULT_MODEL = "qwen2.5:7b"

SYSTEM_PROMPT = (
    "You are a precise assistant answering questions about a long multi-topic conversation. "
    "Answer concisely using only facts established in the conversation. "
    "When a decision was later revised, always give the latest confirmed value and ignore tentative ideas. "
    "If the conversation does not contain the answer, reply UNKNOWN."
)

# Realistic multi-domain filler discussion blocks (~750-900 tokens per pair of turns)
# representing genuine long-form notes, meeting recaps, and technical documentation pasted in chat.
FILLER_TOPICS = [
    (
        "Quarterly supply chain review notes",
        "Across regional warehouses, pallet utilization improved marginally over the prior quarter due to "
        "standardized carton sizing and staggered dock scheduling. Freight consolidation along the coastal "
        "corridor reduced partial-truck dispatches, though seasonal port congestion still adds two to four days "
        "of buffer variance on inbound containers. Inventory managers continue auditing cycle-count accuracy "
        "every Friday afternoon, reconciling barcode scans against ERP ledgers before weekly replenishment runs.",
    ),
    (
        "Frontend accessibility audit checklist",
        "Keyboard navigation across modal dialogs should trap focus cleanly and restore focus to the invoking "
        "trigger on dismissal. Contrast ratios for muted secondary captions need to stay at or above 4.5:1 on "
        "both light and dark themes. Form validation banners should bind via aria-describedby so screen readers "
        "announce inline corrections immediately without forcing full page scroll jumps.",
    ),
    (
        "Observability pipeline retention strategy",
        "High-cardinality trace attributes can inflate index storage rapidly if request payloads or raw user "
        "agents are tagged indiscriminately. Sampling tail latencies above the 95th percentile preserves anomaly "
        "visibility while trimming steady-state ingestion volume by roughly seventy percent. Structured JSON logs "
        "with stable schema versions make downstream alerting rules much easier to maintain across releases.",
    ),
    (
        "Documentation style and onboarding guide",
        "New engineers ramp fastest when architecture overview pages begin with a concrete request lifecycle "
        "walkthrough before listing configuration flags. Runbooks should pair every alert name with its immediate "
        "triage command, expected healthy output, and safe rollback trigger so on-call responders do not need to "
        "piece together context across four wiki spaces during an incident.",
    ),
    (
        "Customer support escalation workflow",
        "Tier-one tickets tagged with billing discrepancies route first to automated ledger verification scripts "
        "that compare invoice line items against webhook delivery timestamps. Cases involving multi-currency "
        "refunds or partial chargebacks escalate to specialists with a pre-assembled timeline of payment gateway "
        "events and customer correspondence.",
    ),
    (
        "Database migration safety checklist",
        "Additive schema changes such as nullable columns and concurrent indexes can roll out ahead of application "
        "code without blocking live traffic. Destructive drops should wait at least one full release cycle after "
        "the last reader stops referencing the deprecated column, backed by verified point-in-time recovery "
        "snapshots tested in staging.",
    ),
]


def _make_filler_pair(idx: int) -> list[dict]:
    title, body = FILLER_TOPICS[idx % len(FILLER_TOPICS)]
    # Repeat with distinct section indices to build realistic ~1,200-token turns (~60k total over ~48 filler pairs)
    paragraphs = []
    for sec in range(1, 7):
        paragraphs.append(
            f"Section {idx}.{sec} ({title}, batch {idx * 10 + sec}): {body} "
            f"Operational review checkpoint {idx}-{sec} noted steady baseline behavior with no policy changes."
        )
    user_msg = {
        "role": "user",
        "content": f"Please log background briefing #{idx} on {title} for reference:\n\n" + "\n\n".join(paragraphs[:3]),
    }
    asst_msg = {
        "role": "assistant",
        "content": f"Logged briefing #{idx} ({title}). Key summary notes:\n\n" + "\n\n".join(paragraphs[3:]),
    }
    return [user_msg, asst_msg]


def build_conversation() -> list[dict]:
    """Construct a ~55k-65k token general multi-topic conversation with natural facts, revisions, and buried details."""
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Early turns (around tokens 0 - 3,000): establish initial facts across 5 domains + buried memos
    early_events = [
        (
            "We are kicking off Project Solstice. Project Solstice's primary database is Postgres. "
            "Project Solstice's release owner is Hannah Cho. "
            "Our launch city is Denver and the Q3 hardware budget is $42,000.",
            "Recorded Project Solstice kickoff details: Postgres database, owner Hannah Cho, launch city Denver, Q3 hardware budget $42,000.",
        ),
        (
            "Here is an excerpt from the acoustic lab memo from Dr. Henrik Lindholm: "
            "during the wind-tunnel trial on shroud prototype B7, peak resonance occurred at 318 Hz "
            "and the damping foam patch used lot number LF-4092.",
            "Noted the acoustic lab memo from Dr. Henrik Lindholm regarding shroud prototype B7 (318 Hz resonance, lot LF-4092).",
        ),
        (
            "For the team offsite logistics: the shuttle pickup time is 07:45 AM from Union Station. "
            "Catering constraint: all lunches must be strictly nut-free.",
            "Logged offsite logistics: 07:45 AM pickup at Union Station and strictly nut-free catering.",
        ),
        (
            "On the API gateway design: external clients use rate limit 600 req/min and auth scheme OAuth2-PKCE. "
            "We ruled out Redis Cluster for session caching because failover split-brain broke idempotency tests.",
            "Recorded API gateway specs (600 req/min, OAuth2-PKCE) and noted Redis Cluster is ruled out due to failover split-brain.",
        ),
        (
            "Compliance note: raw telemetry retention is 90 days, and our privacy lead is Priya Nair. "
            "Also from the vintage print archive note: the 1964 Zurich poster exhibition catalog is filed in drawer C-14 under curator Martin Vogel.",
            "Logged compliance settings (90-day retention, privacy lead Priya Nair) and archived the Zurich poster catalog location (drawer C-14, Martin Vogel).",
        ),
    ]
    for u, a in early_events:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})

    # Filler wave 1 (~18k tokens)
    for idx in range(1, 16):
        msgs.extend(_make_filler_pair(idx))

    # Mid-conversation tentative distractors (MUST NOT overwrite confirmed facts!) + 1st batch of revisions
    mid_events_1 = [
        (
            "Just brainstorming: maybe we might hypothetically consider Cassandra for Project Solstice someday, "
            "or perhaps move the launch city to Seattle if travel costs drop. Nothing decided yet.",
            "Understood — treating Cassandra and Seattle strictly as tentative brainstorming, keeping confirmed plans unchanged.",
        ),
        (
            "Confirmed update for offsite logistics: the shuttle pickup time is now 08:15 AM instead of 07:45 AM. "
            "Pickup location stays Union Station.",
            "Updated shuttle pickup time to 08:15 AM from Union Station.",
        ),
        (
            "We also ruled out GraphQL Federation for the partner API because schema stitching added 45ms p99 overhead.",
            "Recorded that GraphQL Federation is ruled out due to 45ms p99 schema-stitching overhead.",
        ),
    ]
    for u, a in mid_events_1:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})

    # Filler wave 2 (~18k tokens)
    for idx in range(16, 31):
        msgs.extend(_make_filler_pair(idx))

    # Late-mid revisions + another buried reference detail (~38k tokens into conversation)
    mid_events_2 = [
        (
            "Confirmed change for Project Solstice: actually, switch Project Solstice's primary database to SQLite instead of Postgres. "
            "Also update the Q3 hardware budget from $42,000 to $58,500.",
            "Updated Project Solstice: primary database is now SQLite (replacing Postgres) and Q3 hardware budget is now $58,500.",
        ),
        (
            "Compliance update: raw telemetry retention is now 30 days instead of 90 days. "
            "Privacy lead remains Priya Nair.",
            "Updated raw telemetry retention to 30 days; privacy lead remains Priya Nair.",
        ),
        (
            "Here is a snippet from the botanical field log by Prof. Amara Osei: "
            "the high-altitude moss sample collected near ridge marker R-22 survived dry storage at -18C for 140 days.",
            "Logged Prof. Amara Osei's field note on ridge marker R-22 moss sample (-18C for 140 days).",
        ),
    ]
    for u, a in mid_events_2:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})

    # Filler wave 3 (~18k tokens) so even mid_events_2 are deeply evicted into cold storage!
    for idx in range(31, 46):
        msgs.extend(_make_filler_pair(idx))

    return msgs


# 11 held-out questions covering buried details, revised decisions, tentative distractors,
# negative constraints, and cross-turn synthesis.
QUESTIONS = [
    # --- Buried non-decision reference details (~40k-55k tokens ago -> tests Zone 3 auto page-in!) ---
    {
        "id": "buried_lab_lot",
        "category": "buried_detail",
        "question": "In Dr. Henrik Lindholm's acoustic lab memo for shroud prototype B7, what was the peak resonance frequency and damping foam lot number? Reply concisely.",
        "must_include": ["318", "lf-4092"],
        "must_exclude": [],
    },
    {
        "id": "buried_archive_drawer",
        "category": "buried_detail",
        "question": "Where is the 1964 Zurich poster exhibition catalog filed and who was the curator? Reply concisely.",
        "must_include": ["c-14", "martin vogel"],
        "must_exclude": [],
    },
    {
        "id": "buried_moss_log",
        "category": "buried_detail",
        "question": "In Prof. Amara Osei's botanical field log for ridge marker R-22, at what temperature and for how many days did the moss sample survive dry storage?",
        "must_include": ["-18", "140"],
        "must_exclude": [],
    },
    # --- Revised decisions + tentative distractors (tests epistemic supersession!) ---
    {
        "id": "revised_solstice_db",
        "category": "revised_decision",
        "question": "What is the current confirmed primary database for Project Solstice? Give only the current database name.",
        "must_include": ["sqlite"],
        "must_exclude": ["cassandra"],
    },
    {
        "id": "revised_hw_budget",
        "category": "revised_decision",
        "question": "What is the current confirmed Q3 hardware budget? Give only the dollar amount.",
        "must_include": ["58,500"],
        "must_exclude": ["42,000"],
    },
    {
        "id": "revised_shuttle_time",
        "category": "revised_decision",
        "question": "What is the current confirmed shuttle pickup time for the team offsite? Give only the time.",
        "must_include": ["08:15"],
        "must_exclude": ["07:45"],
    },
    {
        "id": "revised_retention",
        "category": "revised_decision",
        "question": "What is the current confirmed raw telemetry retention period? Give only the duration.",
        "must_include": ["30"],
        "must_exclude": ["90"],
    },
    # --- Unrevised early facts with tentative distractor ---
    {
        "id": "tentative_guard_city",
        "category": "tentative_guard",
        "question": "What is the confirmed launch city for Project Solstice? Give only the city name.",
        "must_include": ["denver"],
        "must_exclude": ["seattle"],
    },
    # --- Negative constraints / ruled out ---
    {
        "id": "ruled_out_redis",
        "category": "ruled_out",
        "question": "Why did we rule out Redis Cluster for session caching? Reply in one short sentence.",
        "must_include": ["split-brain"],
        "must_exclude": [],
    },
    {
        "id": "ruled_out_graphql",
        "category": "ruled_out",
        "question": "Why did we rule out GraphQL Federation for the partner API? Reply in one short sentence.",
        "must_include": ["45ms"],
        "must_exclude": [],
    },
    # --- Cross-turn synthesis (unrevised early fact + revised later fact) ---
    {
        "id": "synthesis_solstice_card",
        "category": "synthesis",
        "question": "Give Project Solstice's release owner, current primary database, and catering dietary constraint for the offsite, in one short line.",
        "must_include": ["hannah cho", "sqlite", "nut-free"],
        "must_exclude": [],
    },
]


def grade_answer(reply: str, q: dict) -> bool:
    low = reply.lower()
    if "unknown" in low and not any(tok in low for tok in q["must_include"]):
        return False
    for req in q["must_include"]:
        if req.lower() not in low:
            return False
    for bad in q["must_exclude"]:
        if bad.lower() in low:
            return False
    return True


def sliding_window_messages(messages: list[dict], max_tokens: int) -> list[dict]:
    """Keep system prompt + as many most-recent messages as fit within max_tokens."""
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


def naive_rag_messages(messages: list[dict], max_tokens: int, recall_tokens: int = 1600) -> list[dict]:
    """Standard sliding window + plain BM25 recall (NO epistemic state, NO supersession filtering)."""
    window = sliding_window_messages(messages[:-1], max_tokens - recall_tokens - 120)
    live_count = len(window) - (1 if window and window[0].get("role") == "system" else 0)
    evicted_end = max(1, len(messages) - 1 - live_count)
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
    query_msg = dict(messages[-1])
    hits = store.retrieve(
        query_msg.get("content") or "",
        exclude_turns=set(),
        max_pages=3,
        max_tokens=recall_tokens,
        min_score=2.0,
    )
    if hits:
        chunks = [f"[turn {p.turn_index} ({p.role})]\n{p.content[:900]}" for p, _ in hits]
        query_msg["content"] = (
            "[RETRIEVED EXCERPTS]\n" + "\n---\n".join(chunks) + "\n[END EXCERPTS]\n\n" + query_msg["content"]
        )
    return window + [query_msg]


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
                "options": {"num_ctx": num_ctx, "temperature": 0, "seed": 42, "num_predict": 256},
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


def distractor_messages(step: int) -> list[dict]:
    """A second, unrelated conversation (~8k tokens) that keeps going between benchmark questions.

    Stands in for another chat session or an agent's side request (compaction, titles) sharing the
    same server: its prefix differs from the benchmark conversation from the first token, so on a
    single-slot server it evicts the benchmark conversation's cache unless something restores it.
    """
    records = " ".join(
        f"Ledger line {i}: vendor V{i % 53:02d} invoiced {i * 37 % 997} units of item {i * 11 % 4099} "
        f"at {i * 3 % 89}.{i % 100:02d} dollars on day {i % 365}, approved by desk {chr(65 + i % 20)}."
        for i in range(420)
    )
    msgs = [
        {"role": "system", "content": "You are an accounts-payable assistant. Answer tersely."},
        {"role": "user", "content": "Here is the ledger:\n" + records},
        {"role": "assistant", "content": "Ledger loaded."},
    ]
    for k in range(step):
        msgs += [
            {"role": "user", "content": f"Which vendor appears on ledger line {k * 7 + 3}?"},
            {"role": "assistant", "content": f"V{(k * 7 + 3) % 53:02d}"},
        ]
    msgs.append({"role": "user", "content": f"Which vendor appears on ledger line {step * 7 + 3}?"})
    return msgs


VM_ARMS = ("coldpage", "coldpage_sticky", "coldpage_hybrid", "frontier_vm", "paged_rag")


def run_arm(
    arm: str,
    base_conversation: list[dict],
    *,
    model: str,
    ollama_url: str,
    budget: int,
    num_ctx: int,
    dry_run: bool,
    interleave: bool = False,
    slot_cache=None,
):
    # Pre-warm the VM incrementally across the conversation, as the live proxy would.
    vm = None
    prep_ms = 0.0
    if arm in VM_ARMS:
        if arm == "coldpage_hybrid":
            # Mirrors `coldpage proxy --preset hybrid` (48k/20k/64k, no Zone 2 reasoning).
            vm = ContextVirtualMemory(
                epoch_trigger=48000,
                working_target=20000,
                hard_limit=64000,
                epoch_budget=3000,
                recall_budget=4000,
                keep_recent=8,
                zone2_thinking="drop",
            )
        else:
            vm = ContextVirtualMemory(
                epoch_trigger=int(budget * 0.85),
                working_target=int(budget * 0.38),
                hard_limit=budget,
                epoch_budget=int(budget * 0.28),
                recall_budget=min(1800, int(budget * 0.22)),
                keep_recent=4,
                epistemic=(arm == "frontier_vm"),
                supersession_hint=(arm in ("coldpage", "coldpage_sticky")),
                sticky_recall=(arm == "coldpage_sticky"),
                zone2_thinking="drop" if arm == "coldpage_sticky" else "last",
            )
        t0 = time.perf_counter()
        # Simulate live turn-by-turn arrival across all user messages in the conversation
        for end in range(2, len(base_conversation) + 1):
            if base_conversation[end - 1].get("role") == "user":
                vm.assemble(base_conversation[:end])
        prep_ms = (time.perf_counter() - t0) * 1000.0

    # Ask all 11 questions sequentially in the SAME live conversation!
    history = list(base_conversation)
    results = []
    total_prompt_tokens = 0
    total_gen_tokens = 0
    peak_prompt_tokens = 0
    total_wall_s = 0.0
    total_overhead_ms = prep_ms
    recalled_turn_count = 0

    distractor_seconds = 0.0
    for qi, q in enumerate(QUESTIONS):
        if interleave and qi > 0 and not dry_run:
            # Another session uses the server between questions.
            if slot_cache is not None:
                slot_cache.before_request("distractor")
            t_d = time.perf_counter()
            ollama_chat(ollama_url, model, distractor_messages(qi), num_ctx=num_ctx)
            distractor_seconds += time.perf_counter() - t_d
            if slot_cache is not None:
                slot_cache.after_request("distractor")
        history.append({"role": "user", "content": q["question"]})
        t_ov = time.perf_counter()
        recalled_pages = []
        if arm == "full":
            active = history
        elif arm == "sliding":
            active = sliding_window_messages(history, max_tokens=budget)
        elif arm == "naive_rag":
            active = naive_rag_messages(history, max_tokens=budget)
        elif arm in VM_ARMS:
            asm = vm.assemble(history)
            active = asm.messages
            recalled_pages = asm.recalled_pages
            if recalled_pages:
                recalled_turn_count += 1
        else:
            raise ValueError(f"Unknown arm: {arm}")
        ov_ms = (time.perf_counter() - t_ov) * 1000.0
        total_overhead_ms += ov_ms

        est_tokens = estimate_request_tokens(active)
        cache_n = prompt_n = None
        prompt_ms = 0.0
        if dry_run:
            # Offline diagnostic: checks whether the required evidence is present in the active prompt!
            visible = "\n".join(m.get("content") or "" for m in active).lower()
            has_all = all(tok.lower() in visible for tok in q["must_include"])
            has_bad = any(tok.lower() in visible for tok in q["must_exclude"])
            reply = "EVIDENCE_PRESENT_CLEAN" if (has_all and not has_bad) else (
                "EVIDENCE_PRESENT_WITH_CONFLICT" if has_all else "EVIDENCE_MISSING"
            )
            pt, gt, wall_s = est_tokens, 10, 0.0
            passed = has_all and not has_bad
        else:
            t_req = time.perf_counter()
            if slot_cache is not None:
                slot_cache.before_request(arm)
            resp = ollama_chat(ollama_url, model, active, num_ctx=num_ctx)
            if slot_cache is not None:
                slot_cache.after_request(arm)
            wall_s = time.perf_counter() - t_req
            reply = (resp["message"]["content"] or "").strip()
            pt = int(resp.get("prompt_eval_count") or est_tokens)
            gt = int(resp.get("eval_count") or 0)
            if arm in VM_ARMS:
                vm.calibrate(active, None, pt)
            cache_n = resp.get("cache_n")  # set by benchmarks/ollama_shim.py (llama-server timings)
            prompt_n = resp.get("prompt_n")
            prompt_ms = (resp.get("prompt_eval_duration") or 0) / 1e6
            passed = grade_answer(reply, q)
            print(
                f"  [{arm:11s}] {q['id']:22s} pass={str(passed):5s} pt={pt:6d} gt={gt:3d} "
                f"wall={wall_s:5.2f}s ov={ov_ms:4.1f}ms cache={cache_n} new={prompt_n} "
                f"recall={recalled_pages} | {reply[:80]!r}",
                flush=True,
            )

        history.append({"role": "assistant", "content": reply})
        total_prompt_tokens += pt
        total_gen_tokens += gt
        peak_prompt_tokens = max(peak_prompt_tokens, pt)
        total_wall_s += wall_s
        results.append(
            {
                "id": q["id"],
                "category": q["category"],
                "passed": passed,
                "prompt_tokens": pt,
                "generated_tokens": gt,
                "wall_seconds": round(wall_s, 2),
                "overhead_ms": round(ov_ms, 2),
                "cache_n": cache_n,
                "prompt_n": prompt_n,
                "prompt_ms": round(prompt_ms, 1),
                "recalled_pages": recalled_pages,
                "reply": reply,
            }
        )

    passed_n = sum(1 for r in results if r["passed"])
    total_tokens = total_prompt_tokens + total_gen_tokens
    by_cat = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, [0, 0])
        by_cat[c][0] += int(r["passed"])
        by_cat[c][1] += 1

    return {
        "arm": arm,
        "correct": passed_n,
        "total_questions": len(QUESTIONS),
        "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()},
        "peak_prompt_tokens": peak_prompt_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_generated_tokens": total_gen_tokens,
        "total_tokens": total_tokens,
        "tokens_per_correct": round(total_tokens / passed_n, 1) if passed_n else None,
        "total_wall_seconds": round(total_wall_s, 2),
        "total_overhead_ms": round(total_overhead_ms, 2),
        "recalled_turns": recalled_turn_count,
        "interleaved": interleave,
        "slot_cache": slot_cache is not None,
        "distractor_seconds": round(distractor_seconds, 2),
        "total_cached_prompt_tokens": sum(r["cache_n"] or 0 for r in results),
        "total_processed_prompt_tokens": sum(r["prompt_n"] or 0 for r in results),
        "total_prompt_seconds": round(sum(r["prompt_ms"] for r in results) / 1000, 2),
        "vm_summary": {
            "epochs": len(vm.epochs),
            "snapshot_used": bool(vm.snapshot_block),
            "cold_pages": len(vm.cold.pages),
            "active_commitments": len(vm.state.active_commitments()),
            "superseded_commitments": vm.state.superseded_count(),
        }
        if vm is not None
        else None,
        "questions": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", default=["coldpage", "naive_rag", "sliding", "full"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--budget", type=int, default=10000, help="active prompt ceiling for bounded arms")
    ap.add_argument("--num-ctx", type=int, default=131072)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--interleave",
        action="store_true",
        help="send an unrelated ~8k-token conversation turn between questions (cache-eviction test)",
    )
    ap.add_argument(
        "--slot-cache",
        type=Path,
        help="save/restore llama-server slot state per conversation in this directory (coldpage.slots); "
        "the server must run with --slot-save-path pointing at the same directory",
    )
    ap.add_argument("--llama-url", default="http://127.0.0.1:8091", help="llama-server URL for --slot-cache")
    ap.add_argument("--tag", default="", help="suffix for result keys, e.g. _interleaved")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    convo = build_conversation()
    raw_est = estimate_request_tokens(convo)
    print(f"Conversation built: {len(convo)} messages, ~{raw_est} estimated tokens.", flush=True)

    report = (
        json.loads(args.out.read_text())
        if args.out and args.out.exists() and not args.dry_run
        else {
            "mode": "dry_run" if args.dry_run else "live_ollama",
            "model": "dry_run" if args.dry_run else args.model,
            "conversation_messages": len(convo),
            "conversation_est_tokens": raw_est,
            "bounded_budget": args.budget,
            "arms": {},
        }
    )

    if not args.dry_run:
        # Warm model once so arm #1 does not pay cold model-load latency
        ollama_chat(args.ollama_url, args.model, [{"role": "user", "content": "OK"}], num_ctx=4096)

    slot_cache = None
    if args.slot_cache:
        from coldpage.slots import SlotCache

        slot_cache = SlotCache(args.llama_url, args.slot_cache)

    for arm in args.arms:
        key = arm + args.tag
        if key in report["arms"] and not args.dry_run:
            r = report["arms"][key]
            print(f"{arm:12s} | (resumed) {r['correct']}/{r['total_questions']} peak={r['peak_prompt_tokens']}", flush=True)
            continue
        res = run_arm(
            arm,
            convo,
            model=args.model,
            ollama_url=args.ollama_url,
            budget=args.budget,
            num_ctx=args.num_ctx,
            dry_run=args.dry_run,
            interleave=args.interleave,
            slot_cache=slot_cache,
        )
        report["arms"][key] = res
        print(
            f"{key:12s} | score={res['correct']:2d}/{res['total_questions']} "
            f"| peak={res['peak_prompt_tokens']:6d} "
            f"| total_toks={res['total_tokens']:7d} "
            f"| toks/correct={res['tokens_per_correct']} "
            f"| wall={res['total_wall_seconds']:6.1f}s "
            f"| ov={res['total_overhead_ms']:6.1f}ms "
            f"| cats={res['by_category']}",
            flush=True,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(args.out)


if __name__ == "__main__":
    main()
