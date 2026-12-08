"""Coldpage Context Virtual Memory (CVM) for local models.

Maintains a bounded, KV-cache-friendly 3-zone working window across arbitrarily long
general conversations without extra LLM calls:

  Zone 1 (Pinned Prefix):  System prompt + immutable append-only Epistemic State Epochs
  Zone 2 (Working RAM):    Recent verbatim turns since the last epoch boundary
  Zone 3 (Ephemeral Tail): Automatic sub-ms page-in from the Cold Page Store + current query
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from .focus import terms as focus_terms
from .session import (
    DEFAULT_BYTES_PER_TOKEN,
    REASONING_KEYS,
    _message_text_size,
    _compact_tool_output,
    _excerpt,
    _extract_tool_target,
    content_to_text,
    estimate_request_tokens,
    estimate_tokens,
)

# --- Linguistic & epistemic patterns (domain-agnostic, deterministic, zero-LLM) ---

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
ENTITY_RE = re.compile(
    r"`[^`]{2,64}`"  # backticked identifiers/codes
    r"|\"[^\"]{2,48}\""  # quoted values
    r"|\b[A-Z][A-Z0-9_]{2,}\b"  # ALL_CAPS codes/constants (e.g. LEDGER_V2_FINAL, UTC)
    r"|\b[A-Za-z_][a-z0-9_]*_[A-Za-z0-9_]+\b"  # snake_case identifiers
    r"|\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+\b"  # CamelCase identifiers
    r"|\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b"  # Multi-word proper names (e.g. Project Aurora)
    r"|\b[A-Z][a-z]{2,}\b"  # Capitalized single proper nouns
    r"|\b\d+(?:[.,:/-]\d+)*(?:%|ms|s|kb|mb|gb|tb|k|m|b|usd|eur)?\b"  # Concrete numbers/dates/units
)

TENTATIVE_RE = re.compile(
    r"\b(maybe|might|perhaps|possibly|hypothetically|undecided|tentatively|brainstorm(?:ing)?|"
    r"what if|could consider|not sure|tbd|to be decided|wonder if|potentially|draft idea)\b",
    re.I,
)

RULED_OUT_RE = re.compile(
    r"\b(ruled out|rule out|do not use|don't use|never use|must not|cannot use|can't use|"
    r"won't use|will not use|dropped|rejected|vetoed|avoid using|no longer using|stopped using|"
    r"decided against|scrapped|deprecated|failed because|doesn't work|did not work)\b",
    re.I,
)

REVISION_RE = re.compile(
    r"\b(actually|instead|changed|change to|updated|update to|now\b|moved to|switched to|"
    r"replaced|override|no longer|correction|scratch that|forget|revised|rather than|"
    r"renamed to|reassigned to|superseded)\b|->",
    re.I,
)

CONSTRAINT_RE = re.compile(
    r"\b(must|never use|do not|don't|require[ds]?|strictly|budget|deadline|policy|constraint|"
    r"at most|at least|no more than|maximum|minimum|rate limit|retention)\b",
    re.I,
)

DECISION_RE = re.compile(
    r"\b(use|using|chose|chosen|decided|set to|assigned|owner|steward|room|location|host|"
    r"port|database|model|tag|version|branch|schedule|pickup|meeting|price|cost|target|"
    r"codename|name is|will be|is now|are now|runs on|deployed|stored in|located at|agreed)\b"
    r"|[:=]\s*\S+",
    re.I,
)

OPEN_RE = re.compile(
    r"\b(todo|to-do|next step|still need to|pending|open question|need to verify|"
    r"later we need|follow up|blocker|remaining)\b",
    re.I,
)

SPEAKER_PREFIX_RE = re.compile(r"^[A-Z][a-z]{1,20}:\s+")
SESSION_TAG_RE = re.compile(r"^\[Session\s+\d+[^\]]*\]$")

KNOWN_KV_KEYS = frozenset(
    "owner steward database db host port model tag version branch budget deadline limit "
    "location venue room pickup schedule time date city retention lead contact policy "
    "constraint format auth codename status priority price cost endpoint url path".split()
)

KV_KEY_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:(?:the|our|my|new|updated|current)\s+)?"
    r"([A-Za-z][A-Za-z0-9 _'-]{1,42}?)\s*(?::|=|\bis\s+now\b|\bis\b|\bare\s+now\b|\bare\b|\bwill\s+be\b)\s+(.+)$",
    re.I,
)

INSTEAD_OF_RE = re.compile(
    r"\b(?:instead of|rather than|replacing|not)\s+[`'\"]?([A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+)?)[`'\"]?",
    re.I,
)

FROM_TO_RE = re.compile(
    r"\bfrom\s+[`'\"]?([A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+)?)[`'\"]?\s+to\s+[`'\"]?([A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+)?)[`'\"]?",
    re.I,
)

FILLER_RE = re.compile(
    r"^(?:ok(?:ay)?|thanks|thank you|got it|sounds good|sure|great|nice|cool|understood|yes|no|yep|nope|done|ready)[.!]*$",
    re.I,
)
ACK_PREFIX_RE = re.compile(
    r"^(?:noted|recorded|logged|updated|understood|got it|saved|confirmed|switched|sure|okay)\b",
    re.I,
)

STOP = frozenset(
    "a an and are as at be been being by can could did do does for from had has have how "
    "i if in into is it its just let may me my no nor not of on or our out over really "
    "she should so some such than that the their them then there these they this those "
    "through to too under up us very was we were what when where which while who why will "
    "with would you your".split()
)


REVISION_NOISE = frozenset(
    "actual actually chang changed confirm confirmed instead move moved new now old "
    "rather replac replaced revis revised switch switched updat updated".split()
)

def extract_entities(text: str) -> frozenset[str]:
    found = set()
    for m in ENTITY_RE.finditer(text):
        raw = m.group(0)
        cleaned = raw.strip("`\"'.,;:()[]{}")
        if not cleaned or cleaned.lower() in STOP:
            continue
        if len(cleaned) == 1 and not cleaned.isdigit():
            continue
        # A single Title-Case word at the start of a sentence (e.g. "Confirmed", "Here", "Also")
        # is ordinary English capitalization, not a proper-noun entity.
        if (
            m.start() == 0
            and " " not in cleaned
            and "_" not in cleaned
            and not any(ch.isdigit() for ch in cleaned)
            and cleaned[0].isupper()
            and cleaned[1:].islower()
        ):
            continue
        found.add(cleaned.lower())
    return frozenset(found)


META_BRACKET_RE = re.compile(r"^\[(?:Session|Question date)[^\]]*\]\s*", re.M)


def _strip_meta(text: str) -> str:
    return META_BRACKET_RE.sub("", text)


def tokenize_bm25(text: str) -> Counter[str]:
    clean = _strip_meta(text)
    counts: Counter[str] = Counter()
    for term in focus_terms(clean):
        if term not in STOP and len(term) > 1:
            counts[term] += 1
    # Also preserve exact raw identifiers/numbers for crisp matching
    for ent in extract_entities(clean):
        counts[ent] += 1
    return counts


def _clean_sentence(sent: str) -> str:
    return " ".join(sent.strip().split())


def _is_tool_like(msg: dict, prev_msg: dict | None) -> bool:
    if msg.get("role") == "tool":
        return True
    if msg.get("role") == "user" and prev_msg and prev_msg.get("role") == "assistant":
        prev_text = content_to_text(prev_msg.get("content")).strip()
        if prev_text.startswith("{") and '"action"' in prev_text:
            return True
    return False


@dataclass
class Page:
    page_id: str
    turn_index: int
    role: str
    content: str
    compact_view: str
    entities: frozenset[str]
    terms: Counter[str]
    tokens: int
    is_tool: bool = False
    kind: str = ""
    target: str = ""
    superseded_note: str | None = None


@dataclass
class Commitment:
    cid: str
    kind: str  # DECISION | CONSTRAINT | RULED_OUT | OPEN
    text: str
    key_norm: str
    entities: frozenset[str]
    terms: frozenset[str]
    source_turn: int
    epoch: int
    active: bool = True
    superseded_by: str | None = None


@dataclass
class EpochCommit:
    epoch_id: int
    start_turn: int
    end_turn: int
    rendered: str
    tokens: int


@dataclass
class VMAssembly:
    messages: list[dict]
    raw_tokens: int
    active_tokens: int
    zone1_tokens: int
    zone2_tokens: int
    zone3_tokens: int
    epoch_committed: bool
    major_compaction: bool
    recalled_pages: list[str]
    active_commitments: int
    superseded_commitments: int
    cold_pages_total: int


class ColdPageStore:
    """In-memory append-only archive with BM25 + entity + supersession-aware page-in."""

    def __init__(self) -> None:
        self.pages: list[Page] = []
        self._by_id: dict[str, Page] = {}
        self._df: Counter[str] = Counter()
        self._total_len = 0

    def add(self, page: Page) -> None:
        self.pages.append(page)
        self._by_id[page.page_id] = page
        for term in page.terms:
            self._df[term] += 1
        self._total_len += sum(page.terms.values())

    def get(self, page_id: str) -> Page | None:
        return self._by_id.get(page_id)

    def mark_superseded(self, old_tokens: frozenset[str], new_statement: str, before_turn: int) -> None:
        """Annotate older cold pages that mention an explicitly superseded value."""
        if not old_tokens:
            return
        for page in self.pages:
            if page.turn_index >= before_turn:
                continue
            if page.entities & old_tokens or (set(page.terms) & old_tokens):
                page.superseded_note = new_statement

    def retrieve(
        self,
        query: str,
        *,
        exclude_turns: set[int],
        max_pages: int = 3,
        max_tokens: int = 1600,
        min_score: float = 2.4,
        bytes_per_token: float = DEFAULT_BYTES_PER_TOKEN,
    ) -> list[tuple[Page, float]]:
        """Sub-millisecond BM25 + entity recall over evicted cold pages."""
        if not self.pages or not query.strip():
            return []
        q_terms = tokenize_bm25(query)
        if not q_terms:
            return []
        q_entities = extract_entities(_strip_meta(query))
        n_docs = len(self.pages)
        avgdl = max(1.0, self._total_len / n_docs)
        k1, b = 1.2, 0.75

        scored: list[tuple[float, Page]] = []
        for page in self.pages:
            if page.turn_index in exclude_turns:
                continue
            dl = max(1, sum(page.terms.values()))
            overlap_terms = set(q_terms) & set(page.terms)
            if not overlap_terms:
                continue
            overlap_entities = q_entities & page.entities
            # Require either an entity/identifier match or >= 2 overlapping content terms
            # so generic follow-ups ("what do you think?") don't trigger noisy page-ins.
            if not overlap_entities and len(overlap_terms) < 2:
                continue

            bm25 = 0.0
            for t in overlap_terms:
                df = self._df[t]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf = page.terms[t]
                bm25 += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))

            # Strong entity boost + gentle recency tie-break; penalize superseded pages slightly
            entity_boost = 2.2 * len(overlap_entities)
            recency = 0.15 * (page.turn_index / max(1, n_docs))
            score = bm25 + entity_boost + recency
            if page.superseded_note:
                score *= 0.85
            if score >= min_score:
                scored.append((score, page))

        scored.sort(key=lambda item: (-item[0], -item[1].turn_index))
        picked: list[tuple[Page, float]] = []
        used_tokens = 0
        for score, page in scored:
            if len(picked) >= max_pages:
                break
            snippet = self.render_page(
                page, budget_tokens=max(48, max_tokens - used_tokens), bytes_per_token=bytes_per_token
            )
            toks = estimate_tokens(snippet, bytes_per_token)
            if used_tokens + toks > max_tokens and picked:
                continue
            if used_tokens + toks <= max_tokens:
                picked.append((page, score))
                used_tokens += toks
        if picked:
            # Always present recalled pages in chronological order (oldest -> newest)
            # so later updates appear closer to the question and override earlier statements.
            picked.sort(key=lambda item: item[0].turn_index)
        return picked

    def render_page(
        self,
        page: Page,
        *,
        budget_tokens: int = 600,
        bytes_per_token: float = DEFAULT_BYTES_PER_TOKEN,
    ) -> str:
        budget_bytes = max(140, int(budget_tokens * bytes_per_token))
        header = f"[{page.page_id} | turn {page.turn_index} ({page.role})"
        if page.target:
            header += f" | {page.kind} {page.target}"
        header += "]"
        note = f"\n[SUPERSEDED NOTE: later update -> {page.superseded_note}]" if page.superseded_note else ""
        body_budget = max(80, budget_bytes - len((header + note).encode("utf-8")) - 16)
        body = page.content if len(page.content.encode("utf-8")) <= body_budget else page.compact_view
        body = _excerpt(body, body_budget)
        return f"{header}{note}\n{body}"


class EpistemicState:
    """Domain-agnostic typed commitment store with automatic contradiction/supersession resolution."""

    def __init__(self) -> None:
        self.commitments: list[Commitment] = []
        self._seq = 0

    def active_commitments(self) -> list[Commitment]:
        return [c for c in self.commitments if c.active]

    def superseded_count(self) -> int:
        return sum(1 for c in self.commitments if not c.active)

    def _strip_speaker(self, sent: str) -> str:
        """Strip dialogue speaker labels like 'Maria: ...' unless the prefix is a config key."""
        m = SPEAKER_PREFIX_RE.match(sent)
        if m:
            head = m.group(0).split(":", 1)[0].strip().lower()
            if head not in KNOWN_KV_KEYS:
                return sent[m.end() :].strip()
        return sent

    def _classify_sentence(self, sent: str, role: str) -> str | None:
        if len(sent) < 8 or len(sent) > 260:
            return None
        if SESSION_TAG_RE.match(sent) or FILLER_RE.match(sent):
            return None
        body = self._strip_speaker(sent)
        if len(body) < 8 or FILLER_RE.match(body):
            return None
        # Pure questions are not decisions (unless explicit OPEN marker)
        if body.endswith("?"):
            return "OPEN" if OPEN_RE.search(body) else None
        # Tentative/speculative statements NEVER enter confirmed state or overwrite decisions
        if TENTATIVE_RE.search(body):
            return None
        if RULED_OUT_RE.search(body):
            return "RULED_OUT"
        if OPEN_RE.search(body):
            return "OPEN"
        if CONSTRAINT_RE.search(body):
            return "CONSTRAINT"
        if self._extract_key_norm(body) or DECISION_RE.search(body):
            # User turns carry higher authority; for assistant turns require concrete entity or key:value
            if role == "user" or self._extract_key_norm(body) or extract_entities(body):
                return "DECISION"
        return None

    def _extract_key_norm(self, sent: str) -> str:
        body = self._strip_speaker(sent)
        m = KV_KEY_RE.match(body)
        if not m:
            return ""
        raw_key = m.group(1).strip().lower()
        key_terms = [t for t in re.findall(r"[a-z0-9_]+", raw_key) if t not in STOP]
        if not key_terms:
            return ""
        # Single-word keys must be recognizable attribute/config keys (not arbitrary pronouns/names)
        if len(key_terms) == 1 and key_terms[0] not in KNOWN_KV_KEYS and "_" not in key_terms[0]:
            return ""
        return " ".join(key_terms[:4])

    def _superseded_targets(self, sent: str) -> set[str]:
        targets = set()
        for m in INSTEAD_OF_RE.finditer(sent):
            targets.add(m.group(1).strip().lower())
        for m in FROM_TO_RE.finditer(sent):
            targets.add(m.group(1).strip().lower())
        return targets

    def _matches_supersession(
        self,
        earlier: Commitment,
        new_kind: str,
        new_text: str,
        new_key: str,
        new_entities: frozenset[str],
        new_terms: frozenset[str],
        explicit_old: set[str],
        has_revision_cue: bool,
    ) -> bool:
        if not earlier.active:
            return False
        # Exact duplicate text is handled separately
        if earlier.text.lower() == new_text.lower():
            return False

        # 1. Explicit "instead of X" / "from X to Y" matching earlier text/entity
        earlier_low = earlier.text.lower()
        for old_tok in explicit_old:
            if len(old_tok) >= 2 and re.search(r"\b" + re.escape(old_tok) + r"\b", earlier_low):
                return True

        # 2. Same normalized Key in "Key: Value" / "Key is Value"
        if new_key and earlier.key_norm and new_key == earlier.key_norm:
            if earlier.kind in ("DECISION", "CONSTRAINT") and new_kind in ("DECISION", "CONSTRAINT"):
                return True

        # 3. RULED_OUT referencing an earlier DECISION's concrete entity or >= 2 salient terms
        if new_kind == "RULED_OUT" and earlier.kind == "DECISION":
            shared_ent = earlier.entities & new_entities
            shared_ent_words = {w for ent in shared_ent for w in focus_terms(ent)}
            non_entity_shared = (earlier.terms & new_terms) - shared_ent_words
            if shared_ent and (non_entity_shared or len(shared_ent) >= 2):
                return True

        # 4. Revision-cued update ("actually", "now", "changed", "switched", "moved", etc.)
        if has_revision_cue and earlier.kind in ("DECISION", "CONSTRAINT") and new_kind in ("DECISION", "CONSTRAINT"):
            shared_ent = earlier.entities & new_entities
            shared_ent_words = {w for ent in shared_ent for w in focus_terms(ent)}
            non_entity_shared = (earlier.terms & new_terms) - shared_ent_words - REVISION_NOISE
            # Must share a substantive attribute/property term BEYOND the shared entity and revision words!
            if (shared_ent and len(non_entity_shared) >= 1) or len(non_entity_shared) >= 3:
                return True
            # Owner's property pattern: "Juniper's room ..."
            owner_attr = re.search(
                r"\b([A-Z][\w-]*(?:\s+[A-Z][\w-]*)*)['’]s\s+([a-z][\w-]*(?:\s+[a-z][\w-]*){0,2})\b",
                new_text,
            )
            if owner_attr:
                owner, attr = owner_attr.group(1).lower(), owner_attr.group(2).lower()
                if owner in earlier_low and attr in earlier_low:
                    return True

        return False

    def ingest_turn(
        self,
        text: str,
        *,
        role: str,
        turn_index: int,
        epoch: int,
        cold_store: ColdPageStore | None = None,
    ) -> tuple[list[Commitment], list[tuple[Commitment, Commitment]]]:
        """Extract typed commitments from a turn; returns (added, [(old, new) revisions])."""
        added: list[Commitment] = []
        revisions: list[tuple[Commitment, Commitment]] = []

        # Long pasted documents, briefings, or reference dumps belong in the Cold Page Store
        # for on-demand Zone 3 auto page-in, not flooding the tiny Zone 1 commitment ledger.
        raw_sents = [_clean_sentence(s) for s in SENTENCE_SPLIT_RE.split(text.strip()) if _clean_sentence(s)]
        if len(text.encode("utf-8")) > 1000 or len(raw_sents) > 6:
            return added, revisions

        # Skip assistant acknowledgments that merely echo the user's immediately preceding turn.
        if role == "assistant" and raw_sents and ACK_PREFIX_RE.match(raw_sents[0]):
            return added, revisions

        for sent in raw_sents:
            kind = self._classify_sentence(sent, role)
            if not kind:
                continue
            if any(c.active and c.text.lower() == sent.lower() for c in self.commitments):
                continue

            new_key = self._extract_key_norm(sent)
            new_entities = extract_entities(sent)
            new_terms = frozenset(t for t in focus_terms(sent) if t not in STOP and len(t) > 1)
            explicit_old = self._superseded_targets(sent)
            has_revision_cue = bool(REVISION_RE.search(sent)) or bool(explicit_old)

            self._seq += 1
            cid = f"c{self._seq:03d}"
            item = Commitment(
                cid=cid,
                kind=kind,
                text=sent,
                key_norm=new_key,
                entities=new_entities,
                terms=new_terms,
                source_turn=turn_index,
                epoch=epoch,
            )

            for earlier in self.commitments:
                # An assistant reply must never supersede the user turn it is acknowledging.
                if role == "assistant" and earlier.source_turn >= turn_index - 1:
                    continue
                if self._matches_supersession(
                    earlier,
                    kind,
                    sent,
                    new_key,
                    new_entities,
                    new_terms,
                    explicit_old,
                    has_revision_cue,
                ):
                    earlier.active = False
                    earlier.superseded_by = cid
                    revisions.append((earlier, item))
                    if cold_store is not None:
                        # Only annotate cold pages when an explicit old value was named
                        # or an entity specific to the superseded commitment changed.
                        old_tokens = frozenset(explicit_old)
                        if not old_tokens:
                            old_tokens = frozenset(
                                e for e in (earlier.entities - new_entities) if len(e) >= 4
                            )
                        if old_tokens:
                            cold_store.mark_superseded(old_tokens, sent, before_turn=turn_index)

            self.commitments.append(item)
            added.append(item)

        return added, revisions


class ContextVirtualMemory:
    """KV-cache-friendly 3-zone virtual memory manager for small local models."""

    def __init__(
        self,
        *,
        epoch_trigger: int = 8500,
        working_target: int = 3800,
        hard_limit: int = 12000,
        epoch_budget: int = 2400,
        recall_budget: int = 1600,
        keep_recent: int = 4,
        tool_compact_bytes: int = 900,
        max_recall_pages: int = 3,
        min_recall_score: float = 2.4,
        measure=None,
        bytes_per_token: float = DEFAULT_BYTES_PER_TOKEN,
        epistemic: bool = False,
        supersession_hint: bool = True,
        sticky_recall: bool = False,
        freeze_zone2: bool = False,
        zone2_thinking: str = "last",
    ) -> None:
        # Default (epistemic=False): stable-prefix paging + Zone 3 chronological recall only;
        # Zone 1 is the untouched system prompt, so its KV cache survives epoch commits.
        # epistemic=True adds append-only EpistemicState epochs/snapshots to Zone 1 (useful for
        # long tool-calling agent loops).
        self.epistemic = epistemic
        self.supersession_hint = supersession_hint
        # sticky_recall=True keeps each user turn exactly as it was sent (recall block included) for
        # as long as it stays in Zone 2, so consecutive prompts only grow at the tail between epochs.
        # Hybrid recurrent models (Gated DeltaNet / Mamba layers) can only reuse a cached prefix up to
        # a saved checkpoint, so a prompt that changes mid-way forces Zone 2 to be re-processed.
        # Off by default: on plain-attention models the rewrite costs little and recall stays leaner.
        self.sticky_recall = sticky_recall
        # freeze_zone2=True prevents retroactive in-place tool output compaction inside Zone 2 so
        # already-sent messages stay byte-identical (100% KV prefix cache reuse) until evicted at an
        # epoch boundary.
        self.freeze_zone2 = freeze_zone2
        # zone2_thinking: "last" strips reasoning from all but the newest Zone 2 message (default);
        # "drop" strips it everywhere so a message never changes after it is first sent;
        # "keep" keeps all reasoning.
        if zone2_thinking not in ("last", "drop", "keep"):
            raise ValueError("zone2_thinking must be 'last', 'drop' or 'keep'")
        self.zone2_thinking = zone2_thinking
        self.epoch_trigger = epoch_trigger
        self.working_target = working_target
        self.hard_limit = hard_limit
        self.epoch_budget = epoch_budget
        self.recall_budget = recall_budget
        self.keep_recent = max(2, keep_recent)
        self.tool_compact_bytes = max(240, tool_compact_bytes)
        self.max_recall_pages = max(0, max_recall_pages)
        self.min_recall_score = min_recall_score
        self.measure = measure
        self.bytes_per_token = bytes_per_token

        self.cold = ColdPageStore()
        self.state = EpistemicState()
        self.epochs: list[EpochCommit] = []
        self.snapshot_block: str = ""

        # Incremental tracking for stateless HTTP clients (e.g. Ollama proxy)
        self._raw_hashes: list[str] = []
        self._working_start: int = 0
        self._lead_end: int = 0
        self._page_seq: int = 0
        self._epoch_seq: int = 0
        # turn index -> (user content as sent with its recall block, recalled turn indices)
        self._sticky: dict[int, tuple[str, frozenset[int]]] = {}

    def reset(self) -> None:
        self.cold = ColdPageStore()
        self.state = EpistemicState()
        self.epochs = []
        self.snapshot_block = ""
        self._raw_hashes = []
        self._working_start = 0
        self._lead_end = 0
        self._page_seq = 0
        self._epoch_seq = 0
        self._sticky = {}

    def _msg_hash(self, msg: dict) -> str:
        raw = json.dumps(
            {
                "role": msg.get("role", ""),
                "content": msg.get("content", ""),
                "tool_calls": msg.get("tool_calls"),
                "tool_call_id": msg.get("tool_call_id"),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.blake2s(raw, digest_size=8).hexdigest()

    def _tokens(self, messages: list[dict], tools=None) -> int:
        return estimate_request_tokens(
            messages, tools=tools, measure=self.measure, bytes_per_token=self.bytes_per_token
        )

    def calibrate(self, messages: list[dict], tools, provider_prompt_tokens: int) -> None:
        if self.measure is not None or provider_prompt_tokens <= 0:
            return
        # Measure the same bytes the estimator counts, so a field it misses (one the server still
        # renders into the prompt) lowers bytes_per_token and raises later estimates to match.
        total_bytes = sum(len(_message_text_size(m).encode("utf-8")) for m in messages)
        if tools:
            total_bytes += len(json.dumps(tools, ensure_ascii=False).encode("utf-8"))
        if total_bytes > 500:
            observed = max(1.0, min(6.0, total_bytes / provider_prompt_tokens))
            self.bytes_per_token = 0.5 * self.bytes_per_token + 0.5 * observed

    def _archive_turn(self, turn_index: int, msg: dict, prev_msg: dict | None) -> Page:
        self._page_seq += 1
        pid = f"p{self._page_seq:04d}"
        role = msg.get("role", "user")
        content = content_to_text(msg.get("content"))
        is_tool = _is_tool_like(msg, prev_msg)
        kind, target = _extract_tool_target(msg, prev_msg) if is_tool else ("", "")
        if is_tool and len(content.encode("utf-8")) > self.tool_compact_bytes:
            compact_view = _compact_tool_output(
                content, kind, target, pid, max_bytes=self.tool_compact_bytes
            )
        else:
            compact_view = _excerpt(content, self.tool_compact_bytes)
        page = Page(
            page_id=pid,
            turn_index=turn_index,
            role=role,
            content=content,
            compact_view=compact_view,
            entities=extract_entities(content),
            terms=tokenize_bm25(content),
            tokens=estimate_tokens(content, self.bytes_per_token),
            is_tool=is_tool,
            kind=kind,
            target=target,
        )
        self.cold.add(page)
        return page

    def _render_epoch_commit(
        self,
        epoch_id: int,
        start_turn: int,
        end_turn: int,
        added: list[Commitment],
        revisions: list[tuple[Commitment, Commitment]],
        pages: list[Page],
    ) -> EpochCommit:
        lines = [f"[EPOCH {epoch_id} | turns {start_turn}-{end_turn} committed]"]
        revised_ids = {new.cid for _, new in revisions}
        if revisions:
            for old, new in revisions[-6:]:
                lines.append(f"REVISED ({new.kind}): {new.text} [supersedes: {old.text}]")
        fresh_decisions = [
            c for c in added if c.active and c.cid not in revised_ids and c.kind in ("DECISION", "CONSTRAINT")
        ]
        if fresh_decisions:
            for c in fresh_decisions[-8:]:
                lines.append(f"{c.kind}: {c.text}")
        ruled_out = [c for c in added if c.active and c.kind == "RULED_OUT"]
        if ruled_out:
            for c in ruled_out[-4:]:
                lines.append(f"RULED_OUT: {c.text}")
        open_items = [c for c in added if c.active and c.kind == "OPEN"]
        if open_items:
            for c in open_items[-4:]:
                lines.append(f"OPEN: {c.text}")
        # Add concise cold-store topic/file directory for these evicted pages
        if pages:
            top_entities: Counter[str] = Counter()
            for p in pages:
                for ent in p.entities:
                    if len(ent) >= 3:
                        top_entities[ent] += 1
            topics = ", ".join(t for t, _ in top_entities.most_common(10))
            pids = f"{pages[0].page_id}-{pages[-1].page_id}" if len(pages) > 1 else pages[0].page_id
            lines.append(f"Archived pages {pids} ({len(pages)} turns)" + (f"; topics: {topics}" if topics else ""))

        rendered = _excerpt("\n".join(lines), 1600)
        return EpochCommit(
            epoch_id=epoch_id,
            start_turn=start_turn,
            end_turn=end_turn,
            rendered=rendered,
            tokens=estimate_tokens(rendered, self.bytes_per_token),
        )

    def _major_compact_epochs(self) -> None:
        """Merge accumulated epochs into one clean, contradiction-free state snapshot."""
        active = self.state.active_commitments()
        lines = [
            f"[COLDPAGE STATE SNAPSHOT | {len(self.cold.pages)} archived turns | authoritative current state]"
        ]
        by_kind = {"DECISION": [], "CONSTRAINT": [], "RULED_OUT": [], "OPEN": []}
        for c in active:
            by_kind.setdefault(c.kind, []).append(c.text)
        for kind, label in (
            ("DECISION", "Current decisions & facts"),
            ("CONSTRAINT", "Active constraints"),
            ("RULED_OUT", "Ruled out / do not repeat"),
            ("OPEN", "Open items"),
        ):
            items = by_kind.get(kind) or []
            if items:
                lines.append(f"{label}:")
                for text in items[-12:]:
                    lines.append(f"- {text}")
        max_bytes = max(800, int(self.epoch_budget * 0.75 * self.bytes_per_token))
        self.snapshot_block = _excerpt("\n".join(lines), max_bytes)
        self.epochs = []

    def _build_zone1(self, system_msgs: list[dict]) -> list[dict]:
        """Zone 1: System prompt + immutable pinned state snapshot/epochs (KV-cache friendly)."""
        zone1 = copy.deepcopy(system_msgs)
        state_blocks = []
        if self.snapshot_block:
            state_blocks.append(self.snapshot_block)
        for ep in self.epochs:
            state_blocks.append(ep.rendered)
        if state_blocks:
            state_text = (
                "MEMORY STATE (authoritative summary of earlier conversation; "
                "REVISED entries supersede earlier ones):\n\n"
                + "\n\n".join(state_blocks)
            )
            if zone1:
                z1_raw = zone1[-1].get("content")
                if isinstance(z1_raw, list):
                    zone1[-1]["content"] = list(z1_raw) + [{"type": "text", "text": "\n\n" + state_text}]
                else:
                    zone1[-1]["content"] = (z1_raw or "") + "\n\n" + state_text
            else:
                zone1.append({"role": "system", "content": state_text})
        return zone1

    def _sanitize_working(self, raw_messages: list[dict], start: int, end: int) -> list[dict]:
        """Build Zone 2 working turns, stripping stale thinking and bounding huge older tool dumps."""
        working = []
        for idx in range(start, end):
            msg = copy.deepcopy(raw_messages[idx])
            if self.zone2_thinking == "drop" or (self.zone2_thinking == "last" and idx < end - 1):
                for key in REASONING_KEYS:
                    msg.pop(key, None)
            if idx in self._sticky and msg.get("role") == "user":
                msg["content"] = self._sticky[idx][0]
            prev = raw_messages[idx - 1] if idx > 0 else None
            # Keep last 2 turns completely verbatim; compress giant tool payloads older than that
            # unless freeze_zone2 is enabled (which preserves byte-exact KV prefixes until epoch commit).
            if not self.freeze_zone2 and idx < end - 2 and _is_tool_like(msg, prev):
                raw_c = msg.get("content")
                if isinstance(raw_c, str) and len(raw_c.encode("utf-8")) > self.tool_compact_bytes * 2:
                    kind, target = _extract_tool_target(msg, prev)
                    msg["content"] = _compact_tool_output(
                        raw_c, kind, target, f"t{idx}", max_bytes=self.tool_compact_bytes
                    )
            working.append(msg)
        return working

    def _render_recalled_page(
        self, page: Page, budget_tokens: int, override_note: str | None = None
    ) -> str:
        base = self.cold.render_page(
            page, budget_tokens=budget_tokens, bytes_per_token=self.bytes_per_token
        )
        if override_note and "[SUPERSEDED NOTE:" not in base:
            lines = base.splitlines()
            if lines:
                lines.insert(
                    1,
                    f"[SUPERSEDED NOTE: {override_note}; keep earlier turn only for history/comparisons]",
                )
                base = "\n".join(lines)
        return base

    def assemble(self, messages: list[dict], tools=None) -> VMAssembly:
        """Ingest current full chat history and assemble the 3-zone bounded prompt."""
        raw_tokens = self._tokens(messages, tools)

        # Detect prefix match vs conversation rewind/reset
        hashes = [self._msg_hash(m) for m in messages]
        if self._raw_hashes and (
            len(hashes) < len(self._raw_hashes) or hashes[: len(self._raw_hashes)] != self._raw_hashes
        ):
            self.reset()

        lead_end = 0
        while lead_end < len(messages) and messages[lead_end].get("role") == "system":
            lead_end += 1
        if not self._raw_hashes:
            self._lead_end = lead_end
            self._working_start = lead_end

        self._raw_hashes = hashes
        system_msgs = messages[:lead_end]

        # Separate current query (final message if user) from working history
        has_tail_query = len(messages) > lead_end and messages[-1].get("role") == "user"
        working_end = len(messages) - 1 if has_tail_query else len(messages)
        current_query_msg = copy.deepcopy(messages[-1]) if has_tail_query else None

        epoch_committed = False
        major_compaction = False

        # Check if Zone 1 + Zone 2 + current query exceeds epoch_trigger
        zone1 = self._build_zone1(system_msgs)
        zone2 = self._sanitize_working(messages, self._working_start, working_end)
        tail = [current_query_msg] if current_query_msg is not None else []
        provisional_tokens = self._tokens(zone1 + zone2 + tail, tools)

        if provisional_tokens > self.epoch_trigger and working_end > self._working_start:
            # Close an epoch covering oldest turns in Zone 2 until Zone 2 + current query fits
            # <= working_target. Prefer preserving keep_recent messages, but if large turns still
            # exceed working_target (which would cause every-turn epoch thrashing and KV prefix
            # busting), allow evicting all older Zone 2 turns since the current turn stays verbatim.
            max_evict_end = max(self._working_start, working_end - self.keep_recent)
            hard_evict_end = working_end if self.freeze_zone2 else max(self._working_start, working_end - 2)
            evict_end = self._working_start
            rem_tokens = self._tokens(zone2 + tail)
            for cap in (max_evict_end, hard_evict_end):
                while evict_end < cap and rem_tokens > self.working_target:
                    next_end = evict_end + 1
                    # Never split an assistant tool call from its tool replies
                    while next_end < working_end and _is_tool_like(messages[next_end], messages[next_end - 1]):
                        next_end += 1
                    if next_end > working_end:
                        break
                    evict_end = next_end
                    rem_zone2 = self._sanitize_working(messages, evict_end, working_end)
                    rem_tokens = self._tokens(rem_zone2 + tail)
                if rem_tokens <= self.working_target:
                    break

            effective_cap = hard_evict_end if evict_end > max_evict_end else max_evict_end
            if evict_end < effective_cap and messages[evict_end].get("role") == "assistant":
                # Prefer landing Zone 2 on a user boundary so templates stay alternating.
                candidate_end = evict_end + 1
                while candidate_end < working_end and _is_tool_like(
                    messages[candidate_end], messages[candidate_end - 1]
                ):
                    candidate_end += 1
                if candidate_end <= effective_cap:
                    evict_end = candidate_end

            # Strict OpenAI/Ollama invariant: Zone 2 must NEVER start with an orphaned role="tool" message.
            if evict_end < working_end and messages[evict_end].get("role") == "tool":
                while evict_end < working_end and messages[evict_end].get("role") == "tool":
                    evict_end += 1
                if evict_end >= working_end:
                    # Step back before the assistant message that issued those tool_calls.
                    evict_end = max(self._working_start, working_end - self.keep_recent)
                    while evict_end > self._working_start and messages[evict_end].get("role") == "tool":
                        evict_end -= 1
                    if evict_end > self._working_start and messages[evict_end - 1].get("tool_calls"):
                        evict_end -= 1

            if evict_end > self._working_start:
                self._epoch_seq += 1
                ep_id = self._epoch_seq
                evicted_pages: list[Page] = []
                all_added: list[Commitment] = []
                all_revisions: list[tuple[Commitment, Commitment]] = []

                for idx in range(self._working_start, evict_end):
                    prev = messages[idx - 1] if idx > 0 else None
                    page = self._archive_turn(idx, messages[idx], prev)
                    evicted_pages.append(page)
                    if self.epistemic and not page.is_tool:
                        added, revs = self.state.ingest_turn(
                            page.content,
                            role=page.role,
                            turn_index=idx,
                            epoch=ep_id,
                            cold_store=self.cold,
                        )
                        all_added.extend(added)
                        all_revisions.extend(revs)

                if self.epistemic:
                    commit = self._render_epoch_commit(
                        ep_id, self._working_start, evict_end - 1, all_added, all_revisions, evicted_pages
                    )
                    self.epochs.append(commit)
                self._working_start = evict_end
                epoch_committed = True

                # Major compaction only when accumulated epoch commits exceed epoch_budget
                epoch_tokens = sum(e.tokens for e in self.epochs) + estimate_tokens(
                    self.snapshot_block, self.bytes_per_token
                )
                if epoch_tokens > self.epoch_budget:
                    self._major_compact_epochs()
                    major_compaction = True

                zone1 = self._build_zone1(system_msgs)
                zone2 = self._sanitize_working(messages, self._working_start, working_end)

        # Zone 3: Automatic page-fault retrieval from Cold Page Store right before current query
        recalled_ids: list[str] = []
        zone3: list[dict] = []
        if current_query_msg is not None:
            query_text = content_to_text(current_query_msg.get("content"))
            query_idx = len(messages) - 1
            for idx in [i for i in self._sticky if i < self._working_start or i >= query_idx]:
                del self._sticky[idx]
            live_turns = set(range(self._working_start, len(messages)))
            # Pages already shown by a sticky recall block still in Zone 2 need not be recalled again.
            for _, shown in self._sticky.values():
                live_turns |= shown
            # Reserve recall budget within remaining hard_limit headroom
            base_tokens = self._tokens(zone1 + zone2 + [current_query_msg], tools)
            avail_recall = min(self.recall_budget, max(0, self.hard_limit - base_tokens - 64))
            if self.cold.pages and self.max_recall_pages > 0 and avail_recall >= 64:
                bm25_hits = self.cold.retrieve(
                    query_text,
                    exclude_turns=live_turns,
                    max_pages=self.max_recall_pages,
                    max_tokens=avail_recall,
                    min_score=self.min_recall_score,
                    bytes_per_token=self.bytes_per_token,
                )
                picked_pages = [p for p, _ in bm25_hits]
                if picked_pages:
                    recalled_blocks = []
                    per_page = max(64, avail_recall // len(picked_pages))
                    for page in picked_pages:
                        recalled_ids.append(page.page_id)
                        block = self._render_recalled_page(page, per_page)
                        recalled_blocks.append(block)
                    if self.supersession_hint:
                        recall_header = (
                            "[AUTO-RECALLED FROM EARLIER IN CONVERSATION — chronological order, "
                            "oldest to newest; for current state, later turns supersede earlier ones; "
                            "keep earlier turns for history or comparisons]\n"
                        )
                    else:
                        recall_header = (
                            "[AUTO-RECALLED FROM EARLIER IN CONVERSATION — chronological order, "
                            "oldest to newest]\n"
                        )
                    recall_prefix = (
                        recall_header
                        + "\n---\n".join(recalled_blocks)
                        + "\n[END AUTO-RECALLED CONTEXT]\n\n"
                    )
                    orig_q = current_query_msg.get("content")
                    if isinstance(orig_q, list):
                        current_query_msg["content"] = [{"type": "text", "text": recall_prefix}] + list(orig_q)
                    else:
                        current_query_msg["content"] = recall_prefix + query_text
                    if self.sticky_recall:
                        self._sticky[query_idx] = (
                            current_query_msg["content"],
                            frozenset(p.turn_index for p in picked_pages),
                        )
            zone3 = [current_query_msg]

        # Templates/servers (e.g. Splash) reject prompts with no user turn. In a long tool loop the
        # only user message is the task prompt, which an epoch may evict; re-pin it ahead of Zone 2.
        if not any(m.get("role") == "user" for m in zone2 + zone3):
            for idx in range(self._working_start - 1, lead_end - 1, -1):
                if messages[idx].get("role") == "user":
                    pinned = copy.deepcopy(messages[idx])
                    for key in REASONING_KEYS:
                        pinned.pop(key, None)
                    zone2 = [pinned] + zone2
                    break

        assembled = zone1 + zone2 + zone3

        # Hard safety bound: trim oversized Zone 2 tool outputs if a single turn pushed over hard_limit
        if self._tokens(assembled, tools) > self.hard_limit and zone2:
            for i in range(len(zone2) - 1, -1, -1):
                if self._tokens(zone1 + zone2 + zone3, tools) <= self.hard_limit:
                    break
                raw_z2 = zone2[i].get("content")
                if isinstance(raw_z2, str) and len(raw_z2.encode("utf-8")) > self.tool_compact_bytes:
                    zone2[i]["content"] = _excerpt(raw_z2, self.tool_compact_bytes)
            assembled = zone1 + zone2 + zone3

        z1_toks = self._tokens(zone1, tools)
        z2_toks = self._tokens(zone2)
        z3_toks = self._tokens(zone3)
        active_toks = self._tokens(assembled, tools)

        return VMAssembly(
            messages=assembled,
            raw_tokens=raw_tokens,
            active_tokens=active_toks,
            zone1_tokens=z1_toks,
            zone2_tokens=z2_toks,
            zone3_tokens=z3_toks,
            epoch_committed=epoch_committed,
            major_compaction=major_compaction,
            recalled_pages=recalled_ids,
            active_commitments=len(self.state.active_commitments()),
            superseded_commitments=self.state.superseded_count(),
            cold_pages_total=len(self.cold.pages),
        )
