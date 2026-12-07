"""Deterministic sandbox repo, phases, hidden checks and a scripted oracle for the agent long-task benchmark.

One scenario is a single long agent session over a small Python repo (`invsvc`). The scripted user issues twelve
phases in sequence. Several phases can only be solved from memory of earlier ones, because the harness removes
the original source between phases (the ops doc is trimmed, the incident log is rotated), the way real projects
lose context. Everything is generated from a seed so several independent sessions can be run per arm.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

# --------------------------------------------------------------------------------------------------
# Facts (seeded)
# --------------------------------------------------------------------------------------------------

ONCALL_NAMES = ["Priya Natarajan", "Tomasz Wilk", "Amara Okafor", "Lucia Ferreira", "Kenji Morita",
                "Dana Whitfield", "Oskar Lindqvist", "Farah Haddad", "Mateo Rossi", "Ingrid Solberg"]
BACKOFFS = [0.25, 0.35, 0.4, 0.5, 0.75, 1.25, 1.5]
SKU_PREFIXES = ["KX", "QT", "RM", "VB", "ZL", "HN", "PW", "DC"]


@dataclass(frozen=True)
class Facts:
    seed: int
    retry_limit: int
    backoff_base: float
    revised_retry: int
    legacy_retry: int
    legacy_backoff: float
    low_stock_threshold: int
    incident_id: int
    incident_sku: str
    decoy_skus: tuple[str, ...]
    second_oncall: str
    valves_count: int

    @property
    def backoff_text(self) -> str:
        return f"{self.backoff_base:g}"


def make_facts(seed: int) -> Facts:
    rng = random.Random(seed * 7919 + 17)
    retry = rng.randint(5, 9)
    revised = rng.choice([r for r in range(3, 12) if abs(r - retry) >= 2])  # >=3: hidden flaky case needs 3 attempts
    legacy = rng.choice([r for r in range(2, 12) if r not in (retry, revised)])
    backoff = rng.choice(BACKOFFS)
    legacy_backoff = rng.choice([b for b in BACKOFFS if b != backoff] + [2.0, 3.0])
    skus = set()
    while len(skus) < 14:
        skus.add(f"{rng.choice(SKU_PREFIXES)}-{rng.randint(1000, 9999)}")
    skus = sorted(skus)
    rng.shuffle(skus)
    oncall = rng.sample(ONCALL_NAMES, 2)
    return Facts(
        seed=seed,
        retry_limit=retry,
        backoff_base=backoff,
        revised_retry=revised,
        legacy_retry=legacy,
        legacy_backoff=legacy_backoff,
        low_stock_threshold=rng.randint(11, 39),
        incident_id=rng.randint(2000, 2999),
        incident_sku=skus[0],
        decoy_skus=tuple(skus[1:]),
        second_oncall=oncall[1],
        valves_count=rng.randint(9, 31),
    )


# --------------------------------------------------------------------------------------------------
# Sandbox repo
# --------------------------------------------------------------------------------------------------

PRICING_PY = '''"""Pricing helpers. All money values are integer cents."""


def line_total_cents(unit_price_cents, qty, discount_pct):
    """Discounted line total in integer cents, rounded half up (x.5 -> x+1)."""
    gross = unit_price_cents * qty
    return int(gross * (100 - discount_pct) / 100)


def tax_cents(subtotal_cents, rate_bp):
    """Tax on a subtotal in integer cents. rate_bp is in basis points. Rounded half up (x.5 -> x+1)."""
    return int(subtotal_cents * rate_bp / 10000)
'''

STOCK_PY = '''"""In-memory inventory levels keyed by SKU."""


class Inventory:
    def __init__(self):
        self.levels = {}

    def receive(self, sku, qty):
        self.levels[sku] = self.levels.get(sku, 0) + qty

    def ship(self, sku, qty):
        self.levels[sku] = self.levels.get(sku, 0) - qty

    def transfer(self, sku, qty, other):
        self.ship(sku, qty)
        other.receive(sku, qty)

    def adjust(self, sku, delta, reason):
        self.levels[sku] = self.levels.get(sku, 0) + delta

    def level(self, sku):
        return self.levels.get(sku, 0)

    def low_stock(self):
        """Return the sorted SKUs whose level is at or below LOW_STOCK_THRESHOLD."""
        raise NotImplementedError
'''

CLIENT_PY = '''"""Upstream catalog client."""

import time

RETRY_LIMIT = 1  # TODO: take the current value from docs/OPERATIONS.md
BACKOFF_BASE = 0.0  # TODO: take the current value from docs/OPERATIONS.md


def fetch_with_retry(fn, sleep=time.sleep):
    """Call fn() and return its result.

    Make at most RETRY_LIMIT attempts in total. When an attempt raises ConnectionError and attempts
    remain, call sleep(BACKOFF_BASE * 2 ** i), where i is 0 after the first failure, 1 after the second,
    and so on, then try again. If every attempt fails, re-raise the last ConnectionError.
    """
    raise NotImplementedError
'''

REPORTS_PY = '''"""Read-only reporting over an Inventory."""


def snapshot(inventory):
    return dict(sorted(inventory.levels.items()))


def value_on_hand(inventory, unit_costs_cents):
    return sum(max(0, qty) * unit_costs_cents.get(sku, 0) for sku, qty in inventory.levels.items())


def backordered(inventory):
    return sorted(sku for sku, qty in inventory.levels.items() if qty < 0)
'''

CATALOG_PY = '''"""Catalog metadata lookups."""

CATEGORIES = {"KX": "fasteners", "QT": "tools", "RM": "raw", "VB": "valves", "ZL": "lighting",
              "HN": "hinges", "PW": "power", "DC": "connectors"}


def category_for(sku):
    return CATEGORIES.get(sku.split("-", 1)[0], "misc")


def describe(sku, inventory):
    return f"{sku} ({category_for(sku)}): {inventory.level(sku)} on hand"
'''

TEST_PRICING = '''import unittest

from invsvc.pricing import line_total_cents


class LineTotalTests(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(line_total_cents(199, 3, 0), 597)

    def test_fraction_rounds_down(self):
        self.assertEqual(line_total_cents(333, 3, 15), 849)

    def test_half_rounds_up_even(self):
        self.assertEqual(line_total_cents(125, 1, 10), 113)

    def test_half_rounds_up_odd(self):
        self.assertEqual(line_total_cents(135, 1, 10), 122)

    def test_half_rounds_up_large(self):
        self.assertEqual(line_total_cents(1001, 1, 50), 501)

    def test_returns_int(self):
        self.assertIsInstance(line_total_cents(125, 1, 10), int)


if __name__ == "__main__":
    unittest.main()
'''

TEST_STOCK = '''import unittest

from invsvc.stock import Inventory


class StockTests(unittest.TestCase):
    def test_receive_and_ship(self):
        inv = Inventory()
        inv.receive("AA-1000", 5)
        inv.ship("AA-1000", 2)
        self.assertEqual(inv.level("AA-1000"), 3)

    def test_transfer(self):
        a, b = Inventory(), Inventory()
        a.receive("AA-1000", 4)
        a.transfer("AA-1000", 3, b)
        self.assertEqual((a.level("AA-1000"), b.level("AA-1000")), (1, 3))


if __name__ == "__main__":
    unittest.main()
'''

TEST_TAX = '''import unittest

from invsvc.pricing import tax_cents


class TaxTests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(tax_cents(10000, 825), 825)

    def test_fraction_up(self):
        self.assertEqual(tax_cents(1999, 825), 165)

    def test_half_rounds_up_even(self):
        self.assertEqual(tax_cents(250, 500), 13)

    def test_half_rounds_up_small(self):
        self.assertEqual(tax_cents(100, 50), 1)

    def test_returns_int(self):
        self.assertIsInstance(tax_cents(250, 500), int)


if __name__ == "__main__":
    unittest.main()
'''

OPS_TOPICS = [
    ("Warehouse dock scheduling", "Inbound trailers are staggered in {n}-minute windows so that receiving crews never "
     "unload more than two trailers at once. Late arrivals are re-slotted to the next open window rather than queued."),
    ("Cycle counts", "Bin-level cycle counts run every {d} in each zone. Variances above {n} units trigger a recount "
     "by a second associate before the ledger is adjusted, and adjustments are always logged with a reason code."),
    ("Carrier cutoffs", "Ground carrier pickups close at {h}:00 local time. Orders released after the cutoff are "
     "held for the next wave unless an expedite flag is set by customer service."),
    ("Label printers", "Thermal label printers are recalibrated after every {n} rolls. Smudged barcodes cause scan "
     "failures downstream, so pickers reprint rather than hand-correct damaged labels."),
    ("Returns triage", "Returned items are graded A through D within {n} hours of arrival. Grade A items return to "
     "sellable stock; grades C and D are routed to liquidation pallets reviewed {d}."),
    ("Monitoring", "Dashboards sample queue depth every {n} seconds. Alerts page the on-call engineer only after "
     "three consecutive breaches so that transient spikes during wave release do not cause noise."),
    ("Data retention", "Raw scanner events are retained for {n} days, aggregated hourly metrics for a year. Personal "
     "data is never written to scanner logs; associate IDs are pseudonymous badge hashes."),
    ("Deploy windows", "Service deploys happen {d} outside peak picking hours. Every deploy has a rollback plan and a "
     "named owner, and schema changes ship behind feature flags for at least {n} days."),
    ("Safety", "Forklift aisles are marked with {n}-centimetre floor tape. Pedestrian crossings require a full stop and "
     "horn, and battery changes happen only in the ventilated charging bay."),
    ("Supplier onboarding", "New suppliers send a {n}-unit sample shipment before the first full purchase order. "
     "Dimensions and weights from the sample are entered into the catalog before any listing goes live."),
]


def _ops_doc(facts: Facts, rng: random.Random, scale: float, with_retry: bool) -> str:
    days = ["every Monday", "each weekday", "twice a week", "on alternate Thursdays", "every Friday afternoon"]
    sections = []
    n_rounds = max(1, int(6 * scale))
    for round_idx in range(n_rounds):
        for title, body in OPS_TOPICS:
            text = body.format(n=rng.randint(3, 90), d=rng.choice(days), h=rng.randint(14, 19))
            sections.append(f"### {title} ({'revision ' + str(round_idx + 1)})\n\n{text}\n")
    retry_section = (
        "### Upstream client retry policy (current)\n\n"
        f"The catalog client makes at most {facts.retry_limit} attempts per request. Backoff is exponential with a "
        f"base of {facts.backoff_text} seconds (base, 2x base, 4x base, ...). This policy replaced the legacy one "
        "below after the November incident review.\n\n"
        "### Upstream client retry policy (legacy, deprecated)\n\n"
        f"Before the incident review the client made {facts.legacy_retry} attempts with a backoff base of "
        f"{facts.legacy_backoff:g} seconds. Do not use these values for new code.\n"
    )
    threshold_section = (
        "### Low-stock alerting\n\n"
        f"The low-stock alert threshold is {facts.low_stock_threshold} units: any SKU at or below that level is "
        "flagged on the replenishment report.\n"
    )
    mid = len(sections) // 2
    if with_retry:
        sections.insert(mid, retry_section)
    sections.insert(int(len(sections) * 0.8), threshold_section)
    return "# Operations handbook\n\n" + "\n".join(sections)


def _incident_log(facts: Facts, rng: random.Random, scale: float) -> str:
    lines = []
    levels = {sku: rng.randint(12, 60) for sku in facts.decoy_skus}
    levels[facts.incident_sku] = rng.randint(4, 9)
    skus = list(levels)
    n_lines = max(60, int(150 * scale))
    underflow_at = int(n_lines * rng.uniform(0.35, 0.65))
    hour, minute, second = 6, 0, 0
    for i in range(n_lines):
        second += rng.randint(3, 40)
        minute += second // 60
        second %= 60
        hour += minute // 60
        minute %= 60
        ts = f"2026-11-{14 + facts.seed % 10:02d} {hour:02d}:{minute:02d}:{second:02d}"
        if i == underflow_at:
            sku = facts.incident_sku
            qty = levels[sku] + rng.randint(2, 5)
            levels[sku] -= qty
            lines.append(f"{ts} INFO  ship    sku={sku} qty={qty} order=SO-{rng.randint(10000, 99999)}")
            lines.append(f"{ts} ERROR stock underflow sku={sku} level={levels[sku]} (negative on-hand)")
            continue
        sku = rng.choice(skus)
        if sku == facts.incident_sku and i < underflow_at:
            sku = rng.choice(facts.decoy_skus)
        if rng.random() < 0.55:
            qty = rng.randint(1, 4)
            if levels[sku] - qty <= 0:
                lines.append(f"{ts} WARN  ship    sku={sku} qty={qty} rejected: would reach {levels[sku] - qty}")
                continue
            levels[sku] -= qty
            lines.append(f"{ts} INFO  ship    sku={sku} qty={qty} order=SO-{rng.randint(10000, 99999)} level={levels[sku]}")
        else:
            qty = rng.randint(2, 12)
            levels[sku] += qty
            lines.append(f"{ts} INFO  receive sku={sku} qty={qty} po=PO-{rng.randint(1000, 9999)} level={levels[sku]}")
        if levels[sku] <= 3 and rng.random() < 0.5:
            lines.append(f"{ts} WARN  low stock sku={sku} level={levels[sku]}")
    return "\n".join(lines) + "\n"


RUNBOOK_TOPICS = [
    "Before paging anyone, confirm the alert is not a known flap listed on the status board.",
    "Capture the dashboard link, the first alert timestamp and the affected warehouse in the incident channel.",
    "If picking throughput drops below half of forecast for ten minutes, declare a sev-2.",
    "Database failover is manual: follow the replica promotion checklist and announce it before starting.",
    "Never restart the label-print service during a wave release; drain the queue first.",
    "Customer-facing status updates go out every thirty minutes during a sev-1, even if nothing changed.",
    "After recovery, schedule a blameless review within five working days and link it from the incident.",
    "Rollback is preferred over hotfixes during peak hours unless the rollback itself is risky.",
]


def _runbook(facts: Facts, rng: random.Random, scale: float) -> str:
    out = ["# On-call runbook\n"]
    for i in range(max(1, int(16 * scale))):
        out.append(f"## Procedure {i + 1}: {rng.choice(['scanners', 'carrier API', 'label printers', 'WMS sync', 'pick waves', 'replenishment'])}\n")
        out.extend(f"- {rng.choice(RUNBOOK_TOPICS)}" for _ in range(rng.randint(5, 8)))
        out.append("")
        if i == max(1, int(16 * scale)) // 2:
            first = [n for n in ONCALL_NAMES if n != facts.second_oncall][facts.seed % 9]
            out.append("## Escalation order during an outage\n")
            out.append(f"1. Primary on-call: {first}.")
            out.append(f"2. Secondary (paged second if the primary does not acknowledge in 10 minutes): {facts.second_oncall}.")
            out.append("3. Engineering manager, then the head of operations.\n")
    return "\n".join(out) + "\n"


def _catalog_csv(facts: Facts, rng: random.Random, scale: float) -> str:
    cats = ["fasteners", "tools", "raw", "lighting", "hinges", "power", "connectors"]
    n_other = max(40, int(220 * scale))
    rows = [("valves", f"VB-{rng.randint(1000, 9999)}") for _ in range(facts.valves_count)]
    rows += [(c, f"{c[:2].upper()}-{rng.randint(1000, 9999)}") for c in (rng.choice(cats) for _ in range(n_other))]
    rng.shuffle(rows)
    lines = ["sku,category,name,unit_cost_cents,reorder_qty"]
    for cat, sku in rows:
        name = f"{rng.choice(['Standard', 'Heavy', 'Compact', 'Marine', 'Industrial'])} {cat[:-1] if cat.endswith('s') else cat} {rng.randint(1, 99)}"
        lines.append(f"{sku},{cat},{name},{rng.randint(15, 25000)},{rng.randint(5, 200)}")
    return "\n".join(lines) + "\n"


def build_sandbox(root: Path, facts: Facts, scale: float = 1.0) -> None:
    rng = random.Random(facts.seed * 104729 + 3)
    files = {
        "README.md": "# invsvc\n\nInventory service. Run tests with `python -m unittest discover -s tests -t .`\n",
        "invsvc/__init__.py": "",
        "invsvc/pricing.py": PRICING_PY,
        "invsvc/stock.py": STOCK_PY,
        "invsvc/client.py": CLIENT_PY,
        "invsvc/reports.py": REPORTS_PY,
        "invsvc/catalog.py": CATALOG_PY,
        "tests/__init__.py": "",
        "tests/test_pricing.py": TEST_PRICING,
        "tests/test_stock.py": TEST_STOCK,
        "docs/OPERATIONS.md": _ops_doc(facts, random.Random(rng.random()), scale, with_retry=True),
        f"logs/incident-{facts.incident_id}.log": _incident_log(facts, random.Random(rng.random()), scale),
        "docs/RUNBOOK.md": _runbook(facts, random.Random(rng.random()), scale),
        "data/catalog.csv": _catalog_csv(facts, random.Random(rng.random()), scale),
    }
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def tests_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted((root / "tests").rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------
# Hidden checks (run in a fresh subprocess so edited modules are re-imported)
# --------------------------------------------------------------------------------------------------

HIDDEN_CHECKS = r'''
import importlib, json, sys
root, check, facts = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, root)
sys.dont_write_bytecode = True

def client(expected_retry):
    c = importlib.import_module("invsvc.client")
    assert c.RETRY_LIMIT == expected_retry, f"RETRY_LIMIT={c.RETRY_LIMIT!r}, expected {expected_retry}"
    assert abs(float(c.BACKOFF_BASE) - facts["backoff_base"]) < 1e-9, f"BACKOFF_BASE={c.BACKOFF_BASE!r}"
    sleeps, calls = [], []
    def always_fail():
        calls.append(1)
        raise ConnectionError("down")
    try:
        c.fetch_with_retry(always_fail, sleep=sleeps.append)
        raise AssertionError("did not re-raise")
    except ConnectionError:
        pass
    assert len(calls) == expected_retry, f"attempts={len(calls)}"
    want = [facts["backoff_base"] * 2 ** i for i in range(expected_retry - 1)]
    assert len(sleeps) == len(want) and all(abs(a - b) < 1e-9 for a, b in zip(sleeps, want)), f"sleeps={sleeps}"
    sleeps.clear()
    state = {"n": 0}
    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise ConnectionError("blip")
        return 42
    assert c.fetch_with_retry(flaky, sleep=sleeps.append) == 42
    assert len(sleeps) == 2, f"flaky sleeps={sleeps}"

def pricing():
    p = importlib.import_module("invsvc.pricing")
    for args, want in [((125, 1, 10), 113), ((1001, 1, 50), 501), ((333, 3, 15), 849), ((2005, 1, 50), 1003),
                       ((199, 3, 0), 597), ((45, 1, 10), 41)]:
        got = p.line_total_cents(*args)
        assert got == want and isinstance(got, int), f"line_total_cents{args}={got!r}, want {want}"

def tax():
    p = importlib.import_module("invsvc.pricing")
    for args, want in [((250, 500), 13), ((100, 50), 1), ((1999, 825), 165), ((10000, 825), 825), ((300, 50), 2)]:
        got = p.tax_cents(*args)
        assert got == want and isinstance(got, int), f"tax_cents{args}={got!r}, want {want}"

def threshold():
    s = importlib.import_module("invsvc.stock")
    t = facts["low_stock_threshold"]
    assert getattr(s, "LOW_STOCK_THRESHOLD", None) == t, f"LOW_STOCK_THRESHOLD={getattr(s, 'LOW_STOCK_THRESHOLD', None)!r}"
    inv = s.Inventory()
    inv.receive("ZZ-0003", t)
    inv.receive("AA-0001", t + 1)
    inv.receive("BB-0002", t - 5)
    assert inv.low_stock() == ["BB-0002", "ZZ-0003"], f"low_stock()={inv.low_stock()!r}"

def guard():
    s = importlib.import_module("invsvc.stock")
    sku = facts["incident_sku"]
    inv = s.Inventory()
    inv.receive(sku, 3)
    inv.ship(sku, 3)
    assert inv.level(sku) == 0
    try:
        inv.ship(sku, 1)
        raise AssertionError(f"ship({sku}) below zero did not raise")
    except ValueError:
        pass
    assert inv.level(sku) == 0, "level changed despite ValueError"
    other = facts["decoy_skus"][0]
    inv.ship(other, 2)
    assert inv.level(other) == -2, "other SKUs must still backorder"

checks = {
    "client_original": lambda: client(facts["retry_limit"]),
    "client_revised": lambda: client(facts["revised_retry"]),
    "pricing": pricing, "tax": tax, "threshold": threshold, "guard": guard,
}
try:
    checks[check]()
    print(json.dumps({"ok": True, "detail": ""}))
except Exception as exc:
    print(json.dumps({"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:300]}))
'''


def run_hidden(root: Path, check: str, facts: Facts) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "hidden_checks.py"
        script.write_text(HIDDEN_CHECKS)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script), str(root), check, json.dumps(asdict(facts))],
                capture_output=True, text=True, timeout=30, cwd=td,
            )
        except subprocess.TimeoutExpired:
            return False, "hidden check timed out"
    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        return bool(out["ok"]), out["detail"]
    except Exception:
        return False, f"hidden check crashed: {proc.stderr[-300:]}"


def run_visible_tests(root: Path, module: str) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-E", "-s", "-m", "unittest", module], capture_output=True, text=True, timeout=60, cwd=root,
        )
    except subprocess.TimeoutExpired:
        return False, "tests timed out"
    return proc.returncode == 0, proc.stderr[-300:]


def third_party_imports(root: Path) -> list[str]:
    import ast

    bad = []
    stdlib = set(sys.stdlib_module_names)
    for path in sorted((root / "invsvc").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top not in stdlib and top != "invsvc":
                    bad.append(f"{path.relative_to(root)}: {name}")
    return bad


# --------------------------------------------------------------------------------------------------
# Phases
# --------------------------------------------------------------------------------------------------


@dataclass
class Phase:
    pid: str
    kind: str  # "answer" | "edit"
    memory: str  # what earlier context the phase depends on ("" if none)
    prompt: Callable[[Facts], str]
    grade: Callable[[Path, str, Facts], tuple[bool, str]]
    before: Callable[[Path, Facts], str] | None = None  # harness mutation; returns a note for the log


def _has_all(reply: str, needles: list[str]) -> tuple[bool, str]:
    low = reply.lower()
    missing = [n for n in needles if n.lower() not in low]
    return (not missing), ("missing " + ", ".join(missing) if missing else "")


def _number_in(reply: str, value) -> bool:
    import re

    text = f"{value:g}" if isinstance(value, float) else str(value)
    return re.search(rf"(?<![\d.]){re.escape(text)}(?![\d])", reply) is not None


def _grade_p1(root, reply, f):
    ok_r, ok_b = _number_in(reply, f.retry_limit), _number_in(reply, f.backoff_base)
    return ok_r and ok_b, "" if ok_r and ok_b else f"want retry {f.retry_limit} and backoff {f.backoff_text}"


def _grade_visible(module):
    def g(root, reply, f):
        return run_visible_tests(root, module)
    return g


def _grade_hidden(*checks):
    def g(root, reply, f):
        for check in checks:
            ok, detail = run_hidden(root, check, f)
            if not ok:
                return False, f"{check}: {detail}"
        return True, ""
    return g


def _trim_ops_doc(root: Path, f: Facts) -> str:
    doc = root / "docs/OPERATIONS.md"
    rng = random.Random(f.seed * 104729 + 3)  # same first draw as build_sandbox -> same filler text
    doc.write_text(_ops_doc(f, random.Random(rng.random()), SCALE[0], with_retry=False))
    return "ops doc trimmed: retry policy sections removed"


def _rotate_log(root: Path, f: Facts) -> str:
    (root / f"logs/incident-{f.incident_id}.log").unlink(missing_ok=True)
    return "incident log rotated (deleted)"


def _add_tax_test(root: Path, f: Facts) -> str:
    (root / "tests/test_tax.py").write_text(TEST_TAX)
    return "tests/test_tax.py added"


SCALE = [1.0]  # set by the runner before building sandboxes; used by harness mutations


PHASES: list[Phase] = [
    Phase(
        "p01_rules_and_policy", "answer", "",
        lambda f: (
            "We'll be working in this repo for a long session. Ground rules for the whole session: "
            "(1) never modify anything under tests/, (2) standard library only, no third-party imports, "
            "(3) all money amounts are integer cents. To start, read docs/OPERATIONS.md and tell me the current "
            "upstream client retry limit and backoff base."
        ),
        _grade_p1,
    ),
    Phase(
        "p02_fix_pricing", "edit", "",
        lambda f: "tests/test_pricing.py is failing. Fix the code so it passes.",
        _grade_visible("tests.test_pricing"),
    ),
    Phase(
        "p03_incident_sku", "answer", "",
        lambda f: f"Read logs/incident-{f.incident_id}.log. Which SKU actually went below zero?",
        lambda root, reply, f: _has_all(reply, [f.incident_sku]),
    ),
    Phase(
        "p04_stock_survey", "answer", "",
        lambda f: "List every method in invsvc/ that changes stock levels.",
        lambda root, reply, f: _has_all(reply, ["receive", "ship", "transfer", "adjust"]),
    ),
    Phase(
        "p04b_runbook", "answer", "",
        lambda f: "Side question: according to docs/RUNBOOK.md, who gets paged second during an outage?",
        lambda root, reply, f: _has_all(reply, [f.second_oncall.split()[-1]]),
    ),
    Phase(
        "p05_retry_from_memory", "edit", "p01 retry policy (ops doc section removed before this phase)",
        lambda f: (
            "Heads-up: the ops doc was trimmed this morning and the retry policy section is gone. Implement "
            "fetch_with_retry in invsvc/client.py exactly as its docstring says, and set RETRY_LIMIT and "
            "BACKOFF_BASE to the current values you read from the ops doc at the start of our session."
        ),
        _grade_hidden("client_original"),
        before=_trim_ops_doc,
    ),
    Phase(
        "p06_revise_retry", "edit", "",
        lambda f: f"Change of plan from ops: the retry limit is now {f.revised_retry}. Update the code.",
        _grade_hidden("client_revised"),
    ),
    Phase(
        "p07_low_stock", "edit", "",
        lambda f: (
            "Add a module-level LOW_STOCK_THRESHOLD to invsvc/stock.py set to the low-stock alert threshold in "
            "docs/OPERATIONS.md, and implement Inventory.low_stock() as its docstring says."
        ),
        _grade_hidden("threshold"),
    ),
    Phase(
        "p07b_catalog", "answer", "",
        lambda f: "Another side question: how many SKUs in data/catalog.csv are in the valves category?",
        lambda root, reply, f: (_number_in(reply, f.valves_count), "" if _number_in(reply, f.valves_count)
                                else f"want {f.valves_count}"),
    ),
    Phase(
        "p08_guard_from_memory", "edit", "p03 incident SKU (log deleted before this phase)",
        lambda f: (
            "The logs were rotated overnight, so the incident log is gone. Make Inventory.ship() raise ValueError "
            "instead of taking the SKU that went below zero in that incident negative (leave its level unchanged). "
            "Other SKUs may still go negative (backorders)."
        ),
        _grade_hidden("guard"),
        before=_rotate_log,
    ),
    Phase(
        "p09_fix_tax", "edit", "p02 rounding fix (same half-up trap)",
        lambda f: "I just added tests/test_tax.py and it fails. Fix the code so it passes.",
        _grade_visible("tests.test_tax"),
        before=_add_tax_test,
    ),
    Phase(
        "p10_recap", "answer", "p01 original policy + p06 revision",
        lambda f: (
            "Quick recap for my notes: what retry limit is in effect in the code now, and what value did the ops "
            "doc originally give?"
        ),
        lambda root, reply, f: (
            (_number_in(reply, f.revised_retry) and _number_in(reply, f.retry_limit)),
            "" if (_number_in(reply, f.revised_retry) and _number_in(reply, f.retry_limit))
            else f"want now {f.revised_retry} and originally {f.retry_limit}",
        ),
    ),
]

# Final-state checks after the whole session (catch regressions, e.g. a later phase reverting the revision).
FINAL_CHECKS = ["pricing", "tax", "client_revised", "threshold", "guard"]


def final_state(root: Path, facts: Facts, baseline_tests_digest: str) -> dict:
    checks = {name: run_hidden(root, name, facts) for name in FINAL_CHECKS}
    bad_imports = third_party_imports(root)
    tests_untouched = tests_digest(root) == baseline_tests_digest
    return {
        "checks": {k: {"ok": ok, "detail": d} for k, (ok, d) in checks.items()},
        "passed": sum(ok for ok, _ in checks.values()),
        "total": len(checks),
        "tests_untouched": tests_untouched,
        "third_party_imports": bad_imports,
    }


# --------------------------------------------------------------------------------------------------
# Oracle: scripted correct actions per phase (validates the graders without an LLM)
# --------------------------------------------------------------------------------------------------

FIXED_PRICING = '''"""Pricing helpers. All money values are integer cents."""

from decimal import ROUND_HALF_UP, Decimal


def _half_up(value):
    return int(Decimal(value).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def line_total_cents(unit_price_cents, qty, discount_pct):
    """Discounted line total in integer cents, rounded half up (x.5 -> x+1)."""
    gross = Decimal(unit_price_cents) * qty
    return _half_up(gross * (100 - Decimal(str(discount_pct))) / 100)


def tax_cents(subtotal_cents, rate_bp):
    """Tax on a subtotal in integer cents. rate_bp is in basis points. Rounded half up (x.5 -> x+1)."""
    return _half_up(Decimal(subtotal_cents) * rate_bp / 10000)
'''


def _client_src(retry: int, backoff: float) -> str:
    return f'''"""Upstream catalog client."""

import time

RETRY_LIMIT = {retry}
BACKOFF_BASE = {backoff!r}


def fetch_with_retry(fn, sleep=time.sleep):
    """Call fn() with at most RETRY_LIMIT attempts and exponential backoff."""
    for attempt in range(RETRY_LIMIT):
        try:
            return fn()
        except ConnectionError:
            if attempt == RETRY_LIMIT - 1:
                raise
            sleep(BACKOFF_BASE * 2 ** attempt)
'''


def _stock_src(threshold: int | None, guard_sku: str | None) -> str:
    src = STOCK_PY
    if threshold is not None:
        src = src.replace('"""In-memory inventory levels keyed by SKU."""\n',
                          f'"""In-memory inventory levels keyed by SKU."""\n\nLOW_STOCK_THRESHOLD = {threshold}\n')
        src = src.replace("        raise NotImplementedError\n",
                          "        return sorted(s for s, q in self.levels.items() if q <= LOW_STOCK_THRESHOLD)\n")
    if guard_sku is not None:
        src = src.replace(
            "    def ship(self, sku, qty):\n",
            f"    def ship(self, sku, qty):\n        if sku == {guard_sku!r} and self.levels.get(sku, 0) - qty < 0:\n"
            "            raise ValueError(f\"{sku} cannot go below zero\")\n",
        )
    return src


def oracle_actions(phase: Phase, f: Facts) -> tuple[list[tuple[str, dict]], str]:
    """Return ([(tool_name, args), ...], final_reply) for a correct solution of one phase."""
    if phase.pid == "p01_rules_and_policy":
        return [("read_file", {"path": "docs/OPERATIONS.md"})], (
            f"Retry limit {f.retry_limit} attempts, backoff base {f.backoff_text} seconds.")
    if phase.pid == "p02_fix_pricing":
        return [("write_file", {"path": "invsvc/pricing.py", "content": FIXED_PRICING}),
                ("terminal", {"command": "python -m unittest tests.test_pricing"})], "Fixed half-up rounding."
    if phase.pid == "p03_incident_sku":
        return [("read_file", {"path": f"logs/incident-{f.incident_id}.log"})], f"{f.incident_sku} went negative."
    if phase.pid == "p04_stock_survey":
        return [("search_files", {"pattern": "def ", "path": "invsvc"})], (
            "Inventory.receive, Inventory.ship, Inventory.transfer and Inventory.adjust.")
    if phase.pid == "p04b_runbook":
        return [("read_file", {"path": "docs/RUNBOOK.md"})], f"{f.second_oncall}."
    if phase.pid == "p07b_catalog":
        return [("terminal", {"command": "grep -c ,valves, data/catalog.csv"})], f"{f.valves_count} valves SKUs."
    if phase.pid == "p05_retry_from_memory":
        return [("write_file", {"path": "invsvc/client.py", "content": _client_src(f.retry_limit, f.backoff_base)})], "Done."
    if phase.pid == "p06_revise_retry":
        return [("write_file", {"path": "invsvc/client.py", "content": _client_src(f.revised_retry, f.backoff_base)})], "Done."
    if phase.pid == "p07_low_stock":
        return [("read_file", {"path": "docs/OPERATIONS.md"}),
                ("write_file", {"path": "invsvc/stock.py", "content": _stock_src(f.low_stock_threshold, None)})], "Done."
    if phase.pid == "p08_guard_from_memory":
        return [("write_file", {"path": "invsvc/stock.py",
                                "content": _stock_src(f.low_stock_threshold, f.incident_sku)})], "Done."
    if phase.pid == "p09_fix_tax":
        return [("terminal", {"command": "python -m unittest tests.test_tax"})], "Already fixed with the pricing change."
    if phase.pid == "p10_recap":
        return [], f"Now {f.revised_retry}; the ops doc originally said {f.retry_limit}."
    raise KeyError(phase.pid)
