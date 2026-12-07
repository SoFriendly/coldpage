"""Map GGUF tensors (and individual MoE experts) to file byte ranges, and report which are in RAM.

Combines a GGUF's tensor layout with page-cache residency (residency.py), so for a model loaded
with mmap it reports how much of each weight group, and how many experts per layer, are resident:

    python tensor_map.py model-00001-of-00002.gguf [model-00002-of-00002.gguf] [--json out.json]

Expert tensors (`*_exps.weight`) store 256 experts as the outermost dimension, so expert e of a
layer occupies one contiguous slice of n_bytes / n_experts. An expert counts as resident in a layer
when any page of any of its three matrices (gate, up, down) is resident.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from gguf import GGUFReader

sys.path.insert(0, str(Path(__file__).parent))
from residency import resident_bytes, residency_vector  # noqa: E402

EXPERT_RE = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")


def group_of(name: str) -> str:
    if name == "per_layer_token_embd.weight":
        return "engram"
    if EXPERT_RE.match(name):
        return "experts"
    if ".nextn." in name:
        return "mtp"
    if name in ("token_embd.weight", "output.weight"):
        return "embed/output"
    return "dense"


def tensor_layout(paths: list[str]) -> list[dict]:
    out = []
    for path in paths:
        reader = GGUFReader(path)
        for t in reader.tensors:
            out.append(
                {
                    "file": path,
                    "name": t.name,
                    "offset": int(t.data_offset),
                    "n_bytes": int(t.n_bytes),
                    "n_experts": int(t.shape[-1]) if EXPERT_RE.match(t.name) else 0,
                }
            )
    return out


def report(layout: list[dict]) -> dict:
    vectors = {f: residency_vector(f) for f in {t["file"] for t in layout}}
    groups: dict[str, dict] = defaultdict(lambda: {"bytes": 0, "resident": 0})
    experts: dict[int, set[int]] = defaultdict(set)  # layer -> resident expert ids
    n_experts = 0
    expert_bytes = 0
    for t in layout:
        vec = vectors[t["file"]]
        g = groups[group_of(t["name"])]
        g["bytes"] += t["n_bytes"]
        g["resident"] += min(t["n_bytes"], resident_bytes(vec, t["offset"], t["n_bytes"]))
        m = EXPERT_RE.match(t["name"])
        if m:
            layer, n_experts = int(m.group(1)), t["n_experts"]
            per = t["n_bytes"] // n_experts
            expert_bytes += per
            for e in range(n_experts):
                if resident_bytes(vec, t["offset"] + e * per, per):
                    experts[layer].add(e)
    layers = sorted({int(EXPERT_RE.match(t["name"]).group(1)) for t in layout if EXPERT_RE.match(t["name"])})
    per_layer = [len(experts.get(layer, ())) for layer in layers]
    return {
        "groups": {k: {**v, "pct": round(100 * v["resident"] / max(1, v["bytes"]), 1)} for k, v in groups.items()},
        "experts_per_layer": per_layer,
        "experts_total": n_experts,
        "experts_resident_mean": round(sum(per_layer) / max(1, len(per_layer)), 1),
        "expert_slice_mb": round(expert_bytes / max(1, len(layers)) / 1e6, 2),
        "resident_gb": round(sum(v["resident"] for v in groups.values()) / 1e9, 2),
        "total_gb": round(sum(v["bytes"] for v in groups.values()) / 1e9, 2),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gguf", nargs="+")
    ap.add_argument("--json", type=Path, help="write the report as JSON")
    args = ap.parse_args(argv)
    rep = report(tensor_layout(args.gguf))
    for name, g in sorted(rep["groups"].items(), key=lambda kv: -kv[1]["bytes"]):
        print(f"{name:14s} {g['resident'] / 1e9:6.2f} / {g['bytes'] / 1e9:6.2f} GB resident ({g['pct']}%)")
    print(
        f"experts resident per layer: mean {rep['experts_resident_mean']} of {rep['experts_total']} "
        f"(min {min(rep['experts_per_layer'], default=0)}, max {max(rep['experts_per_layer'], default=0)})"
    )
    print(f"total resident {rep['resident_gb']} / {rep['total_gb']} GB")
    if args.json:
        args.json.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
