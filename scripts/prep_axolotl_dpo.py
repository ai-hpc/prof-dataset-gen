#!/usr/bin/env python3
"""Build DPO pairs from cuda-nsys-training for Axolotl chat_template.default.

Pairing strategy:
  - Group by scenario_id
  - chosen  = highest quality_score accepted final assistant turn
  - rejected = rejected split same scenario, or lowest-q accepted if needed
  - messages = system + first user only (prompt prefix)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def last_assistant(messages: list[dict]) -> str | None:
    for m in reversed(messages or []):
        if m.get("role") == "assistant":
            c = m.get("content") or ""
            if isinstance(c, list):
                c = "\n".join(
                    str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in c
                )
            # Prefer final answers without tool_call if available
            return str(c)
    return None


def prompt_prefix(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in messages or []:
        role = m.get("role")
        if role == "system":
            out.append({"role": "system", "content": str(m.get("content") or "")})
        elif role == "user":
            out.append({"role": "user", "content": str(m.get("content") or "")})
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gittensor-model-hub/cuda-nsys-training")
    ap.add_argument("--out-dir", default="data/axolotl")
    ap.add_argument("--min-chosen-quality", type=float, default=0.80)
    ap.add_argument("--local-train", default="")
    ap.add_argument("--local-rejected", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.local_train:
        accepted = [json.loads(l) for l in Path(args.local_train).read_text().splitlines() if l.strip()]
        rejected = []
        if args.local_rejected:
            rejected = [
                json.loads(l) for l in Path(args.local_rejected).read_text().splitlines() if l.strip()
            ]
    else:
        from datasets import load_dataset

        ds = load_dataset(args.dataset)
        accepted = list(ds["train"])
        # rejected is a separate config
        try:
            rej_ds = load_dataset(args.dataset, "rejected")
            rejected = list(rej_ds["train"])
        except Exception:
            rejected = []

    by_scenario_acc: dict[str, list[dict]] = defaultdict(list)
    by_scenario_rej: dict[str, list[dict]] = defaultdict(list)
    for r in accepted:
        by_scenario_acc[str(r.get("scenario_id") or "unknown")].append(r)
    for r in rejected:
        by_scenario_rej[str(r.get("scenario_id") or "unknown")].append(r)

    pairs = []
    for sid, rows in by_scenario_acc.items():
        rows = sorted(rows, key=lambda x: float(x.get("quality_score") or 0), reverse=True)
        chosen_row = rows[0]
        if float(chosen_row.get("quality_score") or 0) < args.min_chosen_quality:
            continue
        chosen_text = last_assistant(chosen_row.get("messages") or [])
        if not chosen_text:
            continue

        rej_pool = by_scenario_rej.get(sid) or []
        if rej_pool:
            rej_row = sorted(rej_pool, key=lambda x: float(x.get("quality_score") or 0))[0]
        elif len(rows) > 1:
            rej_row = rows[-1]
            if float(rej_row.get("quality_score") or 0) >= float(chosen_row.get("quality_score") or 0):
                continue
        else:
            continue

        rejected_text = last_assistant(rej_row.get("messages") or [])
        if not rejected_text or rejected_text.strip() == chosen_text.strip():
            continue

        msgs = prompt_prefix(chosen_row.get("messages") or [])
        if not msgs:
            continue

        pairs.append(
            {
                "messages": msgs,
                "chosen": {"role": "assistant", "content": chosen_text},
                "rejected": {"role": "assistant", "content": rejected_text},
                "meta": {
                    "scenario_id": sid,
                    "chosen_quality": chosen_row.get("quality_score"),
                    "rejected_quality": rej_row.get("quality_score"),
                },
            }
        )

    out_path = out_dir / "dpo_pairs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    meta = {"pairs": len(pairs), "min_chosen_quality": args.min_chosen_quality}
    (out_dir / "dpo_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
