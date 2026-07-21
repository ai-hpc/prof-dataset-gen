#!/usr/bin/env python3
"""Prepare cuda-nsys-training for Axolotl chat_template SFT.

- Loads gittensor-model-hub/cuda-nsys-training
- Maps role=tool → role=user with <tool_response> wrapper (matches spark-agent)
- Filters by quality_score
- Writes sft_train.jsonl / sft_eval.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert_messages(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "tool":
            name = m.get("name", "tool")
            content = f"<tool_response>\n{content}\n</tool_response>"
            role = "user"
        # Flatten multimodal content lists to text if present
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text", "")))
                elif isinstance(p, str):
                    parts.append(p)
            content = "\n".join(parts)
        out.append({"role": role, "content": str(content)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gittensor-model-hub/cuda-nsys-training")
    ap.add_argument("--out-dir", default="data/axolotl")
    ap.add_argument("--min-quality", type=float, default=0.75)
    ap.add_argument("--local-train", default="", help="Optional local train.jsonl override")
    ap.add_argument("--local-eval", default="", help="Optional local eval.jsonl override")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.local_train:
        rows = [json.loads(l) for l in Path(args.local_train).read_text().splitlines() if l.strip()]
        eval_rows = []
        if args.local_eval:
            eval_rows = [json.loads(l) for l in Path(args.local_eval).read_text().splitlines() if l.strip()]
    else:
        from datasets import load_dataset

        ds = load_dataset(args.dataset)
        rows = list(ds["train"])
        eval_rows = list(ds["eval"]) if "eval" in ds else []

    def keep(r: dict) -> bool:
        q = r.get("quality_score")
        if q is None:
            return True
        return float(q) >= args.min_quality

    def emit(path: Path, data: list[dict]) -> int:
        n = 0
        with path.open("w", encoding="utf-8") as f:
            for r in data:
                if not keep(r):
                    continue
                msgs = convert_messages(r.get("messages") or [])
                if len(msgs) < 2:
                    continue
                # Need at least one assistant turn
                if not any(m["role"] == "assistant" for m in msgs):
                    continue
                f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
                n += 1
        return n

    n_train = emit(out_dir / "sft_train.jsonl", rows)
    n_eval = emit(out_dir / "sft_eval.jsonl", eval_rows)
    meta = {
        "dataset": args.dataset,
        "min_quality": args.min_quality,
        "train_rows": n_train,
        "eval_rows": n_eval,
    }
    (out_dir / "sft_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
