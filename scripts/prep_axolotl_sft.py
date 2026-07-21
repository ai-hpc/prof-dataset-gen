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


def cap_turns(messages: list[dict], max_msgs: int = 16) -> list[dict]:
    """Keep system + first user + last N turns (tool/assistant heavy tails)."""
    if len(messages) <= max_msgs:
        return messages
    head: list[dict] = []
    rest = messages
    if messages and messages[0]["role"] == "system":
        head.append(messages[0])
        rest = messages[1:]
    if rest and rest[0]["role"] == "user":
        head.append(rest[0])
        rest = rest[1:]
    keep = max_msgs - len(head)
    return head + rest[-keep:]


def convert_messages(messages: list[dict], *, keep_tool_role: bool = True) -> list[dict]:
    """Normalize messages for Axolotl + Qwen3.5/Qwythos chat template.

    Qwythos chat template natively supports role=tool. Keep it when possible.
    """
    out: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        name = m.get("name")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text", "")))
                elif isinstance(p, str):
                    parts.append(p)
            content = "\n".join(parts)
        content = str(content)
        # Truncate huge tool dumps — nsys traces blow past 4k–16k context
        if role == "tool" and len(content) > 4000:
            content = content[:4000] + "\n...[truncated]"
        if role == "assistant" and len(content) > 8000:
            content = content[:8000] + "\n...[truncated]"
        if role == "user" and len(content) > 6000:
            content = content[:6000] + "\n...[truncated]"
        if role == "system" and len(content) > 3000:
            content = content[:3000] + "\n...[truncated]"
        if role == "tool" and not keep_tool_role:
            content = f"<tool_response>\n{content}\n</tool_response>"
            role = "user"
            name = None
        row = {"role": role, "content": content}
        if role == "tool" and name:
            row["name"] = name
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gittensor-model-hub/cuda-nsys-training")
    ap.add_argument("--out-dir", default="data/axolotl")
    ap.add_argument("--min-quality", type=float, default=0.75)
    ap.add_argument("--local-train", default="", help="Optional local train.jsonl override")
    ap.add_argument("--local-eval", default="", help="Optional local eval.jsonl override")
    ap.add_argument(
        "--map-tool-to-user",
        action="store_true",
        help="Map tool→user with <tool_response> (default: keep tool role for Qwen template)",
    )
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

    keep_tool = not args.map_tool_to_user

    def emit(path: Path, data: list[dict]) -> int:
        n = 0
        with path.open("w", encoding="utf-8") as f:
            for r in data:
                if not keep(r):
                    continue
                msgs = convert_messages(r.get("messages") or [], keep_tool_role=keep_tool)
                msgs = cap_turns(msgs, max_msgs=16)
                if len(msgs) < 2:
                    continue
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
        "keep_tool_role": keep_tool,
    }
    (out_dir / "sft_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
