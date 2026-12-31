#!/usr/bin/env python3
"""Sets `think` in results/phase_v.json to what vLLM ran (PREREGISTRATION.md, Correction 69).

vllm_server.chat() sent no thinking control, so vLLM rendered every prompt with the template's default,
thinking on, while vllm_bench.py wrote the prompt's intended setting into the record. The records that say
off are wrong.

They are changed only if the recorded prompt tokens show it. llama.cpp ran the same prompts in Phase A and
did send the setting. Where it had thinking on, vLLM must have counted the same prompt tokens; where it had
thinking off, 36 more. If any record shows anything else, nothing is written.

The old value stays in `think_recorded`, the reason goes into `repairs`, and the file as measured is kept as
results/phase_v.pre_repair.json. No measured value changes.

    repair_vllm_thinking.py            report what would change
    repair_vllm_thinking.py --apply    write it
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from bench import _atomic_write_json

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "results/phase_v.json"
KEPT = ROOT / "results/phase_v.pre_repair.json"
LLAMA = ROOT / "results/phase_a.json"
OFF_EXTRA = 36          # prompt tokens vLLM counted above llama.cpp on each prompt llama.cpp ran thinking off

REPAIR = {
    "what": "`think` on the records that said false",
    "why": "vllm_server.chat() sent no thinking control, so the server ran every prompt with thinking on, the "
           "template's default",
    "how": "harness/repair_vllm_thinking.py set `think` to true and kept the old value as `think_recorded`; no "
           "measurement was repeated or altered",
}


def llama_side(llama: dict) -> dict[str, tuple[bool, int]]:
    """{prompt: (thinking, prompt tokens)} as llama.cpp ran it."""
    out: dict[str, tuple[bool, int]] = {}
    for r in llama["records"]:
        row = (r["think"], r["prompt_tokens"])
        if out.setdefault(r["prompt"], row) != row:
            raise SystemExit(f"{r['prompt']}: llama.cpp's records disagree; nothing written")
    return out


def wrong(result: dict, llama: dict) -> list[dict]:
    """The records that say thinking off, once every record's prompt tokens show thinking on."""
    ref = llama_side(llama)
    for r in result["records"]:
        think, tokens = ref[r["prompt"]]
        extra = r["prompt_tokens"] - tokens
        if extra != (0 if think else OFF_EXTRA):
            raise SystemExit(f"{r['prompt']}: vLLM counted {extra} prompt tokens above llama.cpp, which is not "
                             "what thinking on gives; nothing written")
    return [r for r in result["records"] if r["think"] is not True]


def main(argv: list[str]) -> int:
    if argv not in ([], ["--apply"]):
        print(__doc__)
        return 2
    measured = RESULT.read_bytes()
    result = json.loads(measured)
    records = wrong(result, json.loads(LLAMA.read_bytes()))
    print(f"{RESULT.relative_to(ROOT)}: {len(records)} of {len(result['records'])} records say thinking off")
    if not records or not argv:
        return 0
    if KEPT.exists() and KEPT.read_bytes() != measured:
        raise SystemExit(f"{KEPT.name} exists and is not the file being repaired; nothing written")
    KEPT.write_bytes(measured)
    for r in records:
        items = list(r.items())
        at = next(i for i, (k, _) in enumerate(items) if k == "think")
        items[at:at + 1] = [("think", True), ("think_recorded", r["think"])]     # beside it: a two-line diff
        r.clear()
        r.update(items)
    result.setdefault("repairs", []).append(REPAIR)
    _atomic_write_json(RESULT, result)
    print(f"written; the file as measured is {KEPT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
