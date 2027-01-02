#!/usr/bin/env python3
"""Says whether a result file holds every record its own design promised.

Written after a table in the README was filled from `phase_nmax.json` while the run was still
appending to it. The file had 1025 of 1050 records, the missing 25 were one baseline arm's third
pass, and the DFlash2 coefficient it produced was 0.2479 against the finished file's 0.2481 (a fit
over widths 3, 5 and 7; Correction 71 adds width 8 and gives 0.2559). Small enough to survive
review and wrong.

The design block a run writes carries the passes and the prompt count, and the arm list is
declared beside it, so the expected count can be reconstructed from the file itself without
knowing which matrix produced it.

Two of those three have to come from the DECLARATION rather than from the records, and the prompt
count did not until 2026-08-27. Counting distinct prompts in the records makes the check circular:
a run that died inside its first pass after ten prompts has ten distinct prompts and one pass, so
1 x 10 x 1 is exactly what the file holds and it reported complete -- which is the case this
module exists to catch. A file whose design block predates `n_prompts` falls back to the observed
count and says so in the note rather than silently.
"""

import json
import os
import sys


def completeness(result):
    """(records, expected, note). expected is None when the file does not say enough."""
    recs = result.get("records") or []
    if not recs:
        return 0, None, "no records"
    design = result.get("design") or {}
    passes = design.get("passes")
    arms = len(result.get("arms") or {}) or len({r["arm"] for r in recs})
    seen_prompts = len({r["prompt"] for r in recs})
    seen_passes = len({r["pass"] for r in recs})
    notes = []
    # Declared, not observed. Deriving the expected count from what is in the file makes the
    # check circular: a run that died in pass 1 after ten prompts has ten distinct prompts, and
    # 1 arm x 10 prompts x 1 pass is exactly what it holds, so it reports complete. bench.py
    # writes design.n_prompts from the matrix, which is what the run set out to do.
    prompts = (result.get("design") or {}).get("n_prompts") or seen_prompts
    if not (result.get("design") or {}).get("n_prompts"):
        notes.append("prompt count not recorded; taken from the records, so a run that stopped "
                     "inside its first pass cannot be detected")
    if not passes:
        passes = seen_passes
        notes.append("passes not recorded; taken from the records, so this can only detect a "
                     "short pass")
    note = "; ".join(notes)
    expected = arms * prompts * passes

    # An arm the matrix marked may_fail, whose failure the driver recorded, produced no records
    # on purpose. Counting those as missing reads a recorded result as a truncated run -- Phase V
    # has six such arm-passes and read as 75 of 225. audit_results.py already knew this; this
    # function did not, so the two disagreed about the same file.
    arms_meta = result.get("arms") or {}
    may_fail = {a for a, m in arms_meta.items() if isinstance(m, dict) and m.get("may_fail")}
    if may_fail:
        failed = [t for t in (result.get("arm_pass_failed") or {})
                  if "_" in t and t.split("_", 1)[1] in may_fail]
        expected -= len(failed) * prompts

    return len(recs), expected, note


def warn_if_incomplete(result, path=""):
    """Print a warning when a file is short. Returns True when it is complete or unknowable."""
    n, expected, note = completeness(result)
    if not expected or n >= expected:
        return True
    pct = 100.0 * n / expected
    print(f"\n[incomplete] {path or 'this file'} holds {n} of {expected} records ({pct:.0f} %). "
          f"A run still appending")
    print(f"             to it produces numbers that move: phase_nmax at 1025 of 1050 gave a "
          f"DFlash2 coefficient")
    print(f"             of 0.2479 against 0.2481 finished, both over widths 3, 5 and 7. Everything below is provisional.")
    if note:
        print(f"             {note}")
    return False


ALLOW_INCOMPLETE_ENV = "ALLOW_INCOMPLETE"


def require_complete(result, path="") -> None:
    """Refuse to publish numbers from a file that is still short.

    `warn_if_incomplete` printed and returned False, and every caller ignored
    the return: `analyze.py`, `cost_model.py` and `width_groups.py` all went on
    to compute and print. So a run interrupted at 800 of 875 produced a report
    that looks exactly like a finished one with a paragraph of prose above it,
    and prose above a table is not a gate. The sibling repository's fourth
    review found the same shape in its crossover analyser: printed the sessions
    it dropped, carried on, published seven of eight.

    `ALLOW_INCOMPLETE=1` analyses it anyway and says so in a line the report
    carries, because there is a legitimate use -- `results/snapshots/` holds
    four deliberate partial copies of Phase A, kept to show how the numbers move
    as a run fills up. Nothing automatic reads them; they are read by hand, and
    by hand is where the escape belongs.
    """
    if warn_if_incomplete(result, path):
        return
    if os.environ.get(ALLOW_INCOMPLETE_ENV) == "1":
        print(f"             {ALLOW_INCOMPLETE_ENV}=1 is set: analysing it anyway. "
              f"NOT PUBLISHABLE.")
        return
    n, expected, _ = completeness(result)
    sys.exit(f"\n{path or 'this file'} holds {n} of {expected} records, so the "
             f"numbers below would move as it fills. Set {ALLOW_INCOMPLETE_ENV}=1 "
             f"to analyse it anyway, and do not publish the result.")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        with open(p) as fh:
            d = json.load(fh)
        n, e, note = completeness(d)
        state = "complete" if (e and n >= e) else ("short" if e else "unknown")
        print(f"  {p:<46} {n:>5} / {e if e else '?':<5}  {state}" + (f"   {note}" if note else ""))
