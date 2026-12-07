"""T24 format pilot (D070): pilot questions x 3 levels through AskPipeline, live.

    python -m analysis.app.t24_pilot --tag v1

Reads scratch_runs/t24_pilot_questions.txt (one question per line, written for the pilot,
never eval questions). Writes full responses to scratch_runs/t24_pilot_{tag}.jsonl
(gitignored, refuses to overwrite) and prints the D070 format counts only.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from app.pipeline import LEVELS, AskPipeline

QUESTIONS = Path("scratch_runs/t24_pilot_questions.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    out = Path(f"scratch_runs/t24_pilot_{a.tag}.jsonl")
    if out.exists():
        sys.exit(f"{out} exists, refusing to overwrite")
    qs = [l.strip() for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
    pipe = AskPipeline.load()
    rows = []
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for qi, q in enumerate(qs):
            for level in LEVELS:
                r = pipe.ask(q, level)
                rows.append(r)
                f.write(json.dumps({"qi": qi, **r}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"q{qi} {level}: {r['status']}", flush=True)

    n = len(rows)
    print(f"\n{n} calls, statuses {dict(Counter(r['status'] for r in rows))}, "
          f"stop reasons {dict(Counter(r['stop_reason'] for r in rows))}")
    print("removed out-of-range citations:", sum(r["citation_check"]["removed_out_of_range"] for r in rows))
    print("no_citations:", sum(r["citation_check"]["no_citations"] for r in rows))
    for lv in LEVELS:
        sub = [r for r in rows if r["level"] == lv]
        drops = Counter()
        for r in sub:
            drops.update(r["glossary_check"])
        print(f"{lv}: glossary kept {sum(len(r['glossary']) for r in sub)}, drops {dict(drops)}, "
              f"mean generate ms {sum(r['timings_ms']['generate'] for r in sub) / len(sub):.0f}")


if __name__ == "__main__":
    main()
