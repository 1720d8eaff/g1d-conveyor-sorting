#!/usr/bin/env python3
"""Save an operator-reviewed session profile; never connect or start a trial."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from g1_move.upper_commissioning import ReviewedUpperPilot


def review(candidate, output, reference):
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("provide a concrete operator review reference")
    cfg = json.loads(Path(candidate).read_text())
    now = datetime.now(timezone.utc)
    cfg.update(activation="reviewed_manual_session",
               profile_id="left-roll-gravity-" + now.strftime("%Y%m%dT%H%M%S%fZ"),
               review=dict(reference=reference.strip(), reviewed_at=now.isoformat()),
               expires_at=(now + timedelta(hours=12)).isoformat())
    path = Path(output).resolve()
    policy = ReviewedUpperPilot(cfg, use_marker=Path(str(path) + ".used.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(cfg, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return dict(output=str(path), profile=policy.describe(),
                robot_commands_sent=0, service_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-reference", required=True,
                        help="Operator's explicit review of the displayed session budgets")
    args = parser.parse_args()
    print(json.dumps(review(args.candidate, args.output, args.review_reference),
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
