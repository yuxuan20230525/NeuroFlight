"""Isolated export worker. Never runs a learner or touches the training registry."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("checkpoint_id")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--kind", choices=("development", "config", "actor", "resume"), default="development")
    parser.add_argument("--config-sha256")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify and args.kind != "development":
        parser.error("--verify 需要 development 开发包。")
    try:
        from .package import generate
        summary = generate(args.run_dir, args.checkpoint_id, args.destination,
                           kind=args.kind, expected_hash=args.config_sha256)
        if args.verify:
            from .verify import verify
            summary = verify(args.destination)
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    except (ValueError, KeyError, RuntimeError, OSError, TypeError) as error:
        sys.exit(f"NeuroFlight: {error}")


if __name__ == "__main__":
    main()
