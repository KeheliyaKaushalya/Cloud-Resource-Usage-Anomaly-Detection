"""Manage trusted local model versions; never automatically promote candidates."""
import argparse
import json
import os
from pathlib import Path
import sys

from src.model_registry import DEFAULT_DATA, DEFAULT_REGISTRY, Registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=os.getenv("MODEL_REGISTRY_PATH", str(DEFAULT_REGISTRY)))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "status", "history"):
        sub.add_parser(name)
    sub.add_parser("register").add_argument("candidate", type=Path)
    sub.add_parser("compare").add_argument("version")
    for name in ("promote", "rollback"):
        command = sub.add_parser(name)
        if name == "promote":
            command.add_argument("version")
        command.add_argument("--expected-active", required=True)
        command.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    registry = Registry(args.registry, args.data)
    try:
        if args.command == "init":
            result = {"active_version": registry.initialize()}
        elif args.command == "register":
            result = {"version": registry.register(args.candidate)}
        elif args.command == "compare":
            result = registry.compare(args.version)
        elif args.command == "promote":
            result = registry.promote(args.version, expected_active=args.expected_active, reason=args.reason)
        elif args.command == "rollback":
            result = {"active_version": registry.rollback(expected_active=args.expected_active, reason=args.reason)}
        else:
            result = getattr(registry, args.command)()
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"Registry operation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
