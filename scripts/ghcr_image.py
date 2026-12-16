"""Construct GHCR image references without logging credentials or making requests."""
import argparse
import re


def image_name(repository):
    name = repository.lower()
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*/[a-z0-9]+(?:[._-][a-z0-9]+)*", name):
        raise ValueError("Expected owner/repository using simple lowercase image components")
    return "ghcr.io/" + name


def image_ref(repository, revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected the full lowercase Git commit SHA")
    return f"{image_name(repository)}:sha-{revision}"


def digest_ref(repository, digest):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Expected the complete registry manifest digest")
    return f"{image_name(repository)}@{digest}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--revision")
    group.add_argument("--digest")
    args = parser.parse_args()
    try:
        if args.digest is not None:
            print(digest_ref(args.repository, args.digest))
        else:
            print(image_ref(args.repository, args.revision))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
