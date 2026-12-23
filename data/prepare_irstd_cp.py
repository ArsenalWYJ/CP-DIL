#!/usr/bin/env python3
"""Validate the bundled IRSTD-CP splits and materialize the dataset layout."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


DOMAINS = ("land", "space", "air")
SPLIT_NAMES = ("train", "val", "test", "unused_target_positive")
USED_SPLITS = ("train", "val", "test")
EXPECTED_COUNTS = {"train": 1000, "val": 140, "test": 290}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMAGE_DIR_NAMES = ("images", "image", "imgs", "img", "Images", "Image")
MASK_DIR_NAMES = (
    "masks",
    "mask",
    "Masks",
    "Mask",
    "gt",
    "GT",
    "labels",
    "annotations",
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare IRSTD-CP from an independently obtained WideIRSTD copy. "
            "The fixed seed-42 split files bundled with this package are used."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="WideIRSTD root containing image and mask directories.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Destination used as --data-root by the training scripts.",
    )
    parser.add_argument("--mode", choices=("copy", "symlink"), default="copy")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all splits and source files without creating anything.",
    )
    return parser.parse_args(argv)


def read_ids(path: Path) -> List[str]:
    values = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        value = Path(raw.strip()).stem
        if value:
            values.append(value)
    return values


def duplicates(values: Iterable[str]) -> List[str]:
    seen = set()
    repeated = set()
    for value in values:
        if value in seen:
            repeated.add(value)
        seen.add(value)
    return sorted(repeated)


def load_and_audit_splits(split_root: Path) -> Dict[str, Dict[str, List[str]]]:
    if not split_root.is_dir():
        raise FileNotFoundError(f"Bundled split directory not found: {split_root}")

    all_splits: Dict[str, Dict[str, List[str]]] = {}
    all_ids_by_domain: Dict[str, Set[str]] = {}
    for domain in DOMAINS:
        domain_splits: Dict[str, List[str]] = {}
        for split_name in SPLIT_NAMES:
            split_path = split_root / domain / f"{split_name}.txt"
            if not split_path.is_file():
                raise FileNotFoundError(f"Missing bundled split file: {split_path}")
            values = read_ids(split_path)
            repeated = duplicates(values)
            if repeated:
                raise ValueError(
                    f"Duplicate IDs in {domain}/{split_name}.txt: "
                    + ", ".join(repeated[:10])
                )
            expected = EXPECTED_COUNTS.get(split_name)
            if expected is not None and len(values) != expected:
                raise ValueError(
                    f"Unexpected count in {domain}/{split_name}.txt: "
                    f"expected {expected}, found {len(values)}"
                )
            domain_splits[split_name] = values

        split_sets = {name: set(domain_splits[name]) for name in SPLIT_NAMES}
        for left_index, left in enumerate(SPLIT_NAMES):
            for right in SPLIT_NAMES[left_index + 1 :]:
                overlap = split_sets[left] & split_sets[right]
                if overlap:
                    raise ValueError(
                        f"Split overlap in {domain}: {left} and {right}: "
                        + ", ".join(sorted(overlap)[:10])
                    )

        all_ids_by_domain[domain] = set().union(*split_sets.values())
        all_splits[domain] = domain_splits

    for left_index, left in enumerate(DOMAINS):
        for right in DOMAINS[left_index + 1 :]:
            overlap = all_ids_by_domain[left] & all_ids_by_domain[right]
            if overlap:
                raise ValueError(
                    f"IDs occur in both {left} and {right}: "
                    + ", ".join(sorted(overlap)[:10])
                )
    return all_splits


def first_child(root: Path, names: Iterable[str]) -> Optional[Path]:
    for name in names:
        candidate = root / name
        if candidate.is_dir():
            return candidate
    return None


def domain_roots(source_root: Path, domain: str) -> Iterable[Path]:
    title = domain.capitalize()
    for name in (domain, title, f"{domain}_data", f"{title}_data"):
        candidate = source_root / name
        if candidate.is_dir():
            yield candidate


def discover_source_pair(source_root: Path, domain: str) -> Tuple[Path, Path]:
    for root in domain_roots(source_root, domain):
        image_root = first_child(root, IMAGE_DIR_NAMES)
        mask_root = first_child(root, MASK_DIR_NAMES)
        if image_root is not None and mask_root is not None:
            return image_root, mask_root

    image_root = first_child(source_root, IMAGE_DIR_NAMES)
    mask_root = first_child(source_root, MASK_DIR_NAMES)
    if image_root is not None and mask_root is not None:
        return image_root, mask_root

    raise FileNotFoundError(
        f"Could not find an image/mask directory pair for domain '{domain}' "
        f"below {source_root}. Supported image names: {', '.join(IMAGE_DIR_NAMES)}; "
        f"supported mask names: {', '.join(MASK_DIR_NAMES)}."
    )


def index_files(root: Path) -> Mapping[str, Path]:
    index: Dict[str, Path] = {}
    collisions: Dict[str, List[Path]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        existing = index.get(path.stem)
        if existing is None:
            index[path.stem] = path
        else:
            collisions.setdefault(path.stem, [existing]).append(path)
    if collisions:
        examples = []
        for item_id, paths in sorted(collisions.items())[:5]:
            examples.append(f"{item_id}: " + " | ".join(str(path) for path in paths))
        raise ValueError(
            f"Duplicate file stems below {root}; source lookup is ambiguous:\n"
            + "\n".join(examples)
        )
    return index


def materialize(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        destination.symlink_to(source.resolve())


def validate_output_root(output_root: Path, dry_run: bool) -> None:
    if dry_run or not output_root.exists():
        return
    if not output_root.is_dir():
        raise NotADirectoryError(f"Output root is not a directory: {output_root}")
    if any(output_root.iterdir()):
        raise FileExistsError(
            f"Output root is not empty: {output_root}. Use a new directory."
        )


def prepare(args: argparse.Namespace) -> None:
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    split_root = Path(__file__).resolve().parent / "splits" / "irstd_cp" / "seed_42"

    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root is not a directory: {source_root}")
    validate_output_root(output_root, args.dry_run)
    all_splits = load_and_audit_splits(split_root)

    plans = []
    total_used = 0
    for domain in DOMAINS:
        image_root, mask_root = discover_source_pair(source_root, domain)
        image_index = index_files(image_root)
        mask_index = index_files(mask_root)
        used_ids = [
            item_id
            for split_name in USED_SPLITS
            for item_id in all_splits[domain][split_name]
        ]
        missing_images = [item_id for item_id in used_ids if item_id not in image_index]
        missing_masks = [item_id for item_id in used_ids if item_id not in mask_index]
        if missing_images or missing_masks:
            details = []
            if missing_images:
                details.append(
                    f"missing images ({len(missing_images)}): "
                    + ", ".join(missing_images[:10])
                )
            if missing_masks:
                details.append(
                    f"missing masks ({len(missing_masks)}): "
                    + ", ".join(missing_masks[:10])
                )
            raise FileNotFoundError(f"{domain}: " + "; ".join(details))
        mismatched_suffixes = [
            item_id
            for item_id in used_ids
            if image_index[item_id].suffix.lower() != mask_index[item_id].suffix.lower()
        ]
        if mismatched_suffixes:
            raise ValueError(
                f"{domain}: image/mask suffix mismatch for "
                f"{len(mismatched_suffixes)} IDs: "
                + ", ".join(mismatched_suffixes[:10])
            )
        plans.append((domain, image_index, mask_index, used_ids))
        total_used += len(used_ids)

    print("Split audit passed (seed 42, no duplicates or overlaps).")
    for domain, _, _, used_ids in plans:
        counts = all_splits[domain]
        print(
            f"  {domain}: train={len(counts['train'])}, val={len(counts['val'])}, "
            f"test={len(counts['test'])}, unused_target_positive="
            f"{len(counts['unused_target_positive'])}, files={len(used_ids)} pairs"
        )
    if args.dry_run:
        print(f"Dry run passed: {total_used} image/mask pairs are available; no files written.")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    for domain, image_index, mask_index, used_ids in plans:
        domain_root = output_root / domain
        (domain_root / "splits").mkdir(parents=True, exist_ok=True)
        for item_id in used_ids:
            image_source = image_index[item_id]
            mask_source = mask_index[item_id]
            materialize(
                image_source,
                domain_root / "images" / f"{item_id}{image_source.suffix.lower()}",
                args.mode,
            )
            materialize(
                mask_source,
                domain_root / "masks" / f"{item_id}{mask_source.suffix.lower()}",
                args.mode,
            )
        for split_name in SPLIT_NAMES:
            shutil.copy2(
                split_root / domain / f"{split_name}.txt",
                domain_root / "splits" / f"{split_name}.txt",
            )
    print(f"Prepared {total_used} image/mask pairs at {output_root}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        prepare(parse_args(argv))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
