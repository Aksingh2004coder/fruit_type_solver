"""Select and prepare a compact, specimen-index-grouped Fruits-360 dataset."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
import re
import shutil
from zipfile import BadZipFile, ZipFile, ZipInfo

from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = (
    PROJECT_ROOT / "data" / "downloads" / "fruits-360-100x100-main.zip"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "images" / "fruit_type"
MAPPING_PATH = PROJECT_ROOT / "models" / "class_mapping.json"
INFO_PATH = PROJECT_ROOT / "data" / "dataset_info.md"
SOURCE_URL = "https://github.com/fruits-360/fruits-360-100x100"
LICENSE_NAME = "Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
CLASS_NAMES = (
    "Apple",
    "Banana",
    "Orange",
    "Mango",
    "Lemon",
    "Grape",
    "Strawberry",
    "Pineapple",
    "Pear",
    "Kiwi",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg"}
FILENAME_PATTERN = re.compile(
    r"^(?:(?P<rotation>r\d*)_)?(?P<image_index>\d+)_100\.(?:jpg|jpeg)$",
    re.IGNORECASE,
)
TRAINING_IMAGE_TARGET = 800
OFFICIAL_TEST_IMAGE_TARGET = 200
VALIDATION_FRACTION = 0.2

ImageGroups = dict[str, dict[str, dict[str, ZipInfo]]]


def matches_category(source_name: str, category: str) -> bool:
    """Match a source variety by whole-name prefix, not a partial word."""
    normalized_name = source_name.casefold()
    normalized_category = category.casefold()
    return normalized_name == normalized_category or normalized_name.startswith(
        normalized_category + " "
    )


def category_for_source(source_name: str) -> str | None:
    for category in CLASS_NAMES:
        if matches_category(source_name, category):
            return category
    return None


def rotation_rank(filename: str) -> int:
    match = FILENAME_PATTERN.fullmatch(filename)
    if match is None:
        raise ValueError(f"Unsupported Fruits-360 filename: {filename}")
    rotation = match.group("rotation")
    if rotation is None:
        return 0
    return int(rotation[1:] or "1")


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_archive(archive_path: Path) -> tuple[str, str, str]:
    """Read selected class files and retain one canonical file per index group."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive_path}")

    training: dict[str, dict[str, dict[str, tuple[int, ZipInfo]]]] = {
        category: defaultdict(dict) for category in CLASS_NAMES
    }
    test: dict[str, dict[str, dict[str, tuple[int, ZipInfo]]]] = {
        category: defaultdict(dict) for category in CLASS_NAMES
    }

    try:
        with ZipFile(archive_path) as archive:
            roots = {
                PurePosixPath(info.filename).parts[0]
                for info in archive.infolist()
                if len(PurePosixPath(info.filename).parts) > 1
            }
            if len(roots) != 1:
                raise ValueError(
                    f"Expected one dataset root in archive, found: {sorted(roots)}"
                )
            root = next(iter(roots))

            for info in archive.infolist():
                if info.is_dir():
                    continue
                parts = PurePosixPath(info.filename).parts
                if (
                    len(parts) != 4
                    or parts[0] != root
                    or parts[1] not in {"Training", "Test"}
                    or Path(parts[3]).suffix.casefold() not in IMAGE_SUFFIXES
                ):
                    continue

                category = category_for_source(parts[2])
                if category is None:
                    continue
                match = FILENAME_PATTERN.fullmatch(parts[3])
                if match is None:
                    raise ValueError(
                        f"Cannot group image by its filename index: {info.filename}"
                    )

                partition = training if parts[1] == "Training" else test
                groups = partition[category][parts[2]]
                image_index = match.group("image_index")
                rank = rotation_rank(parts[3])
                previous = groups.get(image_index)
                if previous is None or rank < previous[0]:
                    groups[image_index] = (rank, info)

            readme = archive.read(f"{root}/README.md").decode(
                "utf-8", errors="replace"
            )
            version_match = re.search(
                r"^\s*##\s*Version:\s*(.+?)\s*$", readme, re.MULTILINE
            )
            dataset_version = (
                version_match.group(1).strip().rstrip("#").strip()
                if version_match
                else "not specified"
            )
            license_text = archive.read(f"{root}/LICENSE").decode(
                "utf-8", errors="replace"
            )
            if "BY-SA 4.0" not in license_text and "BY-SA 4.0" not in readme:
                raise ValueError("The archive does not confirm the expected CC BY-SA 4.0 license.")

    except BadZipFile as error:
        raise ValueError(f"Invalid dataset archive: {archive_path}") from error

    training_groups: ImageGroups = {
        category: {
            source_name: {
                group_id: entry[1] for group_id, entry in groups.items()
            }
            for source_name, groups in category_groups.items()
        }
        for category, category_groups in training.items()
    }
    test_groups: ImageGroups = {
        category: {
            source_name: {
                group_id: entry[1] for group_id, entry in groups.items()
            }
            for source_name, groups in category_groups.items()
        }
        for category, category_groups in test.items()
    }

    for category in CLASS_NAMES:
        training_sources = {
            name.casefold() for name, groups in training_groups[category].items() if groups
        }
        test_sources = {
            name.casefold() for name, groups in test_groups[category].items() if groups
        }
        if not training_sources or not test_sources:
            raise ValueError(f"Missing Training or Test source varieties for {category}.")
        if training_sources != test_sources:
            raise ValueError(
                f"Training/Test variety directories differ for {category}: "
                f"training={sorted(training_sources)}, test={sorted(test_sources)}"
            )

    return training_groups, test_groups, dataset_version


def select_groups(
    groups_by_source: dict[str, dict[str, ZipInfo]],
    target_count: int,
    rng: random.Random,
) -> dict[str, list[tuple[str, ZipInfo]]]:
    """Sample groups in round-robin order to retain variety coverage."""
    source_names = sorted(groups_by_source, key=str.casefold)
    pools: dict[str, list[str]] = {}
    for source_name in source_names:
        group_ids = sorted(groups_by_source[source_name])
        rng.shuffle(group_ids)
        pools[source_name] = group_ids
    rng.shuffle(source_names)

    selected: dict[str, list[tuple[str, ZipInfo]]] = defaultdict(list)
    selected_count = 0
    while selected_count < target_count:
        progressed = False
        for source_name in source_names:
            if not pools[source_name]:
                continue
            group_id = pools[source_name].pop()
            selected[source_name].append(
                (group_id, groups_by_source[source_name][group_id])
            )
            selected_count += 1
            progressed = True
            if selected_count >= target_count:
                break
        if not progressed:
            break
    return dict(selected)


def split_training_groups(
    selected: dict[str, list[tuple[str, ZipInfo]]],
    rng: random.Random,
) -> tuple[dict[str, list[ZipInfo]], dict[str, list[ZipInfo]]]:
    """Derive validation from selected official-training index groups."""
    training: dict[str, list[ZipInfo]] = defaultdict(list)
    validation: dict[str, list[ZipInfo]] = defaultdict(list)
    for source_name in sorted(selected, key=str.casefold):
        source_groups = selected[source_name].copy()
        rng.shuffle(source_groups)
        validation_count = round(len(source_groups) * VALIDATION_FRACTION)
        if len(source_groups) > 1:
            validation_count = max(1, min(validation_count, len(source_groups) - 1))
        else:
            validation_count = 0
        validation[source_name].extend(
            info for _, info in source_groups[:validation_count]
        )
        training[source_name].extend(
            info for _, info in source_groups[validation_count:]
        )
    return dict(training), dict(validation)


def write_selected_image(
    archive: ZipFile,
    info: ZipInfo,
    destination: Path,
    source_class: str,
) -> int:
    """Fully decode and write one original JPEG image."""
    image_bytes = archive.read(info)
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format != "JPEG" or image.size != (100, 100):
                raise ValueError(
                    f"Expected a readable 100x100 JPEG, got "
                    f"{image.format} {image.size}: {info.filename}"
                )
            image.load()
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"Unreadable image in source archive: {info.filename}") from error

    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / f"{source_class}__{PurePosixPath(info.filename).name}"
    output_path.write_bytes(image_bytes)
    if output_path.stat().st_size != len(image_bytes):
        raise OSError(f"Image write size mismatch: {output_path}")
    return len(image_bytes)


def write_class_mapping(
    path: Path,
    training_groups: ImageGroups,
    test_groups: ImageGroups,
    counts: dict[str, dict[str, int]],
    seed: int,
    source_revision: str | None,
) -> None:
    mapping = {
        "dataset": "Fruits-360 100x100",
        "source_url": SOURCE_URL,
        "source_revision": source_revision,
        "license": LICENSE_NAME,
        "seed": seed,
        "class_names": list(CLASS_NAMES),
        "class_to_index": {
            class_name: index for index, class_name in enumerate(CLASS_NAMES)
        },
        "index_to_class": {
            str(index): class_name for index, class_name in enumerate(CLASS_NAMES)
        },
        "source_directories": {
            category: sorted(training_groups[category], key=str.casefold)
            for category in CLASS_NAMES
        },
        "available_unique_index_groups": {
            category: {
                "official_training": sum(
                    len(groups) for groups in training_groups[category].values()
                ),
                "official_test": sum(
                    len(groups) for groups in test_groups[category].values()
                ),
            }
            for category in CLASS_NAMES
        },
        "selected_image_counts": counts,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_dataset_info(
    path: Path,
    archive_path: Path,
    archive_size: int,
    archive_hash: str,
    extracted_size: int,
    counts: dict[str, dict[str, int]],
    training_groups: ImageGroups,
    test_groups: ImageGroups,
    seed: int,
    source_revision: str | None,
    dataset_version: str,
    remove_archive: bool,
) -> None:
    partitions = ("train", "validation", "test")
    totals = {
        partition: sum(counts[partition].values()) for partition in partitions
    }
    lines = [
        "# Fruits-360 fruit-type dataset",
        "",
        "## Source and license",
        "",
        f"- Source: [{SOURCE_URL}]({SOURCE_URL})",
        "- Download: GitHub codeload ZIP of `main` (no Git history).",
        f"- Source README version: {dataset_version}",
        f"- Source commit on `main` queried during preparation: "
        f"`{source_revision or 'not recorded'}`",
        f"- License: [{LICENSE_NAME}]({LICENSE_URL}); attribution and share-alike terms apply.",
        "- Citation: Mihai Oltean, *Fruits-360 dataset*, 2017-.",
        "",
        "## Download and selected extraction size",
        "",
        f"- Downloaded archive: `{archive_path.name}` ({archive_size:,} bytes; "
        f"{archive_size / (1024 * 1024):.2f} MiB).",
        f"- Archive SHA-256: `{archive_hash}`.",
        f"- Extracted prepared JPEGs: {sum(totals.values()):,} files "
        f"({extracted_size:,} bytes; {extracted_size / (1024 * 1024):.2f} MiB).",
        "- The archive is used as a temporary input; only selected images are "
        "extracted, not the full upstream dataset.",
        f"- Archive removal after successful preparation: {'yes' if remove_archive else 'no'}.",
        "",
        "## Class mapping and actual partition counts",
        "",
        "Source variety matching is case-insensitive and requires the broad fruit "
        "name to end at a word boundary. `Grapefruit` is not included in `Grape`.",
        "",
        "| Index | Broad class | Source varieties | Available train groups | "
        "Available test groups | Train images | Validation images | "
        "Official-test images | Total selected |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for index, category in enumerate(CLASS_NAMES):
        source_names = sorted(training_groups[category], key=str.casefold)
        available_training = sum(
            len(groups) for groups in training_groups[category].values()
        )
        available_test = sum(
            len(groups) for groups in test_groups[category].values()
        )
        selected_total = sum(counts[partition][category] for partition in partitions)
        lines.append(
            f"| {index} | {category} | {', '.join(source_names)} | "
            f"{available_training} | {available_test} | "
            f"{counts['train'][category]} | {counts['validation'][category]} | "
            f"{counts['test'][category]} | {selected_total} |"
        )
    lines.extend(
        [
            f"| **Total** | | | | | **{totals['train']}** | "
            f"**{totals['validation']}** | **{totals['test']}** | "
            f"**{sum(totals.values())}** |",
            "",
            "The same class order and integer mapping are saved in "
            "`models/class_mapping.json`.",
            "",
            "## Sampling, partitions, and leakage limitations",
            "",
            f"- Reproducible selection and train/validation assignment use seed `{seed}`.",
            f"- Up to {TRAINING_IMAGE_TARGET} unique filename-index groups per class "
            "are selected from official `Training`; approximately 20% are assigned "
            "to `validation`, rounded separately within each source variety.",
            f"- Up to {OFFICIAL_TEST_IMAGE_TARGET} unique filename-index groups per "
            "class are selected only from the official `Test` partition. The sampled "
            "test images remain in `test` and are never used for training or validation.",
            "- One canonical image is retained per source-variety/index group; the "
            "unrotated image is preferred, with a rotated variant used only if needed.",
            "- **Unresolved specimen-level leakage limitation:** the source has no "
            "explicit specimen IDs. Grouping by numeric filename index within each "
            "source variety keeps documented rotated versions together, but cannot "
            "prove that adjacent indices or different varieties are different physical "
            "specimens. Related frames could still cross training and validation. "
            "The official test partition is respected, but specimen independence "
            "between official Training and Test cannot be independently established.",
            "",
            "## Data handling",
            "",
            "- Every selected image is decoded and verified as a genuine 100x100 JPEG "
            "before it is written.",
            "- Images are copied byte-for-byte; no augmentation, synthetic data, "
            "or model training is performed.",
            "- Source archives under `data/downloads/` and image files under "
            "`data/images/` are excluded from Git.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract a compact, grouped Fruits-360 subset from its ZIP archive."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-revision", default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the prepared train, validation, and test directories.",
    )
    parser.add_argument(
        "--remove-archive-after-success",
        action="store_true",
        help="Delete the downloaded ZIP after all outputs and metadata are written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive_path = args.archive.resolve()
    output_root = args.output_root.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Fruits-360 archive not found: {archive_path}")

    partition_paths = {
        name: output_root / name for name in ("train", "validation", "test")
    }
    existing_images = [
        image
        for partition_path in partition_paths.values()
        if partition_path.exists()
        for image in partition_path.rglob("*")
        if image.is_file() and image.suffix.casefold() in IMAGE_SUFFIXES
    ]
    if existing_images and not args.overwrite:
        raise FileExistsError(
            f"Prepared images already exist under {output_root}. "
            "Pass --overwrite to replace only its train/validation/test directories."
        )
    if args.overwrite:
        for partition_path in partition_paths.values():
            if partition_path.is_symlink():
                raise ValueError(f"Refusing to replace symlink: {partition_path}")
            if partition_path.is_dir():
                shutil.rmtree(partition_path)

    archive_size = archive_path.stat().st_size
    archive_hash = sha256_file(archive_path)
    training_groups, test_groups, dataset_version = inspect_archive(archive_path)
    rng = random.Random(args.seed)

    selections: dict[str, dict[str, dict[str, list[ZipInfo]]]] = {
        partition: {category: {} for category in CLASS_NAMES}
        for partition in ("train", "validation", "test")
    }
    for category in CLASS_NAMES:
        selected_training = select_groups(
            training_groups[category],
            TRAINING_IMAGE_TARGET,
            rng,
        )
        training_selection, validation_selection = split_training_groups(
            selected_training,
            rng,
        )
        selected_test = select_groups(
            test_groups[category],
            OFFICIAL_TEST_IMAGE_TARGET,
            rng,
        )
        selections["train"][category] = training_selection
        selections["validation"][category] = validation_selection
        selections["test"][category] = {
            source_name: [info for _, info in infos]
            for source_name, infos in selected_test.items()
        }

    counts = {
        partition: {category: 0 for category in CLASS_NAMES}
        for partition in ("train", "validation", "test")
    }
    extracted_size = 0
    with ZipFile(archive_path) as archive:
        for partition in ("train", "validation", "test"):
            for category in CLASS_NAMES:
                for source_name in sorted(
                    selections[partition][category], key=str.casefold
                ):
                    infos = selections[partition][category][source_name]
                    for info in infos:
                        extracted_size += write_selected_image(
                            archive,
                            info,
                            partition_paths[partition] / category,
                            source_name,
                        )
                        counts[partition][category] += 1

    for partition, category_counts in counts.items():
        for category, count in category_counts.items():
            if count <= 0:
                raise RuntimeError(f"No selected images for {category} in {partition}.")

    write_class_mapping(
        MAPPING_PATH,
        training_groups,
        test_groups,
        counts,
        args.seed,
        args.source_revision,
    )
    write_dataset_info(
        INFO_PATH,
        archive_path,
        archive_size,
        archive_hash,
        extracted_size,
        counts,
        training_groups,
        test_groups,
        args.seed,
        args.source_revision,
        dataset_version,
        args.remove_archive_after_success,
    )

    print("Selected image counts by broad class and partition:")
    print(
        f"{'Class':<14} {'Training':>10} {'Validation':>12} "
        f"{'Official test':>15} {'Total':>10}"
    )
    for category in CLASS_NAMES:
        values = [
            counts[partition][category]
            for partition in ("train", "validation", "test")
        ]
        print(
            f"{category:<14} {values[0]:>10} {values[1]:>12} "
            f"{values[2]:>15} {sum(values):>10}"
        )
    totals = {
        partition: sum(counts[partition].values())
        for partition in ("train", "validation", "test")
    }
    print(
        f"{'TOTAL':<14} {totals['train']:>10} {totals['validation']:>12} "
        f"{totals['test']:>15} {sum(totals.values()):>10}"
    )
    print(f"Downloaded archive size: {archive_size:,} bytes")
    print(f"Extracted selected image size: {extracted_size:,} bytes")
    print(f"Archive SHA-256: {archive_hash}")
    print(f"Seed: {args.seed}; validation fraction: {VALIDATION_FRACTION:.0%}")
    print(f"Class mapping: {MAPPING_PATH}")
    print(f"Dataset information: {INFO_PATH}")

    if args.remove_archive_after_success:
        archive_path.unlink()
        print(f"Removed downloaded archive after successful preparation: {archive_path}")


if __name__ == "__main__":
    main()
