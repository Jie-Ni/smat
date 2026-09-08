"""Selected SMAT-R protocol references; separate from the historical execution path."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class TaskIdentity:
    immutable_id: str
    native_subject: str


@dataclass(frozen=True)
class ConfidenceObservation:
    confidence: object
    correctness: int
    normal_completion: bool = True
    valid_json: bool = True


def _nonnegative_integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _json_bytes(values: list[object]) -> bytes:
    return json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def largest_remainder_quotas(
    subject_counts: Mapping[str, int], sample_size: int = 100
) -> dict[str, int]:
    """Allocate proportional quotas, breaking equal remainders by UTF-8 subject bytes."""
    _nonnegative_integer(sample_size, "sample_size")
    for subject, count in subject_counts.items():
        if not isinstance(subject, str):
            raise ValueError("Every native subject must be a string")
        _nonnegative_integer(count, "subject count")
    total = sum(subject_counts.values())
    if total == 0 or sample_size > total:
        raise ValueError("Positive population size and sample_size <= population are required")
    subjects = sorted(subject_counts, key=lambda subject: subject.encode("utf-8"))
    quotients = {subject: sample_size * subject_counts[subject] // total for subject in subjects}
    priority = sorted(
        subjects,
        key=lambda subject: (
            -(sample_size * subject_counts[subject] % total),
            subject.encode("utf-8"),
        ),
    )
    for subject in priority[: sample_size - sum(quotients.values())]:
        quotients[subject] += 1
    return quotients


def acquisition_digest(dataset: str, immutable_id: str) -> bytes:
    """Hash the unnormalized strings using the exact acquisition JSON serialization."""
    if not isinstance(dataset, str) or not isinstance(immutable_id, str):
        raise ValueError("Dataset and immutable identifier must be strings")
    return hashlib.sha256(_json_bytes(["SMAT-R-acquisition-v1", dataset, immutable_id])).digest()


def select_acquisition_tasks(
    dataset: str, tasks: Sequence[TaskIdentity]
) -> tuple[TaskIdentity, ...]:
    """Select exactly 100 tasks; returned canonical order is not an evaluation permutation."""
    if dataset not in {"MATH-500", "GPQA-main"}:
        raise ValueError("Dataset must be MATH-500 or GPQA-main")
    if len(tasks) < 100:
        raise ValueError("At least 100 tasks are required")
    identifiers: set[str] = set()
    for task in tasks:
        if not isinstance(task.immutable_id, str) or not isinstance(task.native_subject, str):
            raise ValueError("Every task needs immutable string ID and native-subject string")
        if task.immutable_id in identifiers:
            raise ValueError("Duplicate immutable identifier")
        identifiers.add(task.immutable_id)
    quotas = largest_remainder_quotas(Counter(task.native_subject for task in tasks))
    selected: list[TaskIdentity] = []
    for subject, quota in quotas.items():
        candidates = [task for task in tasks if task.native_subject == subject]
        candidates.sort(
            key=lambda task: (
                acquisition_digest(dataset, task.immutable_id),
                task.immutable_id.encode("utf-8"),
            )
        )
        selected.extend(candidates[:quota])
    return tuple(selected)


def weighted_pav_confidence_map(
    counts: Sequence[int], correct: Sequence[int]
) -> tuple[Fraction, ...]:
    """Fit five exact weighted PAV values, interpolate unsupported grades, then clip."""
    if len(counts) != 5 or len(correct) != 5:
        raise ValueError("Exactly five grade counts and five correct counts are required")
    blocks: list[tuple[list[int], int, int]] = []
    for grade, (count, successes) in enumerate(zip(counts, correct)):
        _nonnegative_integer(count, "count")
        _nonnegative_integer(successes, "correct count")
        if successes > count:
            raise ValueError("Correct count exceeds support")
        if count:
            blocks.append(([grade], count, successes))
            while len(blocks) > 1:
                left, right = blocks[-2:]
                if Fraction(left[2], left[1]) <= Fraction(right[2], right[1]):
                    break
                blocks[-2:] = [(left[0] + right[0], left[1] + right[1], left[2] + right[2])]
    if not blocks:
        raise ValueError("Calibration aborted: no supported confidence grade")
    fitted = {
        grade: Fraction(successes, count) for grades, count, successes in blocks for grade in grades
    }
    supported = sorted(fitted)
    for grade in range(5):
        if grade in fitted:
            continue
        lower = [index for index in supported if index < grade]
        upper = [index for index in supported if index > grade]
        if not lower:
            fitted[grade] = fitted[upper[0]]
        elif not upper:
            fitted[grade] = fitted[lower[-1]]
        else:
            left, right = lower[-1], upper[0]
            fitted[grade] = fitted[left] + Fraction(grade - left, right - left) * (
                fitted[right] - fitted[left]
            )
    return tuple(min(Fraction(99, 100), max(Fraction(1, 100), fitted[g])) for g in range(5))


def latest_valid_confidence(
    observations: Sequence[ConfidenceObservation], window: int
) -> tuple[ConfidenceObservation, ...]:
    """Window one source-bin's ordered released records before filtering; never backfill."""
    if type(window) is not int or window <= 0:
        raise ValueError("Window must be a positive integer")
    result: list[ConfidenceObservation] = []
    for observation in observations[-window:]:
        operational_y(True, observation.correctness)
        grade = observation.confidence
        if (
            observation.normal_completion is True
            and observation.valid_json is True
            and type(grade) is int
            and 1 <= grade <= 5
        ):
            result.append(observation)
    return tuple(result)


def operational_y(validity: bool | int, raw: bool | int) -> int:
    """Keep the raw scorer decision separate from its protocol-validity mask."""
    for value in (validity, raw):
        if type(value) not in (bool, int) or value not in (0, 1):
            raise ValueError("Validity and raw scorer decision must be binary")
    return int(validity) * int(raw)
