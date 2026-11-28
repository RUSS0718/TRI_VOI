from typing import List, Sequence, Tuple


# Ordered canonical 12 unique (dataset, generalist_model) evaluation suites for IJCAI 2027.
#Tuple layout: (canonical_label, dataset_id, generalist_model_id, is_deterministic_specialist)
CANONICAL_12_SUITES: List[Tuple[str, str, str, bool]] = [
    ("v1-Clean / Qwen3.5", "v1-Clean", "Qwen/Qwen3.5-35B-A3B", False),
    ("v1-Noisy / Qwen3.5", "v1-Noisy", "Qwen/Qwen3.5-35B-A3B", False),
    ("v2 / Qwen3.5", "v2", "Qwen/Qwen3.5-35B-A3B", False),
    ("v2 / DeepSeek-V3.2", "v2", "deepseek-ai/DeepSeek-V3.2", False),
    ("v2 / Hy4-preview", "v2", "tencent/Hy4-preview", False),
    ("Public-Tri / Qwen3.5", "Public-Tri", "Qwen/Qwen3.5-35B-A3B", False),
    ("Public-Tri / DeepSeek-V3.2", "Public-Tri", "deepseek-ai/DeepSeek-V3.2", False),
    ("v3 / Qwen3.5", "v3", "Qwen/Qwen3.5-35B-A3B", False),
    ("v3 / DeepSeek-V3.2", "v3", "deepseek-ai/DeepSeek-V3.2", False),
    ("MediQ-Holdout / Q3.5->RealDS", "MediQ-Holdout", "Qwen/Qwen3.5-35B-A3B", True),
    ("MediQ-Test-Disjoint Setup A (Q3.5->RealDS)", "MediQ-Test-Disjoint", "Qwen/Qwen3.5-35B-A3B", True),
    ("MediQ-Test-Disjoint Setup B (DeepSeek-V3.2)", "MediQ-Test-Disjoint", "deepseek-ai/DeepSeek-V3.2", False),
]

CANONICAL_12_LABELS: List[str] = [row[0] for row in CANONICAL_12_SUITES]


def assert_canonical_12_unique(labels: Sequence[str]) -> None:
    """Assert an evaluation summary covers the exact 12 deduplicated canonical suites."""
    if len(labels) != 12:
        raise AssertionError(f"Expected 12 canonical unique suites, got {len(labels)}: {list(labels)}")
    if len(set(labels)) != 12:
        raise AssertionError(f"Duplicate suite labels detected: {list(labels)}")
    if set(labels) != set(CANONICAL_12_LABELS):
        missing = sorted(set(CANONICAL_12_LABELS) - set(labels))
        extra = sorted(set(labels) - set(CANONICAL_12_LABELS))
        raise AssertionError(f"Suite set mismatch vs CANONICAL_12_LABELS | missing={missing} | extra={extra}")
    if "Public-Tri / DeepSeek-V3.2" not in labels:
        raise AssertionError("Required suite 'Public-Tri / DeepSeek-V3.2' missing from canonical suites.")
    pairs = {(ds, mod) for _, ds, mod, _ in CANONICAL_12_SUITES}
    if len(pairs) != 12:
        raise AssertionError("CANONICAL_12_SUITES contains duplicate (dataset, generalist_model) pairs.")
