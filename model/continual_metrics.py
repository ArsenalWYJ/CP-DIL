"""Paper-defined continual metrics computed from target-level F1 matrices."""

import json
from pathlib import Path

import numpy as np


def _finite(values):
    return all(np.isfinite(float(value)) for value in values)


def _baseline_value(random_baselines, domain_id):
    if random_baselines is None:
        return None
    value = random_baselines.get(domain_id, random_baselines.get(str(domain_id)))
    if value is None or not np.isfinite(float(value)):
        return None
    return float(value)


def compute_continual_metrics(f1_matrix, stage=None, random_baselines=None):
    """Compute Avg.F1, FOR, BWT, and FWT using the paper's equations.

    Rows are checkpoints after each incremental stage and columns are test
    domains. ``R[d - 1, d]`` is therefore the pre-training score on domain
    ``d`` used by FWT. Missing required cells produce ``None`` instead of a
    partial average.
    """

    matrix = np.asarray(f1_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("f1_matrix must be a square two-dimensional array")
    if matrix.shape[0] == 0:
        raise ValueError("f1_matrix must contain at least one domain")

    final_stage = matrix.shape[0] - 1 if stage is None else int(stage)
    if final_stage < 0 or final_stage >= matrix.shape[0]:
        raise ValueError("stage is outside the F1 matrix")

    current_values = [matrix[final_stage, did] for did in range(final_stage + 1)]
    average_f1 = float(np.mean(current_values)) if _finite(current_values) else None

    forgetting_by_domain = {}
    bwt_by_domain = {}
    forgetting_terms = []
    bwt_terms = []
    for did in range(final_stage):
        current = matrix[final_stage, did]
        prior = matrix[did:final_stage, did]
        if np.isfinite(current) and prior.size > 0 and np.all(np.isfinite(prior)):
            forgetting = float(np.max(prior) - current)
            forgetting_by_domain[did] = forgetting
            forgetting_terms.append(forgetting)
        else:
            forgetting_by_domain[did] = None

        diagonal = matrix[did, did]
        if np.isfinite(current) and np.isfinite(diagonal):
            bwt = float(current - diagonal)
            bwt_by_domain[did] = bwt
            bwt_terms.append(bwt)
        else:
            bwt_by_domain[did] = None

    expected_transfer_terms = final_stage
    average_forgetting = (
        float(np.mean(forgetting_terms))
        if expected_transfer_terms > 0 and len(forgetting_terms) == expected_transfer_terms
        else None
    )
    backward_transfer = (
        float(np.mean(bwt_terms))
        if expected_transfer_terms > 0 and len(bwt_terms) == expected_transfer_terms
        else None
    )

    fwt_by_domain = {}
    fwt_terms = []
    for did in range(1, final_stage + 1):
        pretraining_score = matrix[did - 1, did]
        baseline = _baseline_value(random_baselines, did)
        if np.isfinite(pretraining_score) and baseline is not None:
            term = float(pretraining_score - baseline)
            fwt_by_domain[did] = term
            fwt_terms.append(term)
        else:
            fwt_by_domain[did] = None

    forward_transfer = (
        float(np.mean(fwt_terms))
        if expected_transfer_terms > 0 and len(fwt_terms) == expected_transfer_terms
        else None
    )

    return {
        "stage": final_stage,
        "average_f1": average_f1,
        "average_forgetting": average_forgetting,
        "backward_transfer": backward_transfer,
        "forward_transfer": forward_transfer,
        "forgetting_by_domain": forgetting_by_domain,
        "bwt_by_domain": bwt_by_domain,
        "fwt_by_domain": fwt_by_domain,
    }


def load_random_init_baselines(path, seed=None):
    """Load ``b_d`` target-level F1 values produced by the FWT utility."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    requested_seed = None if seed is None else int(seed)
    baselines = {}

    for item in payload.get("results", []):
        item_seed = item.get("seed", payload.get("seed"))
        if requested_seed is not None and item_seed is not None:
            if int(item_seed) != requested_seed:
                continue
        if "fixed_F1_obj" not in item:
            continue
        baselines[int(item["domain_id"])] = float(item["fixed_F1_obj"])

    if not baselines and requested_seed is None:
        for item in payload.get("summary_by_domain", []):
            if "fixed_F1_obj_mean" in item:
                baselines[int(item["domain_id"])] = float(item["fixed_F1_obj_mean"])

    if not baselines:
        raise ValueError(
            "random-baseline JSON contains no fixed_F1_obj values for the requested seed"
        )
    return baselines
