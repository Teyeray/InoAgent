from typing import Any, Literal

from pydantic import BaseModel

from inoagent.blackboard import ExperimentPlan


class GateResult(BaseModel):
    allowed: bool
    reasons: list[str]


def pre_submit_gate(
    plan: ExperimentPlan,
    *,
    kernel_ids: set[str],
    example_names: set[str],
) -> GateResult:
    reasons: list[str] = []
    if plan.kernel_id not in kernel_ids:
        reasons.append(f"Unknown kernel_id: {plan.kernel_id!r}.")
    if not 1 <= len(plan.example_structure_names) <= 8:
        reasons.append(f"Candidate count must be 1..8, got {len(plan.example_structure_names)}.")
    unknown_examples = [name for name in plan.example_structure_names if name not in example_names]
    if unknown_examples:
        reasons.append(f"Unknown example structures: {unknown_examples}.")
    if plan.backend == "sevennet" and not plan.model_id:
        reasons.append("backend='sevennet' requires model_id.")
    return GateResult(allowed=not reasons, reasons=reasons)


def verdict_gate(batch_summary: dict[str, Any]) -> tuple[Literal["proceed", "replan"], list[str]]:
    reasons: list[str] = []
    status = batch_summary.get("status")
    if status != "completed":
        reasons.append(f"Batch status is {status!r} (exit_code={batch_summary.get('exit_code')}).")

    for cand in batch_summary.get("candidates", []):
        idx = cand.get("idx")
        cand_status = cand.get("status")
        if cand_status != "succeeded":
            reasons.append(
                f"Candidate {idx} status is {cand_status!r}: {cand.get('error_message') or ''}".strip()
            )
            continue
        summary = cand.get("summary") or {}
        for qc in summary.get("quality_checks") or []:
            if qc.get("status") == "failed":
                reasons.append(f"Candidate {idx} quality check {qc.get('check_id')!r} failed: {qc.get('message')}")

    return ("proceed" if not reasons else "replan"), reasons
