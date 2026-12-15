from pathlib import Path

from inoagent.blackboard import Blackboard, ExperimentPlan
from inoagent.gates import pre_submit_gate, verdict_gate
from inoagent.lab_client import InoLabClient
from inoagent.settings import Settings


def test_pre_submit_gate_validation() -> None:
    valid_plan = ExperimentPlan(
        hypothesis="EMT can relax perturbed Cu supercell.",
        kernel_id="mlff_relax",
        backend="emt",
        example_structure_names=["cu_fcc_perturbed"],
        parameters={"backend": "emt", "fmax": 0.05},
    )
    res = pre_submit_gate(
        valid_plan,
        kernel_ids={"mlff_relax"},
        example_names={"cu_fcc_perturbed", "si_diamond"},
    )
    assert res.allowed is True
    assert res.reasons == []

    bad_kernel = valid_plan.model_copy(update={"kernel_id": "missing_kernel"})
    assert pre_submit_gate(bad_kernel, kernel_ids={"mlff_relax"}, example_names={"cu_fcc_perturbed"}).allowed is False

    too_many = valid_plan.model_copy(update={"example_structure_names": ["cu_fcc_perturbed"] * 9})
    assert pre_submit_gate(too_many, kernel_ids={"mlff_relax"}, example_names={"cu_fcc_perturbed"}).allowed is False

    bad_sevennet = valid_plan.model_copy(update={"backend": "sevennet", "model_id": None})
    assert pre_submit_gate(bad_sevennet, kernel_ids={"mlff_relax"}, example_names={"cu_fcc_perturbed"}).allowed is False


def test_verdict_gate_with_real_inolab_summaries() -> None:
    settings = Settings()
    with InoLabClient(settings.inolab_url) as client:
        examples = {item["name"]: item["structure"] for item in client.list_example_structures()}
        cu = examples["cu_fcc_perturbed"]

        # 1. 充分步数应收敛并放行 (proceed)
        ok_sub = client.submit_batch(
            kernel_id="mlff_relax",
            payloads=[{"structure": cu, "backend": "emt", "fmax": 0.05, "max_steps": 60}],
        )
        ok_summary = client.await_batch_brief(ok_sub["batch_id"], timeout_seconds=25.0)
        assert ok_summary["status"] == "completed"
        decision, reasons = verdict_gate(ok_summary)
        assert decision == "proceed"
        assert reasons == []

        # 2. 仅 1 步且极小阈值应触发 force_converged failed，Verdict Gate 要求 replan
        fail_sub = client.submit_batch(
            kernel_id="mlff_relax",
            payloads=[{"structure": cu, "backend": "emt", "fmax": 1e-6, "max_steps": 1}],
        )
        fail_summary = client.await_batch_brief(fail_sub["batch_id"], timeout_seconds=25.0)
        assert fail_summary["status"] == "completed"
        decision_fail, reasons_fail = verdict_gate(fail_summary)
        assert decision_fail == "replan"
        assert any("force_converged" in r for r in reasons_fail)


def test_blackboard_persistence() -> None:
    work_dir = Path(__file__).resolve().parent / ".pytest_work" / "bb"
    board = Blackboard(question="Test question", batch_ids=["b1"])
    saved = board.save(work_dir)
    assert saved.is_file()
    loaded = Blackboard.model_validate_json(saved.read_text(encoding="utf-8"))
    assert loaded.session_id == board.session_id
    assert loaded.batch_ids == ["b1"]
    saved.unlink()
