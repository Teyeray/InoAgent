import json

from inoagent.agents import (
    AgentDeps,
    build_operator_agent,
    build_pi_agent,
    build_reviewer_agent,
)
from inoagent.blackboard import Blackboard
from inoagent.gates import pre_submit_gate, verdict_gate
from inoagent.lab_client import InoLabClient
from inoagent.settings import Settings


def run_workflow(
    question: str,
    *,
    settings: Settings | None = None,
    auto_confirm: bool = False,
) -> Blackboard:
    cfg = settings or Settings()
    board = Blackboard(question=question)
    board.save(cfg.runs_root)

    pi_agent = build_pi_agent(cfg)
    operator_agent = build_operator_agent(cfg)
    reviewer_agent = build_reviewer_agent(cfg)

    with InoLabClient(cfg.inolab_url) as client:
        deps = AgentDeps(client=client)
        feedback: str | None = None

        while True:
            # 1. PI Agent 生成实验规划
            board.stage = "pi"
            board.save(cfg.runs_root)
            print("[1/5 PI] Generating experiment plan...")
            prompt = question if feedback is None else f"{question}\n\nReplan feedback:\n{feedback}"
            pi_res = pi_agent.run_sync(prompt, deps=deps)
            plan = pi_res.output
            board.hypothesis = plan.hypothesis
            board.plan = plan
            board.save(cfg.runs_root)

            # 2. Pre-Submit Gate 确定性检查与人工确认
            board.stage = "pre_submit"
            board.save(cfg.runs_root)
            kernel_ids = {k["kernel_id"] for k in client.list_kernels()}
            example_names = {e["name"] for e in client.list_example_structures()}
            gate = pre_submit_gate(plan, kernel_ids=kernel_ids, example_names=example_names)
            print(f"[2/5 Pre-Submit Gate] allowed={gate.allowed} plan={plan.model_dump_json()}")
            if not gate.allowed:
                if board.replan_count < 2:
                    board.replan_count += 1
                    feedback = "; ".join(gate.reasons)
                    continue
                board.stage = "aborted"
                board.review = f"Pre-Submit Gate rejected plan: {'; '.join(gate.reasons)}"
                board.save(cfg.runs_root)
                return board

            if not auto_confirm:
                answer = input("Submit batch to InoLab? [y/N]: ").strip().lower()
                if answer != "y":
                    board.stage = "aborted"
                    board.review = "Submission cancelled by user."
                    board.save(cfg.runs_root)
                    return board

            # 3. Operator Agent 提交并等待批次
            board.stage = "operator"
            board.save(cfg.runs_root)
            print("[3/5 Operator] Submitting batch...")
            op_res = operator_agent.run_sync(
                f"Execute approved plan:\n{plan.model_dump_json(indent=2)}",
                deps=deps,
            )
            batch_id = op_res.output.strip()
            board.batch_ids.append(batch_id)
            board.save(cfg.runs_root)

            summary = client.await_batch_brief(batch_id, timeout_seconds=25.0)
            while summary["status"] in ("pending", "running"):
                summary = client.await_batch_brief(batch_id, timeout_seconds=25.0)

            # 4. Verdict Gate 确定性裁决
            board.stage = "verdict"
            board.metrics[batch_id] = summary["counts"]
            board.save(cfg.runs_root)
            decision, reasons = verdict_gate(summary)
            print(f"[4/5 Verdict Gate] batch={batch_id} decision={decision} reasons={reasons}")
            if decision == "replan" and board.replan_count < 2:
                board.replan_count += 1
                feedback = "; ".join(reasons)
                continue

            # 5. Reviewer Agent 写入分析结论
            board.stage = "reviewer"
            board.save(cfg.runs_root)
            print("[5/5 Reviewer] Analyzing results...")
            review_res = reviewer_agent.run_sync(
                f"Question: {question}\n"
                f"Plan: {plan.model_dump_json()}\n"
                f"Batch summary: {json.dumps(summary, ensure_ascii=False)}"
            )
            board.review = review_res.output
            board.stage = "done"
            board.save(cfg.runs_root)
            print(f"[Done] {board.review}")
            return board
