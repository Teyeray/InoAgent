from inoagent.settings import Settings
from inoagent.workflow import run_workflow


def test_end_to_end_llm_workflow() -> None:
    settings = Settings()
    assert settings.deepseek_api_key.strip(), "DEEPSEEK_API_KEY must be set in .env for LLM test."
    board = run_workflow(
        "用 EMT 后端对 cu_fcc_perturbed 示例结构做几何弛豫，检查原子受力是否收敛。",
        settings=settings,
        auto_confirm=True,
    )
    assert board.stage == "done"
    assert len(board.batch_ids) >= 1
    assert board.review
