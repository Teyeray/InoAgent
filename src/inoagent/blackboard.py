import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

type WorkflowStage = Literal[
    "pi",
    "pre_submit",
    "operator",
    "verdict",
    "reviewer",
    "done",
    "aborted",
]


class ExperimentPlan(BaseModel):
    hypothesis: str = Field(min_length=1)
    kernel_id: str = Field(min_length=1)
    backend: Literal["emt", "sevennet"]
    model_id: str | None = None
    example_structure_names: list[str] = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class Blackboard(BaseModel):
    # 控制面：记录研究问题、假设、规划、阶段进度与关键指标
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    question: str
    stage: WorkflowStage = "pi"
    hypothesis: str | None = None
    plan: ExperimentPlan | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    replan_count: int = 0
    review: str | None = None
    # 引用面：只存 InoLab 批次 ID，不复制大体积结构与数组
    batch_ids: list[str] = Field(default_factory=list)

    def save(self, runs_root: Path) -> Path:
        runs_root.mkdir(parents=True, exist_ok=True)
        target = runs_root / f"{self.session_id}.json"
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return target
