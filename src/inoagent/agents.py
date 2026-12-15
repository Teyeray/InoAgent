from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider

from inoagent.blackboard import ExperimentPlan
from inoagent.lab_client import InoLabClient
from inoagent.settings import Settings


@dataclass(frozen=True, slots=True)
class AgentDeps:
    client: InoLabClient


def _build_model(settings: Settings) -> OpenAIChatModel:
    if not settings.deepseek_api_key.strip():
        raise RuntimeError("DEEPSEEK_API_KEY is empty; set it in .env before running LLM agents.")
    return OpenAIChatModel(
        settings.inoagent_model,
        provider=DeepSeekProvider(api_key=settings.deepseek_api_key),
    )


def build_pi_agent(settings: Settings) -> Agent[AgentDeps, ExperimentPlan]:
    agent = Agent(
        _build_model(settings),
        deps_type=AgentDeps,
        output_type=ExperimentPlan,
        instructions=(
            "You are the PI Agent. Inspect available kernels, models, and example structures "
            "using your read-only tools, then design a minimal valid ExperimentPlan. "
            "For backend='emt', set model_id=None and omit model_id/model_sha256 from parameters. "
            "For backend='sevennet', choose an available model_id from list_models."
        ),
    )

    @agent.tool
    def list_capabilities(ctx: RunContext[AgentDeps]) -> list[dict[str, Any]]:
        return [
            {
                "kernel_id": k["kernel_id"],
                "description": k["description"],
                "input_schema": k["input_schema"],
            }
            for k in ctx.deps.client.list_kernels()
        ]

    @agent.tool
    def list_models(ctx: RunContext[AgentDeps]) -> list[dict[str, Any]]:
        return ctx.deps.client.list_models()

    @agent.tool
    def list_example_structures(ctx: RunContext[AgentDeps]) -> list[dict[str, Any]]:
        return [
            {"name": item["name"], "label": item["label"], "n_atoms": item["n_atoms"]}
            for item in ctx.deps.client.list_example_structures()
        ]

    return agent


def build_operator_agent(settings: Settings) -> Agent[AgentDeps, str]:
    agent = Agent(
        _build_model(settings),
        deps_type=AgentDeps,
        output_type=str,
        instructions=(
            "You are the Operator Agent. Call submit_batch with the approved ExperimentPlan, "
            "then call await_batch_brief until the batch finishes or 25s elapses, "
            "and return ONLY the exact batch_id string."
        ),
    )

    @agent.tool
    def submit_batch(
        ctx: RunContext[AgentDeps],
        kernel_id: str,
        example_structure_names: list[str],
        parameters: dict[str, Any],
        model_id: str | None = None,
    ) -> dict[str, Any]:
        examples = {item["name"]: item["structure"] for item in ctx.deps.client.list_example_structures()}
        payloads = [{**parameters, "structure": examples[name]} for name in example_structure_names]
        return ctx.deps.client.submit_batch(kernel_id=kernel_id, payloads=payloads, model_id=model_id)

    @agent.tool
    def await_batch_brief(ctx: RunContext[AgentDeps], batch_id: str) -> dict[str, Any]:
        return ctx.deps.client.await_batch_brief(batch_id, timeout_seconds=25.0)

    return agent


def build_reviewer_agent(settings: Settings) -> Agent[None, str]:
    return Agent(
        _build_model(settings),
        output_type=str,
        instructions=(
            "You are the Reviewer Agent. Analyze the experiment hypothesis, batch summary metrics, "
            "and quality checks, and write a concise scientific review in Chinese."
        ),
    )
