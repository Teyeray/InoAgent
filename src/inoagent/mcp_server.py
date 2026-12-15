from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from inoagent.lab_client import InoLabClient
from inoagent.settings import Settings

mcp = MCPServer("inoagent")


def _client() -> InoLabClient:
    return InoLabClient(Settings().inolab_url)


@mcp.tool()
def list_capabilities() -> list[dict[str, Any]]:
    """列出 InoLab 可用的计算算子及输入 Schema。"""
    with _client() as client:
        kernels = client.list_kernels()
    return [
        {
            "kernel_id": k["kernel_id"],
            "version": k["version"],
            "category": k["category"],
            "description": k["description"],
            "summary_fields": k["summary_fields"],
            "supports_chunking": k["supports_chunking"],
            "max_chunk_size": k["max_chunk_size"],
            "input_schema": k["input_schema"],
        }
        for k in kernels
    ]


@mcp.tool()
def list_models() -> list[dict[str, Any]]:
    """列出 InoLab 已登记的可用模型权重。"""
    with _client() as client:
        return client.list_models()


@mcp.tool()
def list_example_structures() -> list[dict[str, Any]]:
    """列出可用的示例晶体结构名称与原子数（不返回完整结构 JSON）。"""
    with _client() as client:
        examples = client.list_example_structures()
    return [
        {"name": item["name"], "label": item["label"], "n_atoms": item["n_atoms"]}
        for item in examples
    ]


@mcp.tool()
def submit_batch(
    kernel_id: str,
    example_structure_names: list[str],
    parameters: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """按示例结构名称组装载荷并向 InoLab 提交计算批次。"""
    with _client() as client:
        examples = {item["name"]: item["structure"] for item in client.list_example_structures()}
        unknown = [name for name in example_structure_names if name not in examples]
        if unknown:
            raise ToolError(f"Unknown example structure names: {unknown}")
        base_params = dict(parameters or {})
        payloads = [{**base_params, "structure": examples[name]} for name in example_structure_names]
        return client.submit_batch(kernel_id=kernel_id, payloads=payloads, model_id=model_id)


@mcp.tool()
def await_batch_brief(batch_id: str, timeout_seconds: float = 25.0) -> dict[str, Any]:
    """等待指定批次完成（单次最长等待 25 秒）并返回摘要。"""
    with _client() as client:
        return client.await_batch_brief(batch_id, timeout_seconds=timeout_seconds)


@mcp.tool()
def get_batch_summary(batch_id: str) -> dict[str, Any]:
    """查询指定批次的状态与候选摘要。"""
    with _client() as client:
        return client.get_batch_summary(batch_id)


@mcp.tool()
def cancel_batch(batch_id: str) -> dict[str, Any]:
    """取消正在等待或运行中的批次。"""
    with _client() as client:
        return client.cancel_batch(batch_id)


def run_stdio() -> None:
    mcp.run(transport="stdio")
