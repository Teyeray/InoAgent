import json
import os
import sys
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from inoagent.settings import Settings


def _parse_tool_result(res: Any) -> Any:
    if res.structured_content is not None and "result" in res.structured_content:
        return res.structured_content["result"]
    if res.structured_content is not None:
        return res.structured_content
    text = res.content[0].text
    return json.loads(text)


@pytest.mark.anyio
async def test_mcp_stdio_capabilities_and_emt_batch() -> None:
    settings = Settings()
    env = dict(os.environ)
    env["INOLAB_URL"] = settings.inolab_url

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "inoagent.cli", "mcp"],
        env=env,
    )

    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        tool_names = {t.name for t in tools.tools}
        assert {
            "list_capabilities",
            "list_models",
            "list_example_structures",
            "submit_batch",
            "await_batch_brief",
            "get_batch_summary",
            "cancel_batch",
        }.issubset(tool_names)

        caps = _parse_tool_result(await session.call_tool("list_capabilities", {}))
        assert any(item["kernel_id"] == "mlff_relax" for item in caps)

        examples = _parse_tool_result(await session.call_tool("list_example_structures", {}))
        assert len(examples) == 3
        assert all("structure" not in item for item in examples)

        submitted = _parse_tool_result(
            await session.call_tool(
                "submit_batch",
                {
                    "kernel_id": "mlff_relax",
                    "example_structure_names": ["cu_fcc_perturbed"],
                    "parameters": {"backend": "emt", "max_steps": 40},
                },
            )
        )
        batch_id = submitted["batch_id"]

        summary = _parse_tool_result(
            await session.call_tool(
                "await_batch_brief",
                {"batch_id": batch_id, "timeout_seconds": 25.0},
            )
        )
        assert summary["status"] == "completed"
        assert summary["counts"]["succeeded"] == 1
