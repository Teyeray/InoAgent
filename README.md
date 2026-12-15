# InoAgent

多智能体科研编排与对外统一 MCP 网关，通过 HTTP 与 `InoLab-v2` 协作，不引入重型科学计算依赖。

## 安装与配置

```bash
uv sync
cp .env.example .env
```

在 `.env` 中填写 `DEEPSEEK_API_KEY`，并确认 `INOLAB_URL` 指向运行中的 `InoLab-v2` 服务。

## 运行 MCP 服务（stdio）

```bash
uv run inoagent mcp
```

## 运行五阶段工作流

```bash
uv run inoagent run "用 EMT 对 Cu 扰动超胞做几何弛豫并检查受力是否收敛" --yes
```

## 测试

```bash
uv run pytest -q tests/test_gates.py tests/test_mcp_server.py
```

配置 `DEEPSEEK_API_KEY` 后可运行大模型端到端测试：

```bash
uv run pytest -q tests/test_workflow_llm.py
```
