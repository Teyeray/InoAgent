import argparse
import sys

from inoagent.mcp_server import run_stdio
from inoagent.workflow import run_workflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inoagent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="执行五阶段科研工作流。")
    run_parser.add_argument("question")
    run_parser.add_argument("--yes", action="store_true", help="跳过提交前人工确认。")

    subparsers.add_parser("mcp", help="启动 stdio MCP 服务。")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "mcp":
        run_stdio()
        return 0
    if args.command == "run":
        board = run_workflow(args.question, auto_confirm=bool(args.yes))
        return 0 if board.stage == "done" else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
