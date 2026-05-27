"""包级命令行入口。

当前只提供版本查询能力，后续可在这里挂载更完整的 `ccks-rag` 子命令。
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ccks-rag")
    parser.add_argument("--version", action="store_true", help="显示版本号并退出")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.version:
        from ccks_rag import __version__

        print(__version__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
