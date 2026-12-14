"""
自定义 Provider：只暴露一个 calc 工具。

关键点：**循环、回填、收尾全部复用 week9 的 `run_agent`，一行没改。**
这直接验证了 04 层的结论——换工具只需要换 `openai_tools()` 和 `call()` 两个方法。

    openai_tools() → 给清单（只读，不执行）
    call()         → 执行一次（唯一动手处）
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEEK9_CODE = HERE.parent / "code"          # week9-Agent与工具/code
for _p in (str(HERE), str(WEEK9_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.react import Emit, run_agent          # noqa: E402
from calc_tool import CALC_SPEC, calc              # noqa: E402

import prompts                                     # noqa: E402

# week9 的默认 prompt 是投研助手（会承诺"我可以查行情"），与单工具能力不符。
# 换成只描述 calc 的版本，避免模型承诺做不到的事。
prompts.install_calc_only()


class CalcProvider:
    """ToolProvider 契约的两个方法，其余全部继承 week9 的循环。"""

    name = "calc"

    def openai_tools(self) -> list[dict]:
        return [CALC_SPEC]

    async def call(self, tool_name: str, args: dict) -> dict:
        if tool_name != "calc":
            return {
                "ok": False,
                "content": f"本 Agent 只提供 calc，收到 {tool_name}",
                "error_type": "exec_error",
                "latency_ms": 0,
                "data": None,
            }
        return calc(args.get("expression", ""))


async def run(question: str, emit: Emit | None = None, max_steps: int = 6):
    return await run_agent(question, CalcProvider(), max_steps=max_steps, emit=emit)
