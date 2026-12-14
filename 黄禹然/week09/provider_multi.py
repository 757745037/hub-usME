"""
双工具 Provider：calc + faq_search，共用同一个循环。

和 provider.py 的关系：
  provider.py   只暴露 calc，是 Step 1 的最小闭环，保留下来做对照（单工具基线）；
  本文件       暴露两个工具，是 Step 2 的形态。

两者都只是「实现 ToolProvider 的两个方法」，循环一行都不用改——
这正是 week9 04 层那句话：Agent 的循环逻辑与工具的接入方式无关。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEEK9_CODE = HERE.parent / "code"
for _p in (str(HERE), str(WEEK9_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.react import Emit, run_agent  # noqa: E402

import prompts                               # noqa: E402
import tools_registry                        # noqa: E402

# 换成与工具集匹配的 prompt。必须在 run_agent 之前生效。
# 不改这一行，模型会说"我可以查实时行情"——而这里并没有行情工具。
prompts.install()


class MultiProvider:
    """暴露注册表里的全部工具。加工具不用改这个类。"""

    name = "calc+faq"

    def openai_tools(self) -> list[dict]:
        return tools_registry.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        return await tools_registry.dispatch(tool_name, args)


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    """
    max_steps 默认给 8（比 calc-only 的 6 多 2 步）。

    因为双工具会多出「先查 FAQ 发现不够、再算一下」这类组合，
    L2 的编排题天然比单工具长。给太少会频繁触发强制收尾，
    那测的就不是模型能力，而是步数预算。
    """
    return await run_agent(question, MultiProvider(), max_steps=max_steps, emit=emit)


if __name__ == "__main__":
    import asyncio
    import json

    p = MultiProvider()
    print("暴露的工具:", [t["function"]["name"] for t in p.openai_tools()])
    print("dispatch 直连:", asyncio.run(p.call("calc", {"expression": "2**10"}))["content"])
    print("未知工具兜底:", json.dumps(asyncio.run(p.call("x", {})), ensure_ascii=False)[:80])
