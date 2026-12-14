"""
工具注册表：两个工具、一份清单、一个入口。

这个文件是 week9 04 层 "TOOL_IMPLS + dispatch" 结构在作业里的复现——
课程里六个工具怎么接进同一个循环，这里就两个工具怎么接进同一个循环。

为什么必须走这一层，而不是让 Provider 自己 if/else：
  1. 清单只有一份（TOOL_SPECS）。加工具只改这里，Provider 和循环都不用动；
  2. 执行只有一个入口（dispatch）。参数校验、异常兜底、错误分型都写一次；
  3. 换一种接法（CLI / MCP）时，改的是"怎么把请求送进 dispatch"，不是工具本身。

一个反例（作业里刻意避开的）：
  如果 Provider.call 里写
      if name == "calc": return calc(args["expression"])
      elif name == "faq_search": return faq_search(args["query"])
  那么每加一个工具就要改 Provider，三种接法就要改三处，
  week9 讲的 M×N 问题（M 种接法 × N 个工具）就回来了。
"""

import asyncio

from calc_tool import CALC_SPEC, calc
from faq_tool import FAQ_SPEC, faq_search_async

# 唯一的工具清单
TOOL_SPECS = [CALC_SPEC, FAQ_SPEC]

# 唯一的实现映射。键 = 暴露给模型的名字，值 = 函数对象
TOOL_IMPLS = {
    "calc": calc,                    # 同步
    "faq_search": faq_search_async,  # 异步（内部丢线程池，避免阻塞事件循环）
}


def get_specs() -> list[dict]:
    """返回 openai tools 格式的清单。Provider.openai_tools() 直接返回它。"""
    return TOOL_SPECS


def tool_names() -> list[str]:
    return [s["function"]["name"] for s in TOOL_SPECS]


def _err(content: str, error_type: str = "exec_error") -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": 0, "data": None}


async def dispatch(name: str, args: dict) -> dict:
    """
    查表 → 执行 → 兜底。三件事，一个入口。

    永不抛异常：任何失败都变成 {ok: False, error_type, content}。
    这是 05 层的核心要求——循环里抛异常，整条轨迹就断了，
    模型连"发生了什么"都看不到，更没法自我修正。
    """
    fn = TOOL_IMPLS.get(name)
    if fn is None:
        return _err(f"【未知工具】没有名为 `{name}` 的工具。"
                    f"当前可用：{', '.join(tool_names())}。"
                    "下一步：只调用清单里列出的工具。")

    args = args or {}
    if not isinstance(args, dict):
        return _err(f"【参数格式错误】`{name}` 的参数必须是 JSON 对象，收到 {type(args).__name__}。")

    try:
        # 字典解包：参数名必须与函数签名逐字一致。
        # 这就是 week9 里 CLI 那条链要把 --from 映射成 from_currency 的原因——
        # 名字对不上，解包会抛 TypeError。
        if asyncio.iscoroutinefunction(fn):
            return await fn(**args)
        return fn(**args)
    except TypeError as e:
        return _err(
            f"【参数名不匹配】调用 `{name}` 时参数对不上：{e}。"
            f"下一步：严格按 schema 里的参数名传参，{name} 需要 "
            f"{TOOL_SPECS[tool_names().index(name)]['function']['parameters']['required']}。"
        )
    except Exception as e:
        return _err(f"【工具异常】`{name}` 执行失败：{type(e).__name__}: {e}。"
                    "下一步：换参数或换工具；仍失败就如实告诉用户，不要编造结果。")


if __name__ == "__main__":
    print("注册的工具：", tool_names())
    print("\n清单摘要：")
    for s in get_specs():
        f = s["function"]
        print(f"  - {f['name']}: {f['description'].splitlines()[0]}")
        print(f"    参数: {list(f['parameters']['properties'])} 必填={f['parameters']['required']}")

    print("\n--- dispatch 兜底测试 ---")
    print("未知工具:", asyncio.run(dispatch("no_such_tool", {}))["content"][:50])
    print("参数名错:", asyncio.run(dispatch("calc", {"expr": "1+1"}))["content"][:60])
    print("正常调用:", asyncio.run(dispatch("calc", {"expression": "1+1"}))["content"])
