"""
单题运行入口：跑一次 Agent，打印轨迹和最终答案。

用法：
    1. 先在 .env 里填 LLM_API_KEY（只填这一次，之后都不用再 set）
    2. python run.py "123456789 乘以 987654321 等于多少？"
       python run.py --mode multi "退款多久到账？顺便算下 1234*5678"

  --mode calc   只给计算器（Step 1 的形态，默认）
  --mode multi  给计算器 + FAQ 检索（Step 2 的形态）

两个模式共用同一段循环代码（harness/react.py），差别只在 Provider——
这就是「换 Provider 不换循环」的最小可运行证据。

换服务商时在 .env 里加 LLM_BASE_URL / LLM_MODEL 即可，不用改代码。
"""

import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import env_loader  # noqa: E402  必须在 provider 之前：把 .env 填进 os.environ

env_loader.load()

DEFAULT_Q = "123456789 乘以 987654321 等于多少？只回答数字。"


def show(event: dict) -> None:
    """把循环事件打印成人能看懂的样子。"""
    t = event.get("type")
    if t == "start":
        print(f"\n[开始] 模式={event.get('mode')} 工具清单={event.get('tools')}")
    elif t == "tool_start":
        print(f"  → 调用 {event.get('tool')}({event.get('args')})")
    elif t == "step":
        s = event.get("step") or {}
        flag = "OK" if s.get("ok") else f"FAIL({s.get('error_type')})"
        obs = str(s.get("observation") or "").replace("\n", " ")[:90]
        print(f"  ← [{flag}] {obs}")
    elif t == "final":
        print("\n[最终答案]")
        print((event.get("trajectory") or {}).get("final_answer", ""))


def main() -> int:
    argv = sys.argv[1:]
    mode = "calc"
    if "--mode" in argv:
        i = argv.index("--mode")
        if i + 1 >= len(argv):
            print("--mode 需要参数：calc 或 multi")
            return 2
        mode = argv[i + 1]
        del argv[i:i + 2]

    q = " ".join(argv).strip() or DEFAULT_Q

    if mode == "calc":
        from provider import run as run_agent_fn
        max_steps = 6
    elif mode == "multi":
        from provider_multi import run as run_agent_fn
        max_steps = 8      # 双工具的组合题天然更长，见 provider_multi.py 的说明
    else:
        print(f"未知模式：{mode}（可选 calc / multi）")
        return 2

    env_loader.require()      # 没有 key 就在这里停住，报一句能照做的提示

    try:
        traj = asyncio.run(run_agent_fn(q, emit=show, max_steps=max_steps))
    except Exception as e:
        print(f"\n[运行失败] {type(e).__name__}: {e}")
        print("检查：.env 里的 LLM_API_KEY 是否有效、网络是否可达、模型名是否正确。")
        return 1

    d = traj.to_dict()
    print(f"\n[统计] 步数={d['step_count']} 失败步={d['error_count']} 耗时={d['total_ms']}ms")
    print("[轨迹]")
    print(json.dumps(d["steps"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
