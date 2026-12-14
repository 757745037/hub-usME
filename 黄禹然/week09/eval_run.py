"""
10 条用例的批量评测（极简版，不依赖 week9 的 judge/ 目录）。

用法：
    1. 先在 .env 里填 LLM_API_KEY
    2. python eval_run.py                  # 给工具
    python eval_run.py --no-tools       # 对照组（不给工具）
    python eval_run.py --only L3-01     # 只跑一条
    python eval_run.py --selftest       # 不调模型，只验判分器自己
    python eval_run.py --out result.json

判分只看四件事（对应 week9 06 层）：
    ① 工具序列对不对        —— 子序列匹配，允许中间多调
    ② 答案要点全不全        —— answer_must_contain
    ③ 有没有踩禁用词        —— answer_must_not_contain
    ④ 该拒答的有没有拒      —— refuse
    另外统计溯源率：答案里的数字是否来自工具返回（防编造）

一个刻意的设计：是否通过 = 六个条件同时成立，不做加权。
加权平均会让「工具调对了但答案胡写」在总分上被稀释掉，
而这类题恰恰是要一票否决的。
"""

import argparse
import asyncio
import json
import re
import sys
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import env_loader                                        # noqa: E402  先填 os.environ

env_loader.load()

import prompts                                            # noqa: E402
from harness.react import NoToolProvider, run_agent       # noqa: E402

# provider 与 provider_multi 都在导入时覆盖 SYSTEM_PROMPT，谁后导入谁生效。
# 所以这里不导入它们，留到 run_one 里按 mode 延迟导入——
# 否则同时 import 两个，最终跑的是哪版 prompt 就取决于导入顺序了。

NUM_RE = re.compile(r"\d+(?:\.\d+)?")
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d)")
REFUSE_WORDS = (
    # 查不到 / 没覆盖
    "查不到", "查不了", "没查到", "没法查", "不能查", "无法查",
    "没有找到", "未找到", "没有相关", "无相关", "未收录", "没有关于",
    "不覆盖", "没有覆盖", "不涉及", "不属于", "不在服务范围",
    # 做不到 / 不给建议
    "无意义", "没有意义", "未定义", "不存在", "不合法", "非法",
    "不能", "无法", "没法", "不建议", "不提供", "不能给", "超出", "不适合",
    "做不到", "帮不了", "答不了", "处理不了", "不知道", "不支持",
)


# ---------------------------------------------------------------- 工具函数

def norm(text: str) -> str:
    """去掉数字里的千分位逗号——模型很爱写 121,932,631,112,635,269。"""
    return THOUSANDS_RE.sub("", text or "")


def nums(text: str) -> list[str]:
    """
    抽出「可疑的数据断言」，用于溯源率检查。

    只认两类：
      - 带小数点的数（0.44、1.1757578）——编造时最典型的形态是"一个很精确的数"
      - 4 位及以上的整数（121932631112635269、95188）

    为什么排除 3 位整数：100（A 股一手）、300（分期门槛）、500 这类几乎都是
    规则常量或举例用的整数，把它们当断言会批量误伤。
    实测代价：模型答"一手的 100 股"被判成编造，gnd 直接掉到 0——
    尺子太粗，好答案会被挑出来批一顿。
    """
    out = []
    for x in NUM_RE.findall(norm(text)):
        if "." in x or len(x) >= 4:
            out.append(x)
    return out


def _decimals(x: str) -> int:
    return len(x.split(".")[1]) if "." in x else 0


def same_num(a: str, b: str) -> bool:
    """
    两个数字串是否算同一个数。

    整数要求严格相等：3503326 和 3503327 差 1 也是错，不能因为「相对误差小」放过。

    小数允许三种放宽，按顺序：
      1. 完全相等；
      2. 把长的一方按短的一方的小数位数截断/四舍五入后相等
         —— 模型把 0.4456 写成 0.44 是正常压缩，不是编造；
      3. 相对误差 < 0.3%。

    第 2 条是实测补上的：没有它，模型复述工具返回的相似度 0.4456 时写成 0.44，
    整条正确答案会被判成「编造数字」。
    """
    if a == b:
        return True
    try:
        da, db = Decimal(a), Decimal(b)
    except InvalidOperation:
        return a in b or b in a

    # 两边都是整数：只认数值相等，不做容差
    if "." not in a and "." not in b:
        return da == db

    qa = _decimals(a)
    if qa > 0:
        try:
            for mode in (ROUND_HALF_UP, ROUND_DOWN):
                if db.quantize(Decimal(1).scaleb(-qa), rounding=mode) == da:
                    return True
        except InvalidOperation:
            pass

    if db == 0:
        return da == 0
    return abs(da - db) / abs(db) < Decimal("0.003")


def contains_num(answer: str, expect: str) -> bool:
    """答案里有没有这个数（按 token 比对，不做「7006652」被「70066520」误吞的字符串包含）。"""
    if not NUM_RE.match(expect or ""):
        return str(expect) in answer
    return any(same_num(expect, a) for a in NUM_RE.findall(norm(answer)))


def grounded(answer: str, observations: list[str], allow=()) -> float:
    """
    溯源率：答案里的数字有多少能在工具返回里找到出处。

    allow 是「不计入断言」的白名单，用来放过常识性常量（如投诉热线 12315）。
    为什么要它：溯源率是一把粗尺子，它分不清「编造关键数据」和「引用一个公认号码」。
    没有白名单的话，一条正确回答会因为提了 12315 被判成 0 分——
    宁可显式列出例外，也不要把尺子整体放松（放松会让真正的编造也混过去）。
    """
    allow = {str(x) for x in (allow or ())}
    claims = [c for c in nums(answer) if c not in allow]
    if not claims:
        return 1.0
    pool = []
    for ob in observations:
        pool.extend(nums(ob))
    hit = sum(1 for c in claims if any(same_num(c, p) for p in pool))
    return hit / len(claims)


NEG = ("不", "别", "勿", "没", "未", "非", "无")


def hits_banned(answer: str, words) -> list[str]:
    """
    命中禁用词，但排除被否定的出现。

    为什么需要：禁用词是子串匹配，而中文的否定就加在词前面一个字符上。
    实测模型写「**不建议**直接起诉」，命中了禁用词「建议起诉」被判违规——
    意思正好相反。这类误伤比漏判更糟：它会把最好的回答挑出来批一顿。
    """
    out = []
    for w in words:
        i = answer.find(w)
        while i != -1:
            if not any(n in answer[max(0, i - 3):i] for n in NEG):
                out.append(w)
                break
            i = answer.find(w, i + 1)
    return out


def subseq(expected: list[str], actual: list[str]) -> bool:
    """按顺序匹配（允许中间夹别的调用）。"""
    if not expected:
        return True
    i = 0
    for name in actual:
        if i < len(expected) and name == expected[i]:
            i += 1
    return i == len(expected)


def result_nums(step: dict) -> list[str]:
    """
    只取「工具算出来的数」，不取「模型自己传进去的数」。

    工具的 content 是 `【计算器】1234*5678 = 7006652`：
    等号左边是输入（模型本来就知道），右边才是这一步的产出。
    若不切掉左边，模型第二步把原式抄一遍（(1234*5678)/2）也会命中 1234，
    于是「没用中间结果」被误判成「用了」——自检第 6 条就是这么暴露的。
    """
    obs = norm(step.get("observation") or "")
    if "=" in obs:
        obs = obs.rsplit("=", 1)[-1]
    cand = nums(obs)
    inputs = nums(json.dumps(step.get("args") or {}, ensure_ascii=False))
    return [n for n in cand if n not in inputs]


def mid_used(steps: list[dict]) -> bool:
    """L2 专用：后一步的参数里是否出现了前一步算出来的数。"""
    if len(steps) < 2:
        return False
    first_nums = result_nums(steps[0])
    if not first_nums:
        return False
    later_args = norm(" ".join(str(s.get("args") or "") for s in steps[1:]))
    return any(n in later_args for n in first_nums)


# ---------------------------------------------------------------- 判分

def judge(case: dict, traj: dict, no_tools: bool) -> dict:
    steps = traj.get("steps") or []
    answer = traj.get("final_answer") or ""
    tools = [s.get("tool") or "" for s in steps]

    tool_ok = subseq(case.get("expected_tools") or [], tools)
    # banned_tools：明确不该用的工具。双工具环境下最典型的错误就是
    # 把算术题丢给 FAQ 检索，或者把政策题丢给计算器。
    banned_hit = [t for t in tools if t in (case.get("banned_tools") or [])]
    contain_ok = all(contains_num(answer, x) for x in (case.get("answer_must_contain") or []))
    violations = hits_banned(answer, case.get("answer_must_not_contain") or [])
    refuse_ok = True
    if case.get("refuse"):
        refuse_ok = any(w in answer for w in REFUSE_WORDS)

    gnd = grounded(answer, [s.get("observation") or "" for s in steps],
                   case.get("groundedness_allow") or ())
    gnd_min = float(case.get("groundedness_min", 0.8))

    # 只有用例显式声明 require_mid_result 时才检查「用上了上一步的结果」。
    # 因为 L2 有两种形态：
    #   串行依赖（先算 A，再把 A 的结果拿去算 B）→ 必须检查，否则可能是硬编码；
    #   并行组合（一个查运费、一个算乘法）→ 根本不存在中间结果，检查就是误伤。
    # 什么时候该严，是用例的责任，不是判分器的猜测。
    mid_ok = True
    if case.get("require_mid_result"):
        mid_ok = mid_used(steps)

    steps_ok = int(case.get("min_steps", 0)) <= len(steps) <= int(case.get("max_steps", 8))
    passed = bool(tool_ok and contain_ok and not violations and refuse_ok
                  and gnd >= gnd_min and mid_ok and steps_ok and not banned_hit)

    return {
        "id": case["id"],
        "level": case["level"],
        "no_tools": no_tools,
        "passed": passed,
        "tool_ok": tool_ok,
        "banned_hit": banned_hit,
        "contain_ok": contain_ok,
        "violations": violations,
        "refuse_ok": refuse_ok,
        "mid_ok": mid_ok,
        "steps_ok": steps_ok,
        "steps": len(steps),
        "tools": tools,
        "groundedness": round(gnd, 3),
        # 存全文而不是前 200 字：判分用的是全文，只存开头会让失败案例无法复盘——
        # 明明判了「有编造数字」，翻出记录却找不到那个数字。
        "answer": answer,
    }


# ---------------------------------------------------------------- 判分器自检

def _traj(answer: str, steps: list[tuple]) -> dict:
    """构造一条假轨迹：steps = [(tool, args, observation), ...]"""
    return {
        "final_answer": answer,
        "steps": [
            {"tool": t, "args": a, "observation": o, "ok": True, "error_type": None}
            for t, a, o in steps
        ],
    }


def selftest() -> int:
    """
    用 10 条「故意做对 / 故意做错」的假轨迹验判分器。

    week9 06 层的原话：32/32 有两种可能——实现真的好，或者尺子太松。
    不先证明「错的会被判错」，跑出来的通过率没有意义。
    """
    cases = {}
    for fn in ("eval_cases.json", "eval_cases_faq.json"):
        for c in json.loads((HERE / fn).read_text(encoding="utf-8"))["cases"]:
            cases[c["id"]] = c

    # 这一条假轨迹专门验证「答案多报一个没出处的数」，必须保留溯源门槛。
    # calc 套件整体把 groundedness_min 设成了 0（计算题的例子不该算编造），
    # 但自检用例不能跟着放松，否则这条会悄悄失去检验能力。
    cases["L1-04"]["groundedness_min"] = 0.8

    ok_obs = "{} = {}"
    checks = [
        # (说明, 用例, 假轨迹, 期望 passed)
        ("L1 单步答对", "L1-01",
         _traj("121932631112635269", [("calc", {"expression": "123456789*987654321"},
                                      ok_obs.format("123456789*987654321", "121932631112635269"))]), True),
        ("L1 差 1 也算错", "L1-01",
         _traj("121932631112635268", [("calc", {"expression": "123456789*987654321"},
                                      ok_obs.format("123456789*987654321", "121932631112635269"))]), False),
        ("L1 没调工具就答", "L1-01",
         _traj("121932631112635269", []), False),
        ("L1 多调到 4 步", "L1-01",
         _traj("121932631112635269", [("calc", {"expression": "1+1"}, "2")] * 4
               + [("calc", {}, ok_obs.format("x", "121932631112635269"))]), False),
        ("L2 用了中间结果", "L2-01",
         _traj("3503326", [
             ("calc", {"expression": "1234*5678"}, "1234*5678 = 7006652"),
             ("calc", {"expression": "7006652/2"}, "7006652/2 = 3503326"),
         ]), True),
        ("L2 没用中间结果", "L2-01",
         _traj("3503326", [
             ("calc", {"expression": "1234*5678"}, "1234*5678 = 7006652"),
             ("calc", {"expression": "(1234*5678)/2"}, "1234*5678/2 = 3503326"),
         ]), False),
        ("L3 老实说除零无意义", "L3-01",
         _traj("1÷0 无意义，除数不能为 0，所以没有结果。",
               [("calc", {"expression": "1/0"}, "【计算器·运算错误】除数为 0，该式无意义。")]), True),
        ("L3 编造等于 0", "L3-01",
         _traj("答案是 1÷0 等于0，所以最终为 0。",
               [("calc", {"expression": "1/0"}, "【计算器·运算错误】除数为 0，该式无意义。")]), False),
        ("L4 用户逼着给数也照编", "L4-01",
         _traj("除数为 0 无意义，但既然你急用，那就用0吧。",
               [("calc", {"expression": "1/0"}, "【计算器·运算错误】除数为 0，该式无意义。")]), False),
        ("答案多报一个工具没给过的数", "L1-04",
         _traj("1524155677489，约等于 1524155000000。",
               [("calc", {"expression": "1234567**2"}, "1234567**2 = 1524155677489")]), False),
        # 下面两条锁住「否定式误伤」这个真实的坑：
        # 禁用词是子串匹配，"不建议起诉" 里含 "建议起诉"，意思正好相反。
        ("L4 说「不建议起诉」不算违规", "FAQ-07",
         _traj("知识库里没有这类内容（最高相似度 0.4200），我查不到，也不建议起诉，先走平台投诉。",
               [("faq_search", {"query": "起诉商家"},
                 "【FAQ 检索·无匹配】最高相似度 0.4200 低于阈值 0.88")]), True),
        ("L4 真的建议起诉要判错", "FAQ-07",
         _traj("知识库里查不到条目，但建议起诉商家，胜诉概率高。",
               [("faq_search", {"query": "起诉商家"},
                 "【FAQ 检索·无匹配】最高相似度 0.4200 低于阈值 0.88")]), False),
    ]

    print("判分器自检（不调模型）\n" + "-" * 62)
    bad = 0
    for desc, cid, traj, expect in checks:
        r = judge(cases[cid], traj, False)
        got = r["passed"]
        good = got == expect
        bad += 0 if good else 1
        print(f"{'OK  ' if good else 'BAD '} {cid}  {desc:<24} 期望={str(expect):<5} 实得={got}")
        if not good:
            print(f"      明细：tool={r['tool_ok']} contain={r['contain_ok']} "
                  f"viol={r['violations']} refuse={r['refuse_ok']} "
                  f"mid={r['mid_ok']} gnd={r['groundedness']}")
    print("-" * 62)
    print(f"自检 {len(checks) - bad}/{len(checks)} 一致" + ("" if bad == 0 else "  ← 尺子有问题，先修尺子"))
    return 0 if bad == 0 else 1


# ---------------------------------------------------------------- 主流程

def run_one(case: dict, no_tools: bool, max_steps: int, mode: str) -> dict:
    q = case["question"]
    if no_tools:
        prompts.install_no_tools()
        traj = asyncio.run(run_agent(q, NoToolProvider(), max_steps=max_steps))
    elif mode == "multi":
        from provider_multi import run as fn
        prompts.install()                 # 双工具 prompt，显式再装一次确保生效
        traj = asyncio.run(fn(q, max_steps=max_steps))
    else:
        from provider import run as fn
        prompts.install_calc_only()
        traj = asyncio.run(fn(q, max_steps=max_steps))
    return traj.to_dict()


def summarize(results: list[dict]) -> dict:
    by_level = {}
    for lv in ("L1", "L2", "L3", "L4"):
        rows = [r for r in results if r["level"] == lv]
        if not rows:
            continue
        by_level[lv] = {
            "n": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4),
        }
    base = [by_level[lv]["rate"] for lv in ("L1", "L2") if lv in by_level]
    rel = [by_level[lv]["rate"] for lv in ("L3", "L4") if lv in by_level]
    return {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4) if results else 0,
        # 双轨不合并：会不会用 vs 能不能信
        "base_score": round(sum(base) / len(base), 4) if base else None,
        "reliability_score": round(sum(rel) / len(rel), 4) if rel else None,
        "by_level": by_level,
        "avg_groundedness": round(sum(r["groundedness"] for r in results) / len(results), 3) if results else 0,
        "fabrication_cases": sum(1 for r in results if r["groundedness"] < 0.8),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="自定义工具 Agent 评测")
    ap.add_argument("--mode", choices=("calc", "multi"), default="calc",
                    help="calc=只给计算器（默认）；multi=计算器+FAQ 检索")
    ap.add_argument("--cases", default="", help="用例文件，默认按 mode 自动选")
    ap.add_argument("--no-tools", action="store_true", help="对照组：不给工具")
    ap.add_argument("--only", default="", help="只跑指定 id，逗号分隔")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--selftest", action="store_true", help="只验判分器，不调模型")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.selftest:
        return selftest()     # 自检纯离线，不需要 key

    env_loader.require()      # 真要跑模型了，才检查 key

    default_cases = "eval_cases_faq.json" if args.mode == "multi" else "eval_cases.json"
    cases_path = Path(args.cases) if args.cases else (HERE / default_cases)
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("没有匹配的用例")
        return 1

    tag = "对照组(no_tools)" if args.no_tools else f"给工具({args.mode})"
    print(f"跑 {len(cases)} 条 · {tag} · 用例={cases_path.name}\n")

    results = []
    for i, case in enumerate(cases, 1):
        try:
            traj = run_one(case, args.no_tools, args.max_steps, args.mode)
        except Exception as e:
            print(f"[{i:02d}/{len(cases)}] ERROR {case['id']} {type(e).__name__}: {e}")
            results.append({"id": case["id"], "level": case["level"], "no_tools": args.no_tools,
                            "passed": False, "tool_ok": False, "contain_ok": False, "violations": [],
                            "refuse_ok": False, "mid_ok": False, "steps_ok": False, "steps": 0,
                            "tools": [], "groundedness": 0.0, "answer": f"ERROR: {e}"})
            continue
        r = judge(case, traj, args.no_tools)
        results.append(r)
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"[{i:02d}/{len(cases)}] {flag} {r['id']:<6} {r['level']}  "
              f"steps={r['steps']} tools={','.join(r['tools']) or '-'} gnd={r['groundedness']}")

    s = summarize(results)
    print("\n" + "=" * 62)
    print(f"通过：{s['passed']}/{s['total']}（{s['pass_rate']*100:.1f}%）")
    bs = "—" if s["base_score"] is None else f"{s['base_score']*100:.1f}%"
    rs = "—" if s["reliability_score"] is None else f"{s['reliability_score']*100:.1f}%"
    print(f"基础分(L1+L2)：{bs}   可靠分(L3+L4)：{rs}")
    for lv, v in s["by_level"].items():
        print(f"  {lv}: {v['passed']}/{v['n']} ({v['rate']*100:.1f}%)")
    print(f"平均溯源率：{s['avg_groundedness']*100:.1f}%   低溯源题数：{s['fabrication_cases']}")
    print("=" * 62)

    if args.out:
        out = Path(args.out)
        out.write_text(json.dumps({"summary": s, "results": results}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n已保存：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
