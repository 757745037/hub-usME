"""
FAQ 检索工具：把 week8 训练好的 BiEncoder 接成 Agent 的一个工具。

这个文件是 Step 2 的核心，它要回答一个课程里没直接讲的问题：
  **「模型的输出」怎么变成「工具的输出」？**

四个关键决策，都对应 week9 笔记里的概念：

1. 只编码问题、不编码答案
   FAQ 检索匹配的是「用户这句话」和「库里那条问法」，
   答案是被取出来的内容，不参与相似度。编码答案会让长文本稀释语义。

2. top1 低于阈值 → error_type="empty"，而不是 exec_error
   这正是 05 层「查不到」与「接口坏了」必须分开的那条规则：
   empty 在告诉模型「库里没有，别硬套」；exec_error 在说「工具出故障了，可以重试」。
   把 empty 写成 exec_error，模型会去重试一个永远不会有结果的查询。

3. 后端跑在独立子进程里
   week8 和 week9 都有叫 `common` / `service` 的包，同进程内 Python 只认一个，
   实测报 `No module named 'service.match_service'`。
   划进程边界是最彻底的解法，代价只是一次 JSON 序列化——
   这正是 week9 里 CLI / MCP 两条链存在的理由。

4. 降级必须写进返回内容
   week8 的 MatchService 找不到模型时会退回字符 Jaccard（零依赖兜底）。
   这个降级对业务是好事，对 Agent 是陷阱：模型会把字面匹配结果当成语义匹配结果，
   一本正经地答错。所以降级时要在 observation 里明确写「当前不可信，必须说明」。
   —— 静默降级比崩溃更危险，05 层讲过，这里给了它一个真实用例。

分工：检索与模型全部在 faq_worker.py（复用 week8 的 MatchService），
本文件只做「工具层胶水」：进程管理、阈值判定、给模型看的文案。
"""

import asyncio
import atexit
import json
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = HERE / "faq_worker.py"
FAQ_PATH = HERE / "faq_data.json"

MAX_K = 5            # 一次最多返回几条，防止模型要 20 条把上下文塞满
MAX_QUERY_LEN = 100  # query 太长就截断，FAQ 问句本来就短
BOOT_TIMEOUT = 180   # 首次启动要 import torch + 加载权重，给足时间

FAQ_SPEC = {
    "type": "function",
    "function": {
        "name": "faq_search",
        "description": (
            "在客服 FAQ 知识库里检索标准问答。\n"
            "凡是问「能不能 / 怎么弄 / 多久 / 多少钱 / 有什么影响」这类已有标准答案的问题，先用它，"
            "不要靠自己的记忆回答——政策、时限、金额这类信息你必须查。\n"
            "库只覆盖购物售后与支付（退货、退款、换货、运费、发票、优惠券、积分、分期、"
            "额度、逾期、物流、价保、预售、密码、客服、投诉）。\n"
            "如果返回 error_type=empty，说明库里没有相近条目：如实告诉用户查不到，"
            "不要把相近条目的答案当成答案。\n"
            "不要用它做数学计算（用 calc），也不要用它查股价、新闻。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "用户的问法，尽量保留原话里的关键词，如「退款多久到账」。",
                },
                "k": {
                    "type": "integer",
                    "description": f"返回条数，默认 3，最多 {MAX_K}。不确定时用默认值即可。",
                },
            },
            "required": ["query"],
        },
    },
}

FAQ_META = json.loads(FAQ_PATH.read_text(encoding="utf-8"))["meta"]
FAQ_UPDATED = FAQ_META["updated"]

# ---------------------------------------------------------------- 后端进程管理

_proc: subprocess.Popen | None = None
_lock = threading.Lock()        # 一条 stdin 不能同时被两个请求写
_boot_error = ""                # 启动失败后记住原因，避免每次都重试一遍慢路径


def _shutdown() -> None:
    global _proc
    p, _proc = _proc, None
    if p is None or p.poll() is not None:
        return
    try:
        p.stdin.write('{"cmd":"quit"}\n')
        p.stdin.flush()
        p.wait(timeout=5)
    except Exception:
        p.kill()


atexit.register(_shutdown)


def _boot() -> tuple[subprocess.Popen, dict]:
    """
    启动后端（只启动一次）。返回 (进程, 就绪信息)。

    先用 --check 做一次快速预检：只 import 依赖、看 checkpoint 在不在，
    不加载权重。这样"缺 transformers"这类错误会带着完整 stderr 报出来，
    而不是变成一句"进程没响应"。
    """
    global _proc, _boot_error
    if _proc is not None and _proc.poll() is None:
        return _proc, {"model": "reused"}
    if _boot_error:
        raise RuntimeError(_boot_error)

    chk = subprocess.run([str(_py()), str(WORKER), "--check"],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=BOOT_TIMEOUT)
    if chk.returncode != 0 or "CHECK_OK" not in (chk.stdout or ""):
        _boot_error = ((chk.stderr or "") + (chk.stdout or "")).strip() or "预检失败"
        raise RuntimeError(_boot_error)

    p = subprocess.Popen(
        [str(_py()), str(WORKER)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    ready = p.stdout.readline()          # 阻塞等就绪信号
    if not ready:
        err = ""
        try:
            err = (p.stderr.read() or "").strip()
        except Exception:
            pass
        _boot_error = f"后端启动后无就绪信号。{err[:300]}"
        raise RuntimeError(_boot_error)

    _proc = p
    return p, json.loads(ready)


def _py() -> str:
    """用当前解释器启动子进程：venv 里装了什么，后端就用什么。"""
    import sys
    return sys.executable


def _request(payload: dict) -> dict:
    """一次请求-响应。进程死了就把状态清掉，下次调用会重新启动。"""
    global _proc
    with _lock:
        proc, _ = _boot()
        try:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except Exception as e:
            _proc = None
            raise RuntimeError(f"与后端通信失败：{type(e).__name__}: {e}") from e

        if not line:
            _proc = None
            raise RuntimeError("后端进程无响应（可能已退出）")
        return json.loads(line)


# ---------------------------------------------------------------- 工具入口

def _done(ok, content, error_type=None, data=None, t0=None) -> dict:
    return {
        "ok": ok,
        "content": content,
        "error_type": error_type,
        "latency_ms": int((time.perf_counter() - t0) * 1000) if t0 else 0,
        "data": data,
    }


def faq_search(query: str, k: int = 3) -> dict:
    """
    检索 FAQ。永不抛异常，失败也返回结构化结果。

    返回的 content 是**给模型看的提示词**，不是给人看的日志：
    要说清「命中了什么 / 有多确定 / 下一步怎么办」。
    """
    t0 = time.perf_counter()
    q = (query or "").strip()

    if not q:
        return _done(False,
                     "【FAQ 检索·参数错误】query 不能为空。"
                     "下一步：把用户的问题原话填进去，如 query='退款多久到账'。",
                     "exec_error", t0=t0)
    if len(q) > MAX_QUERY_LEN:
        q = q[:MAX_QUERY_LEN]

    try:
        k = int(k)
    except (TypeError, ValueError):
        k = 3
    k = max(1, min(k, MAX_K))

    try:
        resp = _request({"query": q, "k": k})
    except Exception as e:
        return _done(False,
                     f"【FAQ 检索·不可用】知识库后端无法访问：{e}。"
                     "下一步：本次会话不要再用 faq_search，"
                     "如实告诉用户查询功能不可用，不要凭记忆编政策。",
                     "exec_error", t0=t0)

    if not resp.get("ok"):
        return _done(False,
                     f"【FAQ 检索·后端错误】{resp.get('error')}。"
                     "下一步：如实告诉用户检索失败，不要编造政策。",
                     "exec_error", t0=t0)

    results = resp.get("results") or []
    if not results:
        return _done(False,
                     "【FAQ 检索·空库】知识库当前没有可检索条目。"
                     "下一步：如实告诉用户查不到，不要编造政策。",
                     "empty", t0=t0)

    threshold = float(resp.get("threshold") or 0.88)
    degraded = bool(resp.get("degraded"))
    n_corpus = int(resp.get("corpus_size") or 0)
    hits = [r for r in results if r["score"] >= threshold]

    # 降级提示必须在模型能看见的地方，且要说清后果
    degrade_note = ""
    if degraded:
        degrade_note = (
            f"\n⚠ 当前检索为字符匹配兜底（模型未加载：{resp.get('degrade_reason')}）。"
            "相似度不可信、结果可能答非所问。"
            "你必须在这条回答里明确说明「知识库检索暂不可用」，不要把它当成准确答案。"
        )

    if not hits:
        top = results[0]
        return _done(False,
                     f"【FAQ 检索·无匹配】「{q}」在 {n_corpus} 条 FAQ 里没有相近条目："
                     f"最高相似度 {top['score']:.4f}（条目 {top['id']}），低于阈值 {threshold:.2f}。\n"
                     f"原因：知识库只覆盖购物售后与支付，不含其他业务。\n"
                     "下一步：如实告诉用户知识库里没有这个问题，可以建议转人工客服；"
                     "不要把相近条目的答案当成答案，也不要补充库里没写的政策。" + degrade_note,
                     "empty",
                     data={"query": q, "top_score": top["score"], "threshold": threshold,
                           "degraded": degraded},
                     t0=t0)

    lines = []
    for i, r in enumerate(hits, 1):
        lines.append(f"{i}. [{r['id']}] 相似度 {r['score']:.4f}\n"
                     f"   问：{r['question']}\n"
                     f"   答：{r['answer']}")

    content = (
        f"【FAQ 检索】「{q}」命中 {len(hits)} 条（库 {n_corpus} 条，阈值 {threshold:.2f}）\n"
        + "\n".join(lines) + "\n"
        f"来源：客服 FAQ 库 · 更新于 {FAQ_UPDATED}\n"
        "注意：答案以库里原文为准，政策里的天数、金额直接引用，不要自行改动或补充；"
        "如果第一条其实没回答问题，如实说库里查不到。"
        + degrade_note
    )
    return _done(True, content, None,
                 data={"query": q,
                       "hits": [{"id": r["id"], "score": r["score"]} for r in hits],
                       "threshold": threshold, "degraded": degraded},
                 t0=t0)


async def faq_search_async(query: str, k: int = 3) -> dict:
    """
    异步包装。

    为什么要 to_thread：子进程的 read/write 是阻塞的，
    直接在事件循环里等会把整个循环卡住 —— 一旦并发处理多个请求，
    其他人就得排队等这一次检索返回。丢到线程池是标准解法。
    """
    return await asyncio.to_thread(faq_search, query, k)


# ---------------------------------------------------------------- 自测

if __name__ == "__main__":
    import sys as _sys

    probes = [
        ("退款几天能到账", "应命中 F02"),
        ("发票怎么开", "应命中 F08"),
        ("花呗逾期了会怎么样", "库内但属意图级改写，模型认不出（已知边界）"),
        ("怎么申请专利", "库外·结构像 F08，应被阈值拦住"),
        ("帮我算 1234 乘 5678", "库外·该给 calc"),
    ]

    print("启动后端 …")
    p, info = _boot()
    print(f"就绪：{info}")
    if "--probe" in _sys.argv:
        for q, note in probes:
            r = faq_search(q)
            flag = "HIT  " if r["ok"] else (r["error_type"] or "").upper()
            top = ""
            d = r["data"] or {}
            if d.get("hits"):
                top = f"top1={d['hits'][0]['id']} {d['hits'][0]['score']:.4f}"
            elif "top_score" in d:
                top = f"top_score={d['top_score']:.4f}"
            print(f"[{flag:<5}] {q:<20} {top:<24} {note}")
        raise SystemExit(0)

    r = faq_search("退款几天能到账")
    print("\n--- 命中样例 ---\n" + r["content"])
    r2 = faq_search("怎么申请专利")
    print("\n--- 无匹配样例 ---\n" + r2["content"])
