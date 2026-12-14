"""
FAQ 检索后端：常驻子进程，通过 stdin/stdout 上的「一行一个 JSON」提供服务。

为什么必须分成进程（这是本作业最容易踩的坑，也是 week9 CLI/MCP 两节讲的道理）：

  week8 与 week9 的代码里都有叫 `common` 和 `service` 的包。
  Python 的包名是全局唯一的：一旦 week9 的 `common` 进了 sys.modules，
  无论你把 week8 的目录插到 sys.path 第几位，`import service` 都会命中的是
  **已经缓存的那个**。实测就是 `No module named 'service.match_service'`
  （父包找到了，但那是 week9 的 service，里面没有这个模块）。

  两种解法：
    A. 改包名 / 复制代码 —— 破坏"复用 week8 成果"这件事；
    B. 划进程边界 —— 两个进程各有各的 sys.modules，天然互不干扰。

  选 B。而且它顺便把课程里的结论落到了实处：
  跨进程是消除依赖冲突最彻底的手段，代价是一次序列化 + 一条协议。
  这正是 week9 里「三种接法共用一套 dispatch」中 CLI / MCP 两条链的本质。

协议（NDJSON，一行一个 JSON）：
  启动     → 输出 {"ready": true, ...}   然后进入循环
  请求     → {"query": "...", "k": 3}
  成功     → {"ok": true, "results": [...], "threshold": 0.88, "degraded": false, ...}
  失败     → {"ok": false, "error": "..."}

自检（不启动服务，跑完就退出）：
  python faq_worker.py --check
"""

import contextlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # 同机多份 OpenMP

HERE = Path(__file__).resolve().parent
WEEK8_CODE = HERE.parents[1] / "week8-文本匹配" / "code"
CKPT = WEEK8_CODE / "outputs" / "checkpoints" / "biencoder_cosine_roberta_lcqmc_best.pt"
FAQ_PATH = HERE / "faq_data.json"

sys.path.insert(0, str(WEEK8_CODE))


def _load_svc():
    from service.match_service import MatchService

    faqs = json.loads(FAQ_PATH.read_text(encoding="utf-8"))["faqs"]
    svc = MatchService(ckpt_path=str(CKPT), use_faiss=False)
    # 文档只有问题：答案是被取出的内容，不参与相似度计算
    svc.set_documents([{"id": f["id"], "text": f["question"]} for f in faqs])
    return svc, {f["id"]: f for f in faqs}, len(faqs)


def _respond(svc, faqs, n_corpus, query, k):
    hits = svc.search(query, k=k)
    return {
        "ok": True,
        "results": [
            {"id": h["id"], "score": h["score"],
             "question": faqs[h["id"]]["question"], "answer": faqs[h["id"]]["answer"]}
            for h in hits
        ],
        "threshold": float(svc.threshold or 0.88),
        "degraded": bool(svc.degraded),
        "degrade_reason": svc.degrade_reason,
        "model": svc.model_name,
        "corpus_size": n_corpus,
    }


def main() -> int:
    # Windows 下子进程的 stdin/stdout 默认按本地编码（cp936）解码，
    # 不做这一步，中文 query 到后端就成乱码了。协议统一用 UTF-8。
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")

    if "--check" in sys.argv:
        # 只验依赖与文件是否齐备，不加载权重（快，用来在启动前报清楚错误）
        try:
            import torch                        # noqa: F401
            import transformers                 # noqa: F401
            from service.match_service import MatchService   # noqa: F401
        except Exception as e:
            print(f"CHECK_FAILED {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        if not CKPT.exists():
            print(f"CHECK_FAILED checkpoint 不存在：{CKPT}", file=sys.stderr)
            return 1
        print("CHECK_OK")
        return 0

    # 加载期间模型会往 stdout 打参数量之类的信息，会污染 NDJSON 协议。
    # 把这段的 stdout 临时改到 stderr，协议流里就只剩 JSON 了。
    with contextlib.redirect_stdout(sys.stderr):
        svc, faqs, n_corpus = _load_svc()

    # 就绪信号：客户端读到这一行才认为后端可用
    print(json.dumps({"ready": True, "model": svc.model_name,
                      "degraded": svc.degraded, "corpus_size": n_corpus},
                     ensure_ascii=False), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            print(json.dumps({"ok": False, "error": f"请求不是合法 JSON：{e}"},
                             ensure_ascii=False), flush=True)
            continue

        if req.get("cmd") == "quit":
            break

        query = str(req.get("query") or "").strip()
        try:
            k = int(req.get("k", 3))
        except (TypeError, ValueError):
            k = 3

        try:
            resp = _respond(svc, faqs, n_corpus, query, max(1, min(k, 20)))
        except Exception as e:
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}

        print(json.dumps(resp, ensure_ascii=False), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
