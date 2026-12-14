"""
极简 .env 加载器：只做一件事——把 .env 里的 KEY=VALUE 填进 os.environ。

为什么不装 python-dotenv：
  这个作业要求「零额外依赖可跑」。三十行能解决的事，不该让老师多跑一次 pip。

三条原则：
  1. 已存在的环境变量不覆盖 —— 临时 set 的优先级最高，方便调试时换 key 而不改文件；
  2. 空值不写入 —— .env 里写 `LLM_API_KEY=` 等于「还没填」，保持"未配置"语义；
  3. 任何情况下都不打印 key 的内容，只报长度 —— 日志、截图、录屏都不会漏。

用法：
    import env_loader
    env_loader.load()            # 静默加载

    python env_loader.py         # 检查当前配置状态（不显示 key）
"""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 依次尝试：作业目录 → week9/code → week9 根目录。
# 放在多个位置是为了让 `python run.py` 和 `python eval_run.py` 都能就地跑通。
_CANDIDATES = (
    HERE / ".env",
    HERE.parent / "code" / ".env",
    HERE.parent / ".env",
)

KEY_NAMES = ("LLM_API_KEY", "DEEPSEEK_API_KEY")


def _unquote(v: str) -> str:
    """去掉包裹引号；无引号时允许行尾 ` # 注释`。"""
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    cut = v.find(" #")
    return v[:cut].strip() if cut != -1 else v


def load(verbose: bool = False) -> dict:
    """
    读取 .env，返回本次实际写入的键值（不含已存在的）。

    注意用 utf-8-sig：Windows 记事本存 UTF-8 会带 BOM，
    不剥掉的话第一个键名会变成 `\ufeffLLM_API_KEY`，症状是"明明填了却读不到"。
    """
    path = next((p for p in _CANDIDATES if p.is_file()), None)
    if path is None:
        if verbose:
            print(f"未找到 .env（找过：{', '.join(str(p) for p in _CANDIDATES)}）")
        return {}

    loaded: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("export "):
            s = s[7:].lstrip()
        if "=" not in s:
            continue
        name, value = s.split("=", 1)
        name, value = name.strip(), _unquote(value)
        if not name or not value:
            continue                      # 空值 = 还没填，跳过
        if os.environ.get(name):
            continue                      # 已有就不覆盖
        os.environ[name] = value
        loaded[name] = value

    if verbose:
        print(f"已加载 {path}（写入 {len(loaded)} 项）")
    return loaded


def _describe(name: str) -> str:
    """
    只报「有没有 / 多长 / 前缀对不对」，绝不回显内容。

    前缀 sk- 是公开约定（各家都是这个开头），不算泄露；
    长度能帮你确认「是不是只粘了一半」——这是最常见的填错方式。
    """
    value = os.environ.get(name) or ""
    if not value:
        return "未配置"
    hint = "sk- 前缀正常" if value.startswith("sk-") else "注意：不以 sk- 开头"
    return f"已配置 · 长度 {len(value)} · {hint}"


def require() -> str:
    """取 key；没有就给出可直接照做的提示后退出，而不是抛一个难懂的 401。"""
    load()
    for name in KEY_NAMES:
        if os.environ.get(name):
            return os.environ[name]
    raise SystemExit(
        "\n[未配置 API Key]\n"
        f"  请打开：{HERE / '.env'}\n"
        "  把这一行填完整（不要加引号，不要留空格）：\n"
        "      LLM_API_KEY=你的key\n"
        "  保存后重新运行即可。这个文件已被 .gitignore 排除，提交作业时不会被带上。\n"
    )


if __name__ == "__main__":
    print("环境变量检查（不显示 key 内容）\n" + "-" * 46)
    load(verbose=True)
    for n in KEY_NAMES + ("LLM_BASE_URL", "LLM_MODEL"):
        print(f"  {n:<16} {_describe(n) if n in KEY_NAMES else (os.environ.get(n) or '(用默认值)')}")
    print("-" * 46)
    ok = any(os.environ.get(n) for n in KEY_NAMES)
    print("结论：" + ("可以跑 run.py / eval_run.py" if ok else "还缺 key，先填 .env"))
