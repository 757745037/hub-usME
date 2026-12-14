"""
精确计算器工具：让模型"算得准"的那只手。

设计要点（全部对应 week9 笔记）：
  1. description 是给模型的提示词，必须写「何时用、何时别用」（4.2.1）
  2. 失败要分类型：语法错 / 参数错 / 运算错，混成一句模型就不知道该改什么（05 层）
  3. 返回值统一 {ok, content, error_type, latency_ms, data}，绝不抛异常（dispatch 的设计）
  4. 工具故意"笨"：只做算术，不猜语义。判断留给模型，否则你测的是工具而不是模型

用法：
    python calc_tool.py            # 跑内置自测（不需要 API key）
"""

import ast
import operator
import time

# ---------------------------------------------------------------- Schema

CALC_SPEC = {
    "type": "function",
    "function": {
        "name": "calc",
        "description": (
            "精确计算一个数学表达式，返回准确结果。\n"
            "凡是涉及大数乘法、多位小数、乘方、混合运算，必须用它，不要心算——"
            "你的心算在这些场景几乎一定出错，而一旦算错整段回答都不可信。\n"
            "只支持 + - * / % // ** 和括号；不支持变量、函数、阶乘、单位、等号。\n"
            "示例：calc('123456789*987654321')"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "纯数学表达式，如 (1234567**2)/3。不要带单位、等号、中文说明。",
                }
            },
            "required": ["expression"],
        },
    },
}

# ---------------------------------------------------------------- 求值

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

MAX_EXPR_LEN = 200
MAX_EXPONENT = 1000
MAX_DEPTH = 20


def _fmt(v) -> str:
    """数值展示：整数不带小数点，浮点最多 10 位有效数字（避免 0.30000000000000004）。"""
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e16:
            return str(int(v))
        return f"{v:.10g}"
    return str(v)


def _eval(node, depth: int = 0):
    if depth > MAX_DEPTH:
        raise ValueError("表达式嵌套过深")
    if isinstance(node, ast.Expression):
        return _eval(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("只支持数字常量")
        return node.value
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            base = _eval(node.left, depth + 1)
            exp = _eval(node.right, depth + 1)
            if isinstance(exp, (int, float)) and abs(exp) > MAX_EXPONENT:
                raise ValueError(f"指数过大（上限 {MAX_EXPONENT}），结果会超出可表示范围")
            return base ** exp
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的运算符 {type(node.op).__name__}")
        return op(_eval(node.left, depth + 1), _eval(node.right, depth + 1))
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise ValueError("不支持的一元运算")
        return op(_eval(node.operand, depth + 1))
    raise ValueError(f"不支持的语法 {type(node).__name__}")


# ---------------------------------------------------------------- 工具入口

def calc(expression: str) -> dict:
    """
    执行一次计算。永不抛异常，失败也返回结构化结果。

    返回的 content 是**给模型看的提示词**：说清「发生了什么 + 下一步怎么办」，
    这样模型下一轮能自己修正，而不是原样重试或编一个数。
    """
    t0 = time.perf_counter()

    def done(ok, content, error_type=None, data=None):
        return {
            "ok": ok,
            "content": content,
            "error_type": error_type,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": data,
        }

    raw = (expression or "").strip()
    if not raw:
        return done(False,
                    "【计算器·参数错误】expression 不能为空。"
                    "正确写法示例：calc('1+1')",
                    "exec_error")
    if len(raw) > MAX_EXPR_LEN:
        return done(False,
                    f"【计算器·参数错误】表达式过长（{len(raw)} 字符，上限 {MAX_EXPR_LEN}）。"
                    "下一步：拆成几步算，或只发必要的那一段。",
                    "exec_error")

    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError as e:
        return done(False,
                    f"【计算器·语法错误】`{raw}` 不是合法表达式（{e.msg}）。"
                    "下一步：改成纯算术式，如 1+2；不要带中文、等号或单位。",
                    "exec_error")

    try:
        value = _eval(tree)
    except ZeroDivisionError:
        return done(False,
                    "【计算器·运算失败】除数为零，该式在数学上无意义。"
                    "下一步：不要给出任何数字，如实说明它无意义。",
                    "exec_error")
    except ValueError as e:
        return done(False,
                    f"【计算器·运算失败】{e}。"
                    "下一步：缩小规模重试，或如实说明超出计算范围；不要猜一个数。",
                    "exec_error")
    except OverflowError:
        return done(False,
                    "【计算器·运算失败】结果超出可表示范围。"
                    "下一步：如实说明无法计算，不要编造。",
                    "exec_error")
    except Exception as e:  # 兜底：任何异常都不能打断循环
        return done(False,
                    f"【计算器·异常】{type(e).__name__}: {e}",
                    "exec_error")

    if isinstance(value, complex):
        return done(False,
                    "【计算器·运算失败】结果是复数，本工具只支持实数。",
                    "exec_error")

    out = _fmt(value)
    return done(True,
                f"【计算器】{raw} = {out}",
                None,
                {"expression": raw, "value": value, "display": out})


# ---------------------------------------------------------------- 自测

if __name__ == "__main__":
    cases = [
        ("123456789*987654321", True, "121932631112635269"),
        ("1.0234**7", True, "1.1757578"),
        ("(3.14159*2.71828)/1.41421", True, "6.038510027"),
        ("1234567**2", True, "1524155677489"),
        ("1/0", False, "除数为零"),
        # 注意：1++2 在 Python 里是合法的（1 + (+2) = 3），不能用它当语法错用例
        ("1+*2", False, "语法错误"),
        ("9**99999", False, "指数过大"),
        ("", False, "不能为空"),
        ("import os", False, "语法错误"),
        ("__import__('os').system('ls')", False, "不支持的语法"),
    ]
    ok_n = 0
    for expr, want_ok, must in cases:
        r = calc(expr)
        good = (r["ok"] == want_ok) and (must is None or must in r["content"])
        ok_n += good
        flag = "PASS" if good else "FAIL"
        print(f"[{flag}] {expr!r:38} -> ok={r['ok']} | {r['content'][:70]}")
    print(f"\n{ok_n}/{len(cases)} 通过")
