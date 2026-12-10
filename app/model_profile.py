"""模型能力档案：换模型不用再手改参数。

同一句「整理成日报」，发给不同模型要的参数完全不一样：

- 关思考的字段名各家不同（``thinking.type`` / ``enable_thinking`` /
  ``chat_template_kwargs`` / ``reasoning_effort``），还有的模型根本关不掉；
- 单次输出上限从 1024 到 64000 都有，发超了直接被 400 打回；
- 上下文从 8K 到 1M，决定一块转写稿能切多大 —— 切大了报错，切小了白跑几十次。

这些事实有四个来源，优先级从高到低：

    用户手填（settings.json 的 llm.overrides）
    > 档案（探测 / 运行期报错学习）
    > 内置预置表（常见模型的经验值）
    > 全局默认（能跑通的最小假设）

档案按 ``(base_url, model)`` 落盘，两个维度都要 —— 同一个模型名在不同网关上的
能力并不相同（自建的 ``local_llm``、聚合网关里的 ``deepseek/deepseek-chat``、
官方直连的 ``deepseek-chat`` 是三份不同的能力）。重启之后不用重新踩坑。
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from typing import Any

from .config import DATA_DIR, config
from .log import log_exc

PROFILE_PATH = DATA_DIR / "model_profiles.json"

# 兜底值：能跑通的最小假设。宁可少输出一点，也不要在第一次调用就被 400 打回。
DEFAULTS: dict[str, Any] = {
    "context_window": 32768,
    "max_output": 8192,
    "max_tokens_field": "max_tokens",
    "thinking": {"mode": "off", "dialect": "chat_template_kwargs"},
    # 推理强度：只有 reasoning_effort 这一族方言支持分级，其余只能开/关
    "effort": None,
    # gpt-5 / o 系列只接受默认 temperature，传 0.3 直接 400
    "temperature": True,
    "source": "default",
    "verified": False,
}

# 单块转写稿的字数上限：太大单次响应慢，太小则一天要跑几十次
CHUNK_MAX = 16000
CHUNK_MIN = 1200
# 预留给系统提示词、模板标记、日期行等
_PROMPT_RESERVE = 600

# 关思考的四种方言。顺序即探测顺序：覆盖面最广的 thinking.type 先试。
DIALECTS = ("thinking_type", "enable_thinking", "chat_template_kwargs", "reasoning_effort")

# 推理强度档位（语义值，落盘与发给服务商的都是这一套；界面显示中文）
# 只有 reasoning_effort 方言认得分级，其余方言只能开/关，见 supports_effort()
EFFORTS = ("minimal", "low", "medium", "high", "max")
EFFORT_LABELS = {"minimal": "最小", "low": "低", "medium": "中",
                 "high": "高", "max": "极高"}

# 预置表：按模型名（去掉 org 前缀、转小写）匹配，命中即用，不再往后找。
# 命中不了就走 DEFAULTS —— 也算可用，只是第一次可能要重试一次。
_PRESETS: tuple[tuple[str, dict[str, Any]], ...] = (
    # 推理模型：Chat Completions 里思考是隐式的，关不掉，只能给它留够额度
    (r"^(gpt-5|gpt-6|o1|o3|o4|o5)", {"context_window": 200000, "max_output": 16384,
                                     "max_tokens_field": "max_completion_tokens",
                                     "temperature": False,
                                     "thinking": {"mode": "forced", "dialect": "reasoning_effort"}}),
    (r"^(deepseek-reasoner|deepseek-r1|deepseek-v3\.2)", {"context_window": 65536, "max_output": 8192,
                                                         "thinking": {"mode": "forced",
                                                                      "dialect": "chat_template_kwargs"}}),
    (r"^kimi-k3", {"context_window": 262144, "max_output": 8192,
                   "thinking": {"mode": "forced", "dialect": "reasoning_effort"}}),
    (r"^(gemini-.*pro|gemini-3-pro)", {"context_window": 1048576, "max_output": 8192,
                                       "thinking": {"mode": "forced", "dialect": "reasoning_effort"}}),
    # 思考可关的国内几家
    (r"^deepseek", {"context_window": 65536, "max_output": 8192,
                    "thinking": {"mode": "off", "dialect": "chat_template_kwargs"}}),
    (r"^qwen", {"context_window": 131072, "max_output": 8192,
                "thinking": {"mode": "off", "dialect": "enable_thinking"}}),
    (r"^(qwq|qvq)", {"context_window": 131072, "max_output": 8192,
                     "thinking": {"mode": "forced", "dialect": "enable_thinking"}}),
    (r"^(glm|chatglm)", {"context_window": 131072, "max_output": 4096,
                         "thinking": {"mode": "off", "dialect": "thinking_type"}}),
    (r"^kimi-k2", {"context_window": 131072, "max_output": 8192,
                   "thinking": {"mode": "off", "dialect": "thinking_type"}}),
    (r"^moonshot-v1-8k", {"context_window": 8192, "max_output": 4096,
                          "thinking": {"mode": "none", "dialect": "none"}}),
    (r"^moonshot-v1-32k", {"context_window": 32768, "max_output": 4096,
                           "thinking": {"mode": "none", "dialect": "none"}}),
    (r"^moonshot", {"context_window": 131072, "max_output": 8192,
                    "thinking": {"mode": "none", "dialect": "none"}}),
    # 官方直连的国外模型
    (r"^claude", {"context_window": 200000, "max_output": 8192,
                  "thinking": {"mode": "off", "dialect": "thinking_type"}}),
    (r"^gemini", {"context_window": 1048576, "max_output": 8192,
                  "thinking": {"mode": "off", "dialect": "thinking_type"}}),
    (r"^gpt-4", {"context_window": 128000, "max_output": 16384,
                 "thinking": {"mode": "none", "dialect": "none"}}),
    # 本地推理框架：默认上下文很小，且大多不思考
    (r"^(llama|mistral|phi|yi|internlm|baichuan)", {"context_window": 8192, "max_output": 4096,
                                                    "thinking": {"mode": "none", "dialect": "none"}}),
)

_compiled = tuple((re.compile(pat), patch) for pat, patch in _PRESETS)

_cache: dict[str, dict[str, Any]] | None = None
_resolved: dict[str, dict[str, Any]] = {}
_lock = threading.RLock()


def key(base_url: str | None, model: str | None) -> str:
    """档案主键。必须带 base_url：同名模型在不同网关的能力不同。"""
    return f"{(base_url or '').strip().rstrip('/')}|{(model or '').strip()}"


def _norm_model(model: str) -> str:
    """硅基流动等网关写作 ``Qwen/Qwen2.5-7B-Instruct``，取最后一段再做前缀匹配。"""
    return (model or "").strip().lower().split("/")[-1]


def preset(base_url: str | None, model: str | None) -> dict[str, Any]:
    m = _norm_model(model or "")
    if not m:
        return {}
    for pat, patch in _compiled:
        if pat.search(m):
            return dict(patch)
    return {}


def _load() -> dict[str, Any]:
    global _cache
    with _lock:
        if _cache is None:
            try:
                raw = PROFILE_PATH.read_text(encoding="utf-8")
                _cache = json.loads(raw) if raw.strip() else {}
            except FileNotFoundError:
                _cache = {}
            except Exception as e:
                log_exc("读取模型能力档案失败，按空档案处理", e, level=30)
                _cache = {}
        return _cache


def reset_cache() -> None:
    """测试与「设置里改了手填值」之后用。"""
    global _cache
    with _lock:
        _cache = None
        _resolved.clear()


def all_profiles() -> dict[str, Any]:
    return dict(_load())


def _save(data: dict[str, Any]) -> None:
    global _cache
    with _lock:
        _cache = data
        _resolved.clear()
        try:
            tmp = PROFILE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(PROFILE_PATH)
        except Exception as e:
            # 落盘失败不能影响本次调用：内存里已经是最新的
            log_exc("写入模型能力档案失败", e, level=30)


def remember(base_url: str | None, model: str | None, **patch: Any) -> dict[str, Any]:
    """把探测/学习到的能力写回档案。只覆盖传进来的键。"""
    k = key(base_url, model)
    data = _load()
    cur = dict(DEFAULTS)
    cur.update(data.get(k) or {})
    # thinking 是嵌套字典，要按子键合并，不能整个替换掉 dialect
    if isinstance(patch.get("thinking"), dict):
        th = dict(cur.get("thinking") or {})
        th.update(patch.pop("thinking"))
        patch["thinking"] = th
    cur.update(patch)
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data[k] = cur
    _save(data)
    return cur


def resolve(cfg: dict | None = None, model: str | None = None) -> dict[str, Any]:
    """合并出最终生效的能力。cfg 里带 base_url / model / overrides。"""
    c = cfg if cfg is not None else config.llm
    base = c.get("base_url")
    mdl = model or c.get("model")
    ck = key(base, mdl)
    with _lock:
        hit = _resolved.get(ck)
        if hit is not None:
            return dict(hit)

    prof = dict(DEFAULTS)
    prof["thinking"] = dict(DEFAULTS["thinking"])
    # 本地回环地址（Ollama / vLLM / LM Studio）默认上下文小得多
    if base and re.search(r"(127\.0\.0\.1|localhost|0\.0\.0\.0)", str(base)):
        prof.update({"context_window": 8192, "max_output": 4096,
                     "thinking": {"mode": "none", "dialect": "none"}, "source": "local"})
    p = preset(base, mdl)
    if p:
        prof.update(p)
        prof["source"] = "preset"
    stored = _load().get(ck)
    if stored:
        prof.update(stored)
    # 用户手填永远压得住
    ov = (c.get("overrides") or {}) if isinstance(c.get("overrides"), dict) else {}
    if ov.get("context_window"):
        prof["context_window"] = int(ov["context_window"])
        prof["source"] = "user"
    if ov.get("max_output_tokens"):
        prof["max_output"] = int(ov["max_output_tokens"])
        prof["source"] = "user"
    want = ov.get("thinking")
    if want in ("off", "none", "on", "forced"):
        prof["thinking"] = {**prof["thinking"], "mode": want}
        prof["source"] = "user"
    # 强度也是手填优先。只在「开着思考」时有意义，所以不单独改 mode。
    if ov.get("effort") in EFFORTS:
        prof["effort"] = ov["effort"]
        prof["source"] = "user"

    prof["context_window"] = max(2048, int(prof.get("context_window") or 8192))
    prof["max_output"] = max(256, min(64000, int(prof.get("max_output") or 4096)))
    th = prof.get("thinking") or {}
    prof["thinking"] = {
        "mode": th.get("mode") or "none",
        "dialect": th.get("dialect") if th.get("dialect") in DIALECTS else "none",
    }
    prof["temperature"] = bool(prof.get("temperature", True))
    if prof.get("effort") not in EFFORTS:
        prof["effort"] = None
    with _lock:
        _resolved[ck] = prof
    return dict(prof)


# ---------------------------------------------------------------- 派生量
def chunk_chars(prof: dict[str, Any] | None = None) -> int:
    """一块转写稿能吃多少字。

    以前写死 9000 字：配 8K 上下文的模型必然装不下，配 128K 的又切得太碎、
    白跑几十次请求。现在按上下文减去输出额度反推，中文按 1 token ≈ 1 字符
    保守估（比实际略保守，宁可多切一块也别被 400 打回）。
    """
    p = prof or DEFAULTS
    budget = max(1024, int(p["context_window"]) - int(p["max_output"]) - _PROMPT_RESERVE)
    return int(min(CHUNK_MAX, max(CHUNK_MIN, budget * 0.85)))


def initial_budget(prof: dict[str, Any] | None = None, ratio: float = 0.55) -> int:
    """首次请求的 max_tokens。

    以前写死 2600，推理模型把额度全用在思考上，正文没了 → 触顶 → 加额重试 →
    再触顶，一次日报多花几十秒。按输出上限的 55% 起，绝大多数情况一次就够。
    """
    p = prof or DEFAULTS
    cap = int(p["max_output"])
    return max(512, min(cap, int(cap * ratio)))


def describe(prof: dict[str, Any]) -> str:
    """给界面看的一行人话。"""
    th = prof.get("thinking") or {}
    mode = th.get("mode")
    if mode == "off":
        think = {"thinking_type": "已关（thinking.type）",
                 "enable_thinking": "已关（enable_thinking）",
                 "chat_template_kwargs": "已关（chat_template_kwargs）",
                 "reasoning_effort": "已关（reasoning_effort）"}.get(th.get("dialect"), "已关")
    elif mode == "forced":
        think = "该模型强制思考，无法关闭"
    elif mode == "on":
        eff = prof.get("effort")
        think = (f"已开（强度 {EFFORT_LABELS.get(eff, eff)}）" if eff else "已开")
    else:
        think = "无需关闭"
    src = {"user": "手填", "probe": "探测", "learned": "学习中修正",
           "preset": "预置", "local": "本地默认", "default": "默认"}.get(
        prof.get("source"), prof.get("source") or "默认")
    return (f"上下文 {_k(prof['context_window'])} · 输出上限 {_k(prof['max_output'])}"
            f" · 思考{think}（{src}）")


def _k(n: int) -> str:
    n = int(n)
    return f"{n // 1024}K" if n >= 1024 and n % 1024 == 0 else (
        f"{n / 1024:.0f}K" if n >= 1024 else str(n))


def dialect_patch(dialect: str) -> dict[str, Any]:
    """把「关思考」翻译成某一家认的字段。

    这套字段名是各家自己定的，没有标准：通义在顶层收 ``enable_thinking``，
    vLLM/SGLang 要套一层 ``chat_template_kwargs``，智谱/Claude 用 ``thinking.type``，
    OpenAI 与 Kimi 新模型用 ``reasoning_effort``。所以配置里存语义，这里查方言。
    """
    return {
        "thinking_type": {"thinking": {"type": "disabled"}},
        "enable_thinking": {"enable_thinking": False},
        "chat_template_kwargs": {"chat_template_kwargs": {"enable_thinking": False}},
        "reasoning_effort": {"reasoning_effort": "none"},
    }.get(dialect) or {}


def thinking_patch(prof: dict[str, Any]) -> dict[str, Any]:
    """把「思考 开/关 + 强度」翻译成真正发出去的字段。

    界面上只给用户两个控件（开关、强度档位），这里负责按方言落成具体字段：
    能关掉的用各自的关法；要开就用各自的开法；只有 reasoning_effort 这一族
    支持用档位描述强度，其余方言（thinking.type / enable_thinking /
    chat_template_kwargs）只能表达「开」或「关」，多给一个档位反而会被拒。
    """
    th = prof.get("thinking") or {}
    mode = th.get("mode") or "none"
    dialect = th.get("dialect") or "none"
    if dialect == "none" or mode == "none":
        return {}
    if mode == "off":
        return dialect_patch(dialect)
    if dialect == "reasoning_effort":
        return {"reasoning_effort": prof.get("effort") or "medium"}
    return {
        "thinking_type": {"thinking": {"type": "enabled"}},
        "enable_thinking": {"enable_thinking": True},
        "chat_template_kwargs": {"chat_template_kwargs": {"enable_thinking": True}},
    }.get(dialect) or {}


def supports_effort(prof: dict[str, Any]) -> bool:
    """强度分级只有 reasoning_effort 方言认，其余只有开/关。"""
    return ((prof.get("thinking") or {}).get("dialect") == "reasoning_effort")
