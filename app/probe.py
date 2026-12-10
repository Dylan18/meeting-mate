"""连接测试 = 顺便把模型能力问出来。

用户换模型只想改三个字段（地址 / Key / 模型名），剩下的应该自动适配。这个模块
在「测试连接」时把能问的都问一遍，结果写进能力档案：

1. ``GET /models``     —— 验证 Key、拿模型候选列表，聚合网关（OpenRouter 一类）还会
                          顺带返回 ``context_length`` / ``max_completion_tokens``；
2. 基线请求            —— 验证模型名可用，同时看它到底思考不思考、认哪个 ``max_tokens``
                          字段名、单次输出上限是多少（超限会被 400 打回，二分降档即可）；
3. 思考方言探测        —— 依次试四种关思考的写法，**用 ``reasoning_tokens == 0`` 判定生效**。
                          只判断「字段有没有被接受」是不够的：有网关收下 ``enable_thinking:
                          false`` 却照样思考（静默失败），那种情况必须继续换下一种。

上下文长度没法可靠探测（要发超长 payload 才试得出来，太贵），所以来自三处：
``/models`` 元数据 > 预置表 > 运行期「上下文超长」报错学习。
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable

import requests

from . import model_profile
from .llm import LLMError
from .log import log_exc

Progress = Callable[[str], None]

# 特意让模型有东西可想：否则「今天天气」这种问题，推理模型也会 0 思考，
# 会被误判成「本来就不思考」，到了晚上真跑日报才发现额度全被思考吃了。
_PROBE_PROMPT = "请先简要写出你的推理步骤，然后回答：一个数加上 1 等于 2，这个数是几？只回复数字。"
_CAP_ERR = ("max_tokens", "max_completion_tokens", "too large", "maximum", "上限", "exceed")
# 探测期间只允许一个探测在跑（见 detect 的注释）
_probe_lock = threading.Lock()
# 网关重启、被限流、反代抖一下都会吐这几个码，重试基本能过
_RETRY_STATUS = {429, 502, 503, 504}
# 有的网关把「模型不存在」也包成 503（body 里带 model_not_found / 无可用渠道）：
# 这种重试一百次也没用，得直接告诉用户名字写错了。
_MODEL_ERR = re.compile(
    r"model_not_found|no available|无可用渠道|model .{0,20}not (?:found|exist)|"
    r"does not exist|invalid model", re.I)
_FIELD_ERR = ("not supported", "unsupported", "unknown field", "extra fields",
              "not permitted", "unrecognized")


def _p(progress: Progress | None, msg: str) -> None:
    if progress:
        try:
            progress(msg)
        except Exception as e:
            log_exc("probe.progress 回调异常", e)


def timeout(cfg: dict) -> int:
    return min(int(cfg.get("timeout", 180) or 180), 25)


def _post(cfg: dict, payload: dict) -> tuple[int, str, dict | None]:
    base = (cfg.get("base_url") or "").rstrip("/")
    url = base + "/chat/completions" if not base.endswith("/chat/completions") else base
    last: Exception | None = None
    for attempt in range(3):
        try:
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {cfg['api_key']}",
                         "Content-Type": "application/json"},
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                timeout=timeout(cfg),
            )
        except requests.exceptions.Timeout as e:
            # 超时不再重试：一次就已经等满 timeout 了，再等一遍只会让人以为界面卡死
            raise LLMError("请求超时，检查网络或换个小一点的模型") from e
        except requests.exceptions.RequestException as e:
            # 连不上多半是网关正在重启/反代抖动，退一步再试，别一上来就报错
            last = e
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                continue
            raise LLMError(f"网络错误：{e}") from e
        body = (r.text or "")[:600]
        if r.status_code in _RETRY_STATUS and attempt < 2 and not _MODEL_ERR.search(body):
            time.sleep(0.8 * (attempt + 1))
            last = LLMError(f"接口返回 {r.status_code}")
            continue
        # 模型名不对（哪怕包成 503）也直接返回，让 _baseline 给出「模型不可用」的人话，
        # 而不是在这里退避重试三次再丢一个裸状态码
        data = None
        if r.status_code == 200:
            try:
                data = r.json()
            except Exception:
                raise LLMError(f"返回的不是 JSON：{body[:160]}") from None
        return r.status_code, body, data
    raise LLMError(f"网络错误：{last}")


def _payload(cfg: dict, model: str, field: str, budget: int,
             thinking: dict | None = None) -> dict:
    payload = {"model": model, "messages": [{"role": "user", "content": _PROBE_PROMPT}],
               "max_tokens" if field == "max_tokens" else "max_completion_tokens": budget,
               "stream": False}
    if thinking:
        payload.update(thinking)
    return payload


def _reasoning(data: dict | None) -> int:
    usage = (data or {}).get("usage") or {}
    det = usage.get("completion_tokens_details") or {}
    try:
        return int(det.get("reasoning_tokens") or 0)
    except (TypeError, ValueError):
        return 0


def _content(data: dict | None) -> str:
    try:
        return str(((data or {})["choices"][0]["message"]["content"]) or "")
    except Exception:
        return ""


def fetch_models(cfg: dict) -> dict:
    """``/models`` 能拿到什么就拿什么。拿不到不是错误 —— 很多网关根本没这个接口。"""
    base = (cfg.get("base_url") or "").rstrip("/")
    if not base:
        return {"models": [], "meta": {}}
    url = base + "/models" if not base.endswith("/models") else base
    try:
        r = requests.get(url, headers={"Authorization": f"Bearer {cfg.get('api_key') or ''}"},
                         timeout=timeout(cfg))
    except Exception as e:
        log_exc("probe 拉取模型列表失败（忽略）", e, level=20)
        return {"models": [], "meta": {}}
    if r.status_code != 200:
        return {"models": [], "meta": {}}
    try:
        items = (r.json() or {}).get("data") or []
    except Exception:
        return {"models": [], "meta": {}}
    ids: list[str] = []
    meta: dict[str, dict] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        mid = it.get("id")
        if not mid:
            continue
        ids.append(str(mid))
        m: dict = {}
        # OpenRouter 一类聚合网关会给出这几个字段；官方直连一般不返回
        for src, dst in (("context_length", "context_window"),
                         ("max_context_length", "context_window"),
                         ("max_completion_tokens", "max_output"),
                         ("max_output_tokens", "max_output")):
            v = it.get(src)
            if isinstance(v, int) and v > 0:
                m[dst] = v
        if m:
            meta[str(mid)] = m
    return {"models": ids, "meta": meta}


def _downgrade(n: int):
    b = max(256, int(n))
    while b >= 512:
        yield b
        b //= 2
    yield 512


def _baseline(cfg: dict, model: str, field: str, start: int) -> tuple[int, str, dict]:
    """发一次小请求，探出：可用性 + 输出上限 + max_tokens 字段方言。"""
    last = ""
    for budget in _downgrade(start):
        for _ in range(2):
            st, body, data = _post(cfg, _payload(cfg, model, field, budget))
            low = body.lower()
            if st == 200:
                return budget, field, data or {}
            if st in (401, 403):
                raise LLMError(f"鉴权失败（{st}），检查 API Key：{body[:120]}")
            if st == 404:
                raise LLMError(f"接口或模型不存在（404），检查地址与模型名：{body[:120]}")
            if _MODEL_ERR.search(low):
                # 网关把「这个模型没渠道」包成 400/503 之类的很常见，报文对用户毫无意义
                raise LLMError(f"模型「{model}」在这个网关不可用，检查模型名是否写对、"
                               f"或服务商是否开放了它（{st}）：{body[:120]}")
            if st == 429:
                raise LLMError("被限流（429），稍后再试")
            last = body
            # 字段名不对：OpenAI 新模型只认 max_completion_tokens
            if (st in (400, 422) and field == "max_tokens"
                    and "max_completion_tokens" in low
                    and any(k in low for k in ("not supported", "unsupported", "use 'max"))):
                field = "max_completion_tokens"
                continue
            if st in (400, 422) and any(k in low for k in _CAP_ERR):
                break          # 额度太大，降一档再试
            raise LLMError(f"接口返回 {st}：{body[:160]}")
    raise LLMError(f"连最小的输出额度都被拒，模型不可用：{last[:160]}")


def _probe_thinking(cfg: dict, model: str, field: str, reasoning: int,
                    progress: Progress | None) -> dict:
    """找出能把思考关掉的写法。判定标准是 reasoning_tokens 真的归零。"""
    if reasoning == 0:
        # 本来就不思考：别发任何思考字段，免得被严格的网关当成未知字段 400
        return {"mode": "none", "dialect": "none", "verified": True, "silent_fail": []}
    silent: list[str] = []
    for d in model_profile.DIALECTS:
        _p(progress, f"模型会思考，正在试关闭方式（{d}）…")
        st, body, data = _post(cfg, _payload(cfg, model, field, 256, _dialect_patch(d)))
        if st != 200:
            continue                      # 这种写法它不认，换下一种
        if _reasoning(data) == 0:
            return {"mode": "off", "dialect": d, "verified": True, "silent_fail": silent}
        silent.append(d)                  # 收下了但照样思考，属于静默失败
        log_exc("probe 思考关闭静默失败（字段被收下但仍思考）", d, level=20)
    return {"mode": "forced", "dialect": "none", "verified": True, "silent_fail": silent}


def _dialect_patch(dialect: str) -> dict:
    return model_profile.dialect_patch(dialect)


def detect(cfg: dict, progress: Progress | None = None, apply: bool = True) -> tuple[dict, str]:
    """探测并（默认）写回档案。返回 (最终能力, 一句人话摘要)。

    同一时刻只允许一个探测：保存设置会自动在后台探一次，用户紧接着点「测试并
    检测能力」就是两个探测并发打同一个网关，本地小服务很容易被拖慢、超时甚至
    拒连（表现成「检测报错」）。后到的等前一个跑完即可。
    """
    if not _probe_lock.acquire(timeout=150):
        raise LLMError("上一次检测还没结束，稍等几秒再试")
    try:
        return _detect(cfg, progress, apply)
    finally:
        _probe_lock.release()


def _detect(cfg: dict, progress: Progress | None = None,
            apply: bool = True) -> tuple[dict, str]:
    """探测并（默认）写回档案。返回 (最终能力, 一句人话摘要)。"""
    base = (cfg.get("base_url") or "").rstrip("/")
    model = (cfg.get("model") or "").strip()
    if not base:
        raise LLMError("未配置接口地址")
    if not cfg.get("api_key"):
        raise LLMError("未配置 API Key")
    if not model:
        raise LLMError("未填模型名")

    prof = model_profile.resolve({**cfg, "model": model})
    _p(progress, "检查接口与模型…")
    listing = fetch_models(cfg)
    meta = listing["meta"].get(model) or {}

    _p(progress, "测试首次调用，并探输出上限…")
    out_cap, field, data = _baseline(cfg, model, prof["max_tokens_field"], prof["max_output"])
    reasoning = _reasoning(data)

    think = _probe_thinking(cfg, model, field, reasoning, progress)

    patch: dict = {
        "max_output": out_cap,
        "max_tokens_field": field,
        "thinking": {k: think[k] for k in ("mode", "dialect", "verified")},
        "source": "probe",
        "verified": bool(_content(data).strip()),
    }
    # 模型元数据永远比预置表准；有就覆盖，没有就沿用（预置 / 学习到的）
    if meta.get("context_window"):
        patch["context_window"] = meta["context_window"]
    if meta.get("max_output"):
        patch["max_output"] = min(out_cap, meta["max_output"]) if out_cap else meta["max_output"]

    saved = model_profile.remember(base, model, **patch) if apply else {**prof, **patch}

    bits = [model_profile.describe(saved)]
    if think["mode"] == "forced":
        bits.append("该模型关不掉思考（已实测四种写法），建议改用非推理版本，否则日报会明显变慢")
    elif think.get("silent_fail"):
        bits.append("已跳过会静默失效的写法：" + "、".join(think["silent_fail"]))
    if listing["models"]:
        bits.append(f"可切换模型 {len(listing['models'])} 个")
    return saved, "，".join(bits)
