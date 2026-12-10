"""LLM 接口（OpenAI 兼容）：日报总结、会议纪要生成。

三个工程化细节（审阅后补）：
- `cfg_override`：测试连接不再临时改写并落盘 settings.json，崩溃也不会残留测试 key
- `finish_reason == "length"`：命中输出上限时自动加预算重试一次，仍截断就在正文前标注，
  而不是安静地少一段结论
- 429 / 5xx / 连接错误：指数退避重试；长稿分段提炼改成 3 路并发，省 60% 等待时间

换模型相关的参数（思考开关的字段名、输出上限、上下文长度、要不要传 temperature）
全部由 `model_profile` 提供，本模块不写死任何一家的写法。
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import requests

from . import model_profile
from .config import config
from .log import log_exc

SYSTEM_DAILY = (
    "你是一位资深个人助理，擅长把零散的口头记录整理成结构清晰的工作日报。\n"
    "规则：\n"
    "1) 只依据输入内容，绝不编造未出现的事实、人名、数字；信息不足就留空或写“未提及”。\n"
    "2) 按主题归类，不要按时间顺序写成流水账；同一件事的多次提及要合并。\n"
    "3) 去掉口语、语气词、寒暄、重复。用简洁的书面中文。\n"
    "4) 只输出 Markdown 正文，不要加代码块围栏，不要解释你在做什么。"
)

SYSTEM_MEETING = (
    "你是一位专业的会议记录员，擅长把会议录音转写稿整理成可执行的会议纪要。\n"
    "规则：\n"
    "1) 严格基于转写内容，不推测、不补充未提及的信息；不确定的地方标注“需确认”。\n"
    "2) 转写稿可能没有区分发言人，涉及“谁说的”时使用中性表述。\n"
    "3) 行动项必须明确到具体事项，能识别出责任人就写，识别不出写“待定”。\n"
    "4) 只输出 Markdown 正文，不要加代码块围栏，不要解释你在做什么。"
)

CHUNK_CHARS = 9000          # 没有能力档案时的兜底分块大小（真实值由 model_profile 推）
_REDUCE_WORKERS = 3
# 输出触顶最多补几次额度（推理模型可能连续几档都被思考吃光）
_TOKENS_BUMPS = 3
_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
# 内容风控是概率性的：同一段文本重复请求，实测约 1/3 会被拒。所以这类
# "拒绝"要当临时故障重试，绝不能当成模型回答写进纪要。
_REFUSAL_RETRY = 2
_REFUSAL_PAT = re.compile(
    r"high risk|was rejected|rejected because|risk control|content[_ ]?policy"
    r"|moderation|inappropriate content|violat\w+ (?:policy|guideline)"
    r"|i(?:'m| am) sorry,? (?:but )?i (?:can'?t|cannot|am unable)"
    r"|作为(?:一个)?(?:AI|人工智能)|无法协助|抱歉[，,]?我无法",
    re.IGNORECASE,
)


class LLMError(Exception):
    pass


class LLMRefused(LLMError):
    """服务端按内容风控拒答（通常是可重试的偶发情况）。"""


def is_refusal(text: str) -> bool:
    head = (text or "").strip()[:400]
    return bool(head) and bool(_REFUSAL_PAT.search(head))


def _cfg(override: dict | None = None) -> dict:
    return override if override else config.llm


def llm_ready(cfg: dict | None = None) -> bool:
    if cfg is None:
        return config.llm_ready()
    return bool(cfg.get("api_key") and cfg.get("base_url") and cfg.get("model"))


def chat(messages: list[dict], max_tokens: int | None = None, temperature: float = 0.3,
         cfg: dict | None = None) -> str:
    """max_tokens 不传就按能力档案给一个合适的起点，别再写死 1200 / 2600。"""
    c = _cfg(cfg)
    prof = model_profile.resolve(c)
    budget = int(max_tokens) if max_tokens else model_profile.initial_budget(prof)
    budget = max(256, min(int(prof["max_output"]), budget))
    bumps = 0
    refused = 0
    while True:
        content, finish, usage = _request(c, prof, messages, budget, temperature)
        if is_refusal(content):
            refused += 1
            if refused <= _REFUSAL_RETRY:
                log_exc("llm.chat 被风控拦截，重试", f"第 {refused} 次：{content[:120]}", level=30)
                time.sleep(1.2 * refused)
                continue
            raise LLMRefused(content.strip()[:160] or "请求被服务端拒绝")
        if finish == "length":
            # 额度在学习过程中可能被下调，每轮都重新读一次上限
            cap = int(prof["max_output"])
            if bumps < _TOKENS_BUMPS and budget < cap:
                # 推理模型（本地 local_llm 就是）把「思考」也算进 max_tokens：
                # 额度不够时它会闷头想完整整一档，正文一个字都不剩。所以补额度不能
                # 只按倍数放大，还要加上它这次实际烧掉的思考量，再留一截给正文。
                think = int((usage.get("completion_tokens_details") or {})
                            .get("reasoning_tokens") or 0)
                budget = min(cap, max(int(budget * 1.8), budget + think + 700))
                bumps += 1
                log_exc("llm.chat 输出触顶，加大额度重试",
                        f"{budget}（本次思考 {think} tokens）", level=30)
                continue
            if not content.strip():
                # 只带回一句警告的空正文，比报错更糟：调用方会当成成功，写出一份空日报
                raise LLMError("模型把输出额度全用在思考上了，没有产出正文")
            # 拉满还截断：保留已有内容，但必须让用户知道少了尾巴
            return "> ⚠️ 输出达到模型上限，以下内容可能不完整，建议缩短录音时长后重试。\n\n" + _clean(content)
        if not content.strip():
            # 200 + finish=stop + 空正文：换模型后常见的坑（把答案塞进 reasoning_content，
            # 或网关吞掉了正文）。不能当成功返回，否则又是一份空日报。
            raise LLMError("模型返回了空内容（可能是该模型把正文放进了 reasoning 字段）")
        return _clean(content)


def _request(c: dict, prof: dict, messages: list[dict], max_tokens: int,
             temperature: float) -> tuple[str, str, dict]:
    base = (c.get("base_url") or "").rstrip("/")
    if not base:
        raise LLMError("未配置 LLM 接口地址")
    if not c.get("api_key"):
        raise LLMError("未配置 API Key")
    url = base + "/chat/completions" if not base.endswith("/chat/completions") else base
    model = c.get("model") or "deepseek-chat"
    field = prof.get("max_tokens_field") or "max_tokens"
    payload: dict = {
        "model": model,
        "messages": messages,
        field: max_tokens,
        "stream": False,
    }
    if prof.get("temperature", True):
        # gpt-5 / o 系列只接受默认 temperature，传了就是 400
        payload["temperature"] = temperature
    th = prof.get("thinking") or {}
    if th.get("dialect") not in (None, "none") and th.get("mode") not in (None, "none"):
        # 整理日报/纪要是"改写"不是"解题"，思考过程对这个任务几乎没有价值，
        # 但推理模型会把它算进 max_tokens：一整天 20K 字的输入能让它想满额度，
        # 正文一个字都不剩。开/关与强度由档案翻译成该家认的字段，别自己猜。
        payload.update(model_profile.thinking_patch(prof))

    timeout = int(c.get("timeout", 180))
    last: Exception | None = None
    for attempt in range(3):
        try:
            r = requests.post(
                url,
                headers={
                    "Authorization": f"Bearer {c['api_key']}",
                    "Content-Type": "application/json",
                },
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                timeout=timeout,
            )
        except requests.exceptions.Timeout:
            last = LLMError("请求超时，检查网络或换用更小的模型")
        except requests.exceptions.RequestException as e:
            last = LLMError(f"网络错误：{e}")
        else:
            if r.status_code == 200:
                return _parse(r)
            body = (r.text or "")[:400]
            low = body.lower()
            # 换模型最常见的几种拒绝，先按报错纠正档案再重发，别让用户看到一串报错。
            # 顺序很重要：额度超限的报文里也带 "max_tokens"，先判它，否则会把一次
            # 额度问题误记成"这个服务端不支持开关注思的字段"，以后白白不关思考。
            if r.status_code in (400, 422) and _is_cap_error(low):
                cap = int(prof["max_output"])
                clamped = max(1024, min(cap // 2, 4096))
                if payload.get(field, 0) > clamped:
                    prof["max_output"] = clamped
                    model_profile.remember(c.get("base_url"), model, max_output=clamped,
                                           source="learned")
                    log_exc("llm 报额度超限，按服务端能力下调",
                            f"{model}：{payload.get(field)} → {clamped}（{body[:80]}）", level=30)
                    payload[field] = clamped
                    last = LLMError(f"接口返回 {r.status_code}")
                    continue
            # OpenAI 新模型只认 max_completion_tokens
            if (r.status_code in (400, 422) and field == "max_tokens"
                    and "max_completion_tokens" in low
                    and any(k in low for k in ("not supported", "unsupported", "use 'max"))):
                field = "max_completion_tokens"
                prof["max_tokens_field"] = field
                model_profile.remember(c.get("base_url"), model, max_tokens_field=field,
                                       source="learned")
                payload[field] = payload.pop("max_tokens", max_tokens)
                last = LLMError(f"接口返回 {r.status_code}")
                continue
            if r.status_code in (400, 422) and "temperature" in low and "temperature" in payload:
                prof["temperature"] = False
                model_profile.remember(c.get("base_url"), model, temperature=False,
                                       source="learned")
                payload.pop("temperature", None)
                log_exc("llm 该模型只接受默认 temperature，已不再传", f"{model}：{body[:80]}", level=20)
                last = LLMError(f"接口返回 {r.status_code}")
                continue
            # 401/403/429 是鉴权与限流，跟字段无关，不去猜；
            # 上下文超长也不该怪字段（去掉字段这一块照样装不下），交给上层拆块
            has_think_field = any(k in payload for k in
                                  ("chat_template_kwargs", "thinking", "enable_thinking",
                                   "reasoning_effort"))
            if (has_think_field and r.status_code not in (401, 403, 429)
                    and not _CONTEXT_PAT.search(body)):
                d = (prof.get("thinking") or {}).get("dialect")
                prof["thinking"] = {"mode": "none", "dialect": "none"}
                model_profile.remember(c.get("base_url"), model,
                                       thinking={"mode": "none", "dialect": "none"},
                                       source="learned")
                for k in ("chat_template_kwargs", "thinking", "enable_thinking",
                          "reasoning_effort"):
                    payload.pop(k, None)
                log_exc("llm 服务端不认关思考的字段，已自动退回默认",
                        f"{model}（{d}）：{r.status_code} {body[:120]}", level=20)
                last = LLMError(f"接口返回 {r.status_code}")
                continue
            if r.status_code in _RETRY_STATUS and attempt < 2:
                last = LLMError(f"接口返回 {r.status_code}")
            else:
                raise LLMError(f"接口返回 {r.status_code}：{body}")
        # 指数退避：1s → 3s
        time.sleep(1.5 ** attempt)
    raise last or LLMError("请求失败")


def _is_cap_error(low: str) -> bool:
    """是不是「max_tokens 给太大」。注意不能把上下文超长也算进来。"""
    if _CONTEXT_PAT.search(low):
        return False
    return any(k in low for k in ("max_tokens", "max_completion_tokens", "too large", "上限"))


def _parse(r) -> tuple[str, str, dict]:
    try:
        data = r.json()
        choice = data["choices"][0]
        content = choice["message"]["content"] or ""
        finish = str(choice.get("finish_reason") or "")
        usage = data.get("usage") or {}
    except Exception as e:
        raise LLMError(f"返回格式异常：{r.text[:300]}") from e
    return content, finish, usage


_WARN_BANNER = "> ⚠️ 输出达到模型上限"


def _strip_banner(text: str) -> str:
    """去掉"内容可能不完整"的警告横幅。

    横幅只该给用户看。分段提炼时如果每段都带回一条，再拼进最终提示词，
    就等于让模型在几十条警告里做归纳，正文反而被挤没了（12-09 那份空日报就是这么来的）。
    """
    lines = [ln for ln in (text or "").splitlines() if not ln.startswith(_WARN_BANNER)]
    return "\n".join(lines).strip()


def _clean(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:markdown|md)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _chunk(text: str, size: int = CHUNK_CHARS) -> list[str]:
    lines = text.splitlines()
    chunks, buf, n = [], [], 0
    for ln in lines:
        if n + len(ln) > size and buf:
            chunks.append("\n".join(buf))
            buf, n = [ln], len(ln)
        else:
            buf.append(ln)
            n += len(ln) + 1
    if buf:
        chunks.append("\n".join(buf))
    return chunks or [text]


_CONTEXT_PAT = re.compile(
    r"context[ _]length|maximum context|too long|reduce the length|"
    r"输入(?:长度|过长)|超(?:出|过).{0,6}(?:长度|上限)|token limit", re.IGNORECASE)


def _split_half(text: str) -> list[str]:
    """把一块文本按行（没有行就按字符）对半切开，用于模型上下文装不下的情况。"""
    lines = text.splitlines()
    if len(lines) >= 2:
        mid = len(lines) // 2
        return ["\n".join(lines[:mid]), "\n".join(lines[mid:])]
    if len(text) >= 2:
        mid = len(text) // 2
        return [text[:mid], text[mid:]]
    return [text]


def _reduce(chunks: list[str], style_hint: str, cfg: dict | None = None,
            progress: Callable[[str], None] | None = None) -> str:
    if len(chunks) == 1:
        return chunks[0]

    total = len(chunks)
    done = 0

    def digest(chunk: str, label: str) -> str:
        try:
            return chat(
                [
                    {"role": "system", "content": "你是会议记录助手。下面是长转写稿的第 "
                     f"{label} 段，请提炼要点，保留具体名称、数字、结论与待办。不要写前言。"},
                    {"role": "user", "content": chunk},
                ],
                temperature=0.2,
                cfg=cfg,
            )
        except LLMError as e:
            # 换小上下文的模型（比如 Kimi 8k）时，分块可能装不下。报错就说明不是
            # 「换模型不行」，而是块太大：记下这次装不下的长度，下次一开始就切小，
            # 然后对半切开重来，不用用户去改配置。
            if len(chunk) <= 800 or not _CONTEXT_PAT.search(str(e)):
                raise
            c = _cfg(cfg)
            est = max(4096, int(len(chunk) * 0.9))
            prof_now = model_profile.resolve(c)
            if est < int(prof_now["context_window"]):
                model_profile.remember(c.get("base_url"), c.get("model"),
                                       context_window=est, source="learned")
            log_exc("llm 上下文装不下这一块，对半切分重试",
                    f"{label}：{len(chunk)} 字 → 2 块（{str(e)[:100]}）", level=30)
            halves = _split_half(chunk)
            return "\n\n".join(_strip_banner(digest(h, f"{label}-{k + 1}"))
                               for k, h in enumerate(halves))

    def one(i: int) -> str:
        nonlocal done
        out = digest(chunks[i], f"{i + 1}/{total}")
        done += 1
        if progress:
            try:
                progress(f"分段提炼中… {done}/{total}")
            except Exception as e:
                log_exc("llm.progress 回调异常", e)
        return out

    # 并发但保序：结果按下标落位，拼回去的顺序和串行一致
    results: list[str] = [""] * total
    with ThreadPoolExecutor(max_workers=min(_REDUCE_WORKERS, total)) as pool:
        futures = {pool.submit(one, i): i for i in range(total)}
        for fut, i in futures.items():
            results[i] = _strip_banner(fut.result())
    return f"【分段要点汇总】\n{style_hint}\n" + "\n\n".join(r for r in results if r)


# ------------------------------------------------------------------ 日报
def summarize_day(segments_text: str, day_label: str, meeting_titles: list[str] | None = None,
                  progress: Callable[[str], None] | None = None,
                  meeting_digests: list[dict] | None = None,
                  cfg: dict | None = None) -> str:
    if not segments_text.strip() and not meeting_digests:
        raise LLMError("今天还没有转写内容")

    def _p(msg: str) -> None:
        if progress:
            try:
                progress(msg)
            except Exception as e:
                log_exc("llm.progress 回调异常", e)

    prof = model_profile.resolve(cfg)
    chunks = _chunk(segments_text, model_profile.chunk_chars(prof)) if segments_text.strip() else []
    if len(chunks) > 1:
        _p(f"内容较长，分 {len(chunks)} 段提炼…")
        merged = _reduce(chunks, "（这些是同一份转写稿不同部分的分段要点，请合并去重后再整体归纳）",
                         cfg=cfg, progress=_p)
    else:
        merged = segments_text

    meetings_line = ""
    if meeting_titles:
        meetings_line = "今天已单独生成纪要的会议：" + "、".join(meeting_titles) + "\n"

    digests_block = ""
    if meeting_digests:
        parts = []
        for d in meeting_digests:
            parts.append(f"### {d.get('title') or '会议'}\n{d.get('digest', '')}")
        digests_block = (
            "\n以下是当天会议的纪要摘要（会议音频被单独统计，不在下方转写记录里，"
            "请把它们计入今日工作）：\n" + "\n\n".join(parts) + "\n"
        )

    user = f"""日期：{day_label}
{meetings_line}{digests_block}
以下是当天从麦克风与系统声音中自动记录并转写的语音内容（可能含口语、识别噪声、重复片段，请自行甄别）：

--- 转写记录开始 ---
{merged or "（无）"}
--- 转写记录结束 ---

请输出今天的日报，严格使用以下结构：

## 今日概览
用 2-3 句话概括今天主要在做什么。

## 主要事项
按主题分组，每项一行，格式：- **主题**：具体内容与进展

## 关键信息
提到的重要数据、人名、公司、时间节点、网址等，列表呈现；没有就写“未提及”。

## 决策与结论
已经确定的事；没有就写“未提及”。

## 待办事项
- [ ] 事项（如能判断责任人或时间，写在后面）

## 需要跟进
悬而未决、有风险、或需要进一步确认的事；没有就写“未提及”。
"""
    _p("正在生成日报…")
    return chat([{"role": "system", "content": SYSTEM_DAILY}, {"role": "user", "content": user}],
                temperature=0.3, cfg=cfg)


# ------------------------------------------------------------------ 会议
def summarize_meeting(transcript: str, start: datetime, end: datetime,
                      topic: str | None = None, progress: Callable[[str], None] | None = None,
                      cfg: dict | None = None) -> str:
    if not transcript.strip():
        raise LLMError("这场会议没有可用的转写内容")

    def _p(msg: str) -> None:
        if progress:
            try:
                progress(msg)
            except Exception as e:
                log_exc("llm.progress 回调异常", e)

    prof = model_profile.resolve(cfg)
    chunks = _chunk(transcript, model_profile.chunk_chars(prof))
    if len(chunks) > 1:
        _p(f"内容较长，分 {len(chunks)} 段提炼…")
        merged = _reduce(chunks, "（这些是同一场会议不同部分的分段要点，请合并去重，注意保持时间顺序与逻辑关系）",
                         cfg=cfg, progress=_p)
    else:
        merged = transcript

    dur = int((end - start).total_seconds() // 60)
    title = topic or "未命名会议"
    user = f"""会议主题（如已知）：{title}
会议时间：{start.strftime('%Y-%m-%d %H:%M')} — {end.strftime('%H:%M')}（约 {dur} 分钟）

以下是会议的自动转写稿，可能含口语、识别错误、重复片段：

--- 转写开始 ---
{merged}
--- 转写结束 ---

请输出会议纪要，结构如下（第一行必须是一级标题，即这场会议的标题，15 字以内）：

# 会议标题

## 会议摘要
3-5 句话说明这场会议在讨论什么、达成了什么。

## 讨论要点
按议题分小节，每个议题下用要点列出各方观点与关键信息。

## 关键结论
明确达成一致的结论；没有就写“本次会议未形成明确结论”。

## 行动项
用 Markdown 表格输出，列：| 事项 | 责任人 | 时间节点 | 备注 |
识别不出的写“待定”；没有行动项时输出一行“无”。

## 待确认 / 风险
需要后续确认、存在分歧或风险的点；没有就写“未提及”。
"""
    _p("正在生成会议纪要…")
    return chat([{"role": "system", "content": SYSTEM_MEETING}, {"role": "user", "content": user}],
                temperature=0.25, cfg=cfg)


def test_connection(cfg: dict | None = None) -> str:
    """只验证能不能通（不落盘、不改档案）。

    不走 `chat()`：它会把「200 + 空正文」当失败，而推理模型在小额度下很可能
    把 64 个 token 全用在思考上，这里只想知道「这个地址和 Key 通不通」。
    """
    c = _cfg(cfg)
    prof = model_profile.resolve(c)
    content, _, _ = _request(c, prof, [{"role": "user", "content": "回复两个字：可用"}], 64, 0.0)
    return content.strip() or "（有响应，但正文为空）"


# ------------------------------------------------------------------ 无 LLM 降级
def fallback_daily(segments: list[dict], day_label: str,
                   digests: list[dict] | None = None) -> str:
    lines = []
    for r in segments:
        t = (r.get("text") or "").strip()
        if not t:
            continue
        lines.append(f"- [{datetime.fromtimestamp(float(r.get('ts', 0))).strftime('%H:%M')}] {t}")
    body = "\n".join(lines) or "- 今天没有记录到内容"
    meeting_part = ""
    if digests:
        blocks = [f"### {d.get('title')}\n{d.get('digest', '')}" for d in digests]
        meeting_part = "\n\n## 会议纪要摘要\n" + "\n\n".join(blocks)
    return (
        f"## 今日概览\n未配置大模型，以下为原始转写流水（共 {len(lines)} 条）。\n\n"
        f"## 主要事项\n{body}{meeting_part}\n\n"
        "## 待办事项\n- [ ] 在“设置”中填写 LLM API Key 后重新生成，可获得结构化总结。\n"
    )
