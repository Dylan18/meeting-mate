"""LLM 层测试：分段、清洗、截断重试、5xx 重试、无 LLM 降级。

不联网：requests.post 用假响应替身，time.sleep 也被替换掉（否则重试要真等）。
"""
from __future__ import annotations

import pytest

from app import llm, model_profile


class FakeResp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text or str(payload)

    def json(self):
        return self._payload


def _ok(content, finish="stop"):
    return FakeResp(200, {"choices": [{"message": {"content": content}, "finish_reason": finish}]})


CFG = {"base_url": "http://fake/v1", "api_key": "sk-test", "model": "m", "timeout": 5}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    # 能力档案（学到的额度上限 / 不支持的思考字段等）会跨请求累积，用例之间必须隔离，
    # 否则前一个用例「服务端 500」会把 CFG 里的模型名记成不支持思考，影响后面的判断
    from app import model_profile
    model_profile.reset_cache()


def test_chunk_preserves_single_huge_line():
    text = "x" * (llm.CHUNK_CHARS + 500)
    chunks = llm._chunk(text)
    assert chunks == [text]          # 单行超长也必须完整保留，不能截断


def test_chunk_splits_on_line_boundaries():
    text = "\n".join(f"第{i}行" + "啊" * 100 for i in range(200))
    chunks = llm._chunk(text)
    assert len(chunks) > 1
    assert all(len(c) <= llm.CHUNK_CHARS + 200 for c in chunks)
    assert "".join(chunks).replace("\n", "") == text.replace("\n", "")


def test_clean_strips_code_fence():
    assert llm._clean("```markdown\n# 标题\n正文\n```") == "# 标题\n正文"
    assert llm._clean("  plain  ") == "plain"


def test_chat_retries_with_bigger_budget_on_length(monkeypatch):
    calls = []

    def fake_post(url, **kw):
        budget = __import__("json").loads(kw["data"])["max_tokens"]
        calls.append(budget)
        if len(calls) == 1:
            return _ok("前半段", finish="length")
        return _ok("完整内容", finish="stop")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.chat([{"role": "user", "content": "x"}], max_tokens=100, cfg=CFG) == "完整内容"
    assert len(calls) == 2
    assert calls[1] > calls[0]


def test_chat_marks_partial_when_still_truncated(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _ok("只有一半", finish="length"))
    out = llm.chat([{"role": "user", "content": "x"}], max_tokens=100, cfg=CFG)
    assert "可能不完整" in out
    assert "只有一半" in out


def test_chat_retries_on_503(monkeypatch):
    seq = [FakeResp(503, text="busy"), _ok("好了")]

    def fake_post(*a, **k):
        return seq.pop(0)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.chat([{"role": "user", "content": "x"}], cfg=CFG) == "好了"


def test_chat_raises_on_401(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(401, text="bad key"))
    with pytest.raises(llm.LLMError) as ei:
        llm.chat([{"role": "user", "content": "x"}], cfg=CFG)
    assert "401" in str(ei.value)


def test_chat_requires_key():
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "x"}], cfg={"base_url": "http://x/v1", "model": "m"})


def test_reduce_keeps_order(monkeypatch):
    """并发提炼必须按下标保序，否则拼回去的要点是乱的。"""
    def fake_chat(messages, max_tokens=0, temperature=0, cfg=None):
        return messages[-1]["content"][-3:]

    monkeypatch.setattr(llm, "chat", fake_chat)
    out = llm._reduce(["AAA-1", "BBB-2", "CCC-3"], "hint")
    assert out.index("-1") < out.index("-2") < out.index("-3")


def test_fallback_daily_without_llm():
    segs = [{"ts": 1700000000, "text": "开会讨论排期"}, {"ts": 1700000100, "text": ""}]
    body = llm.fallback_daily(segs, "2026-11-20")
    assert "开会讨论排期" in body
    assert "共 1 条" in body


def test_fallback_daily_includes_meeting_digests():
    body = llm.fallback_daily([], "2026-11-20", digests=[
        {"title": "排期会", "digest": "## 关键结论\n下周一上线"}
    ])
    assert "排期会" in body and "下周一上线" in body


# ---------------------------------------------------------------- 内容风控
BAD = "The request was rejected because it was considered high risk"


def test_is_refusal_recognizes_gateway_message():
    assert llm.is_refusal(BAD)
    assert llm.is_refusal("抱歉，我无法协助完成这个请求。")
    assert llm.is_refusal("I'm sorry, but I cannot help with that.")
    # 正常纪要里出现"风险"不能被误判
    assert not llm.is_refusal("## 待确认 / 风险\n- 上线时间有风险")
    assert not llm.is_refusal("## 会议摘要\n讨论了风控策略")


def test_chat_retries_refusal_then_succeeds(monkeypatch):
    seq = [_ok(BAD), _ok(BAD), _ok("## 会议摘要\n正常内容")]

    def fake_post(*a, **k):
        return seq.pop(0)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm.chat([{"role": "user", "content": "x"}], cfg=CFG)
    assert "正常内容" in out


def test_chat_raises_refused_after_retries(monkeypatch):
    """重试完仍被拒，必须抛错 —— 绝不能把这句话当模型回答返回。"""
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _ok(BAD))
    with pytest.raises(llm.LLMRefused) as ei:
        llm.chat([{"role": "user", "content": "x"}], cfg=CFG)
    assert "high risk" in str(ei.value)


def _ok_usage(content, finish="stop", reasoning=0):
    return FakeResp(200, {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"completion_tokens_details": {"reasoning_tokens": reasoning}},
    })


def test_chat_budget_adds_reasoning_tokens(monkeypatch):
    """推理模型的「思考」也吃 max_tokens，补额度要加上它这次烧掉的思考量。

    现场表现：本地 local_llm 上 max_tokens=300 时，300 全用在思考上，正文 0 字，
    finish_reason 却是 length —— 只按倍数放大不够，得把思考量补回去。
    """
    calls = []

    def fake_post(url, **kw):
        budget = __import__("json").loads(kw["data"])["max_tokens"]
        calls.append(budget)
        if len(calls) == 1:
            return _ok_usage("", finish="length", reasoning=900)
        return _ok_usage("日报正文", reasoning=300)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm.chat([{"role": "user", "content": "x"}], max_tokens=1200, cfg=CFG)
    assert out == "日报正文"
    assert calls[1] >= 1200 + 900, f"没把思考量补进额度: {calls}"


def test_chat_raises_when_all_budget_burned_on_reasoning(monkeypatch):
    """拉满额度还只有空正文 → 必须报错，不能返回一句横幅。

    以前这里返回「> ⚠️ 输出达到模型上限」当正文，调用方当成成功，写出了一份空日报。
    """
    monkeypatch.setattr(llm.requests, "post",
                        lambda *a, **k: _ok_usage("", finish="length", reasoning=8000))
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "x"}], max_tokens=100, cfg=CFG)


def test_reduce_strips_warning_banner(monkeypatch):
    """分段提炼的横幅不能拼进下一步提示词。"""
    assert llm._strip_banner("> ⚠️ 输出达到模型上限，以下内容可能不完整。\n\n要点一") == "要点一"
    assert llm._strip_banner("要点一") == "要点一"


def test_chat_disables_thinking_for_summarising(monkeypatch):
    """整理类任务关掉思考：推理模型的思考会挤占 max_tokens，把正文挤没。"""
    seen = {}

    def fake_post(url, **kw):
        seen.clear()
        seen.update(__import__("json").loads(kw["data"]))
        return _ok("正文")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    llm.chat([{"role": "user", "content": "x"}], max_tokens=100, cfg=dict(CFG, model="m1"))
    assert seen.get("chat_template_kwargs") == {"enable_thinking": False}


def test_chat_falls_back_when_server_rejects_thinking_flag(monkeypatch):
    """服务端不认这个字段（400）时自动去掉重发，并记住别再发。"""
    payloads = []

    def fake_post(url, **kw):
        body = __import__("json").loads(kw["data"])
        payloads.append(body)
        if "chat_template_kwargs" in body:
            return FakeResp(400, text='{"error":"unknown field chat_template_kwargs"}')
        return _ok("正文")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm.chat([{"role": "user", "content": "x"}], max_tokens=100, cfg=dict(CFG, model="m400"))
    assert out == "正文"
    assert "chat_template_kwargs" not in payloads[-1]
    assert model_profile.resolve(dict(CFG, model="m400"))["thinking"]["mode"] == "none"


# ---------------------------------------------------------------- 换模型时的兼容性
# 设置面板里能一键切的几家网关（DeepSeek / 通义 / Kimi / 智谱 / 硅基 / Ollama）行为各不相同：
# 有的直接忽略未知字段，有的 400 报错，有的连 max_tokens 都只给 4K。换过去不能把功能弄坏。


def test_switching_to_gateway_that_ignores_unknown_field(monkeypatch):
    """大多数中转网关会静默忽略 chat_template_kwargs —— 正常出结果，不该记进黑名单。"""
    seen = {}

    def fake_post(url, **kw):
        seen.update(__import__("json").loads(kw["data"]))
        return _ok("日报正文")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm.chat([{"role": "user", "content": "x"}], max_tokens=100,
                   cfg=dict(CFG, model="ignores-everything"))
    assert out == "日报正文"
    assert model_profile.resolve(
        dict(CFG, model="ignores-everything"))["thinking"]["mode"] != "none"


def test_switching_to_gateway_that_500s_on_unknown_field(monkeypatch):
    """有的网关不是 400 而是 500（内部反序列化炸了）。同样要能自动退回。"""
    def fake_post(url, **kw):
        body = __import__("json").loads(kw["data"])
        if "chat_template_kwargs" in body:
            return FakeResp(500, text='{"error":"failed to parse request body"}')
        return _ok("日报正文")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm.chat([{"role": "user", "content": "x"}], max_tokens=100,
                   cfg=dict(CFG, model="m500"))
    assert out == "日报正文"
    assert model_profile.resolve(dict(CFG, model="m500"))["thinking"]["mode"] == "none"


def test_switching_to_model_with_small_output_cap(monkeypatch):
    """glm-4-flash 这类输出上限只有 4K：发 8000 会被打回，要能自己砍到能用的额度。"""
    budgets = []

    def fake_post(url, **kw):
        body = __import__("json").loads(kw["data"])
        budgets.append(body["max_tokens"])
        if body["max_tokens"] > 4096:
            return FakeResp(400, text='{"error":{"code":"1214","message":"max_tokens is too large"}}')
        return _ok_usage("完整正文", finish="length", reasoning=2000)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm.chat([{"role": "user", "content": "x"}], max_tokens=8000,
                   cfg=dict(CFG, model="small-cap"))
    assert out.endswith("完整正文")          # 触顶但仍保留了正文，带横幅
    assert model_profile.resolve(dict(CFG, model="small-cap"))["max_output"] <= 4096
    # 前两次是探路（服务端拒了），学会上限之后不能再发超限额度
    assert budgets[0] > 4096 and budgets[-1] <= 4096, budgets
    assert model_profile.resolve(
        dict(CFG, model="small-cap"))["thinking"]["mode"] != "none", \
        "额度问题被误判成不支持关思考的字段"


def test_empty_body_with_stop_raises(monkeypatch):
    """200 + finish=stop + 空正文（正文塞进 reasoning_content）→ 报错，不写空日报。"""
    monkeypatch.setattr(llm.requests, "post",
                        lambda *a, **k: FakeResp(200, {
                            "choices": [{"message": {"content": "", "reasoning_content": "思考…"},
                                         "finish_reason": "stop"}]}))
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "x"}], max_tokens=100, cfg=CFG)


def test_reduce_halves_chunk_when_context_too_small(monkeypatch):
    """换到小上下文模型（Kimi 8k 之类）时，9000 字一块装不下 → 对半切开重来。

    报错不是「换模型不行」，而是块太大；自己拆开就行，不用用户去改配置。
    """
    import json as _json

    seen = []

    def fake_post(url, **kw):
        user = _json.loads(kw["data"])["messages"][-1]["content"]
        seen.append(len(user))
        if len(user) > 3000:
            return FakeResp(400, text='{"error":{"message":"This model\'s maximum context length is 8192 tokens"}}')
        return _ok("要点")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm._reduce(["字" * 6000, "字" * 6000], "风格", cfg=CFG)
    assert "要点" in out
    # 每块先用原尺寸探一次（注定被拒），拆开后的请求都必须落在能装下的长度内
    assert len([s for s in seen if s > 3000]) <= 2, f"探路次数过多: {seen}"
    assert all(s <= 3000 for s in seen[-2:]), f"切完还是超长: {seen}"


def test_reduce_does_not_swallow_other_errors(monkeypatch):
    """鉴权失败这类错误不能被当成「块太大」去切分，必须原样抛出。"""
    monkeypatch.setattr(llm.requests, "post",
                        lambda *a, **k: FakeResp(401, text='{"error":"invalid api key"}'))
    with pytest.raises(llm.LLMError) as ei:
        llm._reduce(["甲" * 6000, "乙" * 6000], "风格", cfg=CFG)
    assert "401" in str(ei.value)
