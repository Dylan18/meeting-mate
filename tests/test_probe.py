"""连接测试的探测逻辑：输出上限、思考方言、静默失败识别。

换模型时用户只会改三个字段，剩下全靠这里的探测 + 记录。探测判断错了，
晚上跑日报就会空正文或者慢十倍，所以每条分支都要有用例。
"""
from __future__ import annotations

import json

import pytest

from app import model_profile as mp
from app import probe
from app.llm import LLMError

CFG = {"base_url": "http://fake/v1", "api_key": "sk-test", "model": "m", "timeout": 5}


class Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text or json.dumps(payload or {})

    def json(self):
        return self._payload


def _ok(reasoning=0, content="4"):
    return Resp(200, {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"completion_tokens_details": {"reasoning_tokens": reasoning}},
    })


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "PROFILE_PATH", tmp_path / "model_profiles.json")
    mp.reset_cache()
    # 探测会顺手拉模型列表：不拦就会真的发网络请求
    monkeypatch.setattr(probe.requests, "get", lambda *a, **k: Resp(404, text="no models"))


def _post_script(monkeypatch, handler):
    calls = []

    def fake_post(url, **kw):
        body = json.loads(kw["data"])
        calls.append(body)
        return handler(body)

    monkeypatch.setattr(probe.requests, "post", fake_post)
    return calls


def test_model_list_and_context_metadata(monkeypatch):
    monkeypatch.setattr(probe.requests, "get", lambda *a, **k: Resp(200, {
        "data": [
            {"id": "m", "context_length": 65536, "max_completion_tokens": 8192},
            {"id": "other"},
        ]}))
    out = probe.fetch_models(CFG)
    assert out["models"] == ["m", "other"]
    assert out["meta"]["m"] == {"context_window": 65536, "max_output": 8192}


def test_detect_skips_thinking_field_when_model_does_not_think(monkeypatch):
    """本来不思考的模型别发关思考的字段：严格网关会当未知字段 400。"""
    calls = _post_script(monkeypatch, lambda body: _ok(reasoning=0))
    prof, summary = probe.detect(CFG)
    assert prof["thinking"]["mode"] == "none"
    assert len(calls) == 1, "既然不思考，就不该再多发四次方言探测"
    assert "上下文" in summary
    # 档案要真的落盘，晚上跑日报时直接读
    assert mp.resolve(CFG)["thinking"]["mode"] == "none"


def test_detect_finds_first_dialect_that_actually_stops_thinking(monkeypatch):
    """thinking.type 被收下但仍在思考（静默失败）→ 必须继续试下一种。"""
    def handler(body):
        if "thinking" in body:
            return _ok(reasoning=31)          # 收下了，照样思考
        if "enable_thinking" in body:
            return _ok(reasoning=0)
        return _ok(reasoning=200)             # 基线：会思考

    _post_script(monkeypatch, handler)
    prof, summary = probe.detect(CFG)
    assert prof["thinking"] == {"mode": "off", "dialect": "enable_thinking", "verified": True}
    assert "thinking_type" in summary, "静默失败的写法要告诉用户"


def test_detect_marks_forced_when_no_dialect_works(monkeypatch):
    """四种写法都被收下但都还在思考（Kimi K3 那类）→ 记成关不掉，别再白试。"""
    _post_script(monkeypatch, lambda body: _ok(reasoning=120))
    prof, summary = probe.detect(CFG)
    assert prof["thinking"]["mode"] == "forced"
    assert "无法关闭" in mp.describe(prof)
    assert "关不掉" in summary


def test_detect_downgrades_output_cap(monkeypatch):
    """只能吃 4K 输出的模型：发 8K 被 400 打回，二分降到能用的额度。"""
    budgets = []

    def handler(body):
        budget = body.get("max_tokens") or body.get("max_completion_tokens")
        budgets.append(budget)
        if budget > 4096:
            return Resp(400, text='{"error":"max_tokens is too large"}')
        return _ok(reasoning=0)

    _post_script(monkeypatch, handler)
    prof, _ = probe.detect(CFG)
    assert prof["max_output"] == 4096
    assert budgets[0] == mp.DEFAULTS["max_output"] and budgets[-1] == 4096


def test_detect_switches_to_max_completion_tokens(monkeypatch):
    """OpenAI 新模型不认 max_tokens，只认 max_completion_tokens。"""
    def handler(body):
        if "max_tokens" in body:
            return Resp(400, text="Unsupported parameter: 'max_tokens' is not supported. "
                                 "Use 'max_completion_tokens' instead.")
        return _ok(reasoning=0)

    _post_script(monkeypatch, handler)
    prof, _ = probe.detect(CFG)
    assert prof["max_tokens_field"] == "max_completion_tokens"
    assert mp.resolve(CFG)["max_tokens_field"] == "max_completion_tokens"


def test_detect_rejects_bad_key_without_writing_profile(monkeypatch):
    _post_script(monkeypatch, lambda body: Resp(401, text='{"error":"invalid api key"}'))
    with pytest.raises(LLMError) as ei:
        probe.detect(CFG)
    assert "鉴权" in str(ei.value)
    assert mp.all_profiles() == {}, "测试失败不能留下半份档案"


def test_detect_rejects_unknown_model(monkeypatch):
    _post_script(monkeypatch, lambda body: Resp(404, text='{"error":"model not found"}'))
    with pytest.raises(LLMError) as ei:
        probe.detect(CFG)
    assert "模型名" in str(ei.value)


def test_detect_requires_model_and_key():
    with pytest.raises(LLMError):
        probe.detect({"base_url": "http://fake/v1", "api_key": "sk"})
    with pytest.raises(LLMError):
        probe.detect({"base_url": "http://fake/v1", "model": "m"})


def test_model_not_found_disguised_as_503_is_not_retried(monkeypatch):
    """有的网关把「模型不存在」包成 503 + model_not_found：重试没用，要说人话。

    真实报文：{"error":{"code":"model_not_found","message":"分组 default 下模型
    xxx 无可用渠道（distributor）"}}，用户看到这个只会以为「测试坏了」。
    """
    calls = _post_script(monkeypatch, lambda body: Resp(
        503, text='{"error":{"code":"model_not_found","message":"无可用渠道"}}'))
    monkeypatch.setattr(probe.time, "sleep", lambda *_: None)
    with pytest.raises(LLMError) as ei:
        probe.detect(CFG)
    msg = str(ei.value)
    assert "不可用" in msg and "模型名" in msg
    assert len(calls) == 1, "模型名错的时候不该退避重试"


def test_gateway_hiccup_503_is_retried(monkeypatch):
    """网关重启吐的裸 503 是暂时性的，应该自己再试，别让用户看到红字。"""
    calls = _post_script(monkeypatch, lambda body: Resp(503, text="upstream busy")
                         if len(calls) < 2 else _ok(reasoning=0))
    monkeypatch.setattr(probe.time, "sleep", lambda *_: None)
    prof, _ = probe.detect(CFG)
    assert prof["thinking"]["mode"] == "none"
    assert len(calls) == 2, "第一次 503 应自动重试一次，第二次拿到 200 就够"


def test_concurrent_detect_is_serialized(monkeypatch):
    """保存设置会在后台探一次，用户紧接着点「测试」：两个探测不能同时打网关。"""
    import threading as th
    gate = th.Event()
    entered = th.Event()

    def slow(body):
        entered.set()
        gate.wait(5)
        return _ok(reasoning=0)

    _post_script(monkeypatch, slow)
    t = th.Thread(target=probe.detect, args=(CFG,), daemon=True)
    t.start()
    assert entered.wait(3)
    # 第二个探测应该被锁挡在外面，而不是并发发请求
    assert probe._probe_lock.locked()
    gate.set()
    t.join(5)
    assert not probe._probe_lock.locked()
