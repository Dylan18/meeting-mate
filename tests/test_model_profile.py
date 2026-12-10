"""模型能力档案：预置、优先级、落盘、派生量。

这张表的正确性直接决定「换个模型还能不能跑」：块切大了第一晚就报错，
切小了白跑几十次请求；额度给少了推理模型把 token 全用在思考上。
"""
from __future__ import annotations

import json

import pytest

from app import model_profile as mp

BASE = "http://ce-cv-3680/local-llm/v1"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "PROFILE_PATH", tmp_path / "model_profiles.json")
    mp.reset_cache()


def test_unknown_model_falls_back_to_safe_defaults():
    p = mp.resolve({"base_url": "https://api.example.com/v1", "model": "某个没见过的模型"})
    assert p["context_window"] == mp.DEFAULTS["context_window"]
    assert p["max_output"] == mp.DEFAULTS["max_output"]
    assert p["source"] == "default"


def test_preset_matches_model_family():
    p = mp.resolve({"base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"})
    # 8K 上下文 + 4K 输出：这是用户踩过的坑，必须比默认值小
    assert (p["context_window"], p["max_output"]) == (8192, 4096)
    assert p["source"] == "preset"


def test_preset_handles_org_prefixed_model_name():
    """硅基流动写作 Qwen/Qwen2.5-7B-Instruct，前缀匹配必须能剥掉 org 段。"""
    p = mp.resolve({"base_url": "https://api.siliconflow.cn/v1",
                    "model": "Qwen/Qwen2.5-7B-Instruct"})
    assert p["context_window"] == 131072


def test_reasoning_model_is_marked_forced():
    """deepseek-reasoner 关不掉思考，只能给它留够额度 —— 标记错了会一直空日报。"""
    p = mp.resolve({"base_url": "https://api.deepseek.com/v1", "model": "deepseek-reasoner"})
    assert p["thinking"]["mode"] == "forced"


def test_gpt5_needs_max_completion_tokens_and_no_temperature():
    p = mp.resolve({"base_url": "https://api.openai.com/v1", "model": "gpt-5.1"})
    assert p["max_tokens_field"] == "max_completion_tokens"
    assert p["temperature"] is False


def test_local_endpoint_assumes_small_context():
    p = mp.resolve({"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:7b"})
    assert p["context_window"] <= 131072


def test_profile_is_keyed_by_base_url_and_model(tmp_path):
    """同名模型在不同网关上是两份能力，不能互相串。"""
    mp.remember("http://a/v1", "local_llm", max_output=2048, source="learned")
    a = mp.resolve({"base_url": "http://a/v1", "model": "local_llm"})
    b = mp.resolve({"base_url": "http://b/v1", "model": "local_llm"})
    assert a["max_output"] == 2048
    assert b["max_output"] == mp.DEFAULTS["max_output"]
    assert mp.key("http://a/v1/", "m") == mp.key("http://a/v1", "m"), "尾部斜杠不该产生两份档案"


def test_user_override_beats_everything():
    mp.remember(BASE, "local_llm", max_output=1024, context_window=4096, source="probe")
    p = mp.resolve({"base_url": BASE, "model": "local_llm",
                    "overrides": {"max_output_tokens": 8000, "context_window": 65536}})
    assert (p["max_output"], p["context_window"]) == (8000, 65536)
    assert p["source"] == "user"


def test_override_can_force_thinking_on():
    p = mp.resolve({"base_url": BASE, "model": "local_llm",
                    "overrides": {"thinking": "none"}})
    assert p["thinking"]["mode"] == "none"


def test_remember_persists_across_reload():
    mp.remember(BASE, "local_llm", max_output=3000, thinking={"mode": "off",
                                                              "dialect": "enable_thinking"},
                source="probe", verified=True)
    mp.reset_cache()                      # 模拟重启：内存清空，只剩磁盘
    p = mp.resolve({"base_url": BASE, "model": "local_llm"})
    assert p["max_output"] == 3000
    assert p["thinking"]["dialect"] == "enable_thinking"
    assert p["verified"] is True
    raw = json.loads(mp.PROFILE_PATH.read_text(encoding="utf-8"))
    assert mp.key(BASE, "local_llm") in raw


def test_remember_merges_thinking_instead_of_replacing():
    mp.remember(BASE, "m", thinking={"mode": "off", "dialect": "thinking_type"})
    mp.remember(BASE, "m", thinking={"mode": "none"})
    p = mp.resolve({"base_url": BASE, "model": "m"})
    # mode 变了，但 dialect 这种子键不该被抹掉
    assert p["thinking"] == {"mode": "none", "dialect": "thinking_type"}


def test_chunk_shrinks_for_small_context_models():
    small = mp.resolve({"base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"})
    big = mp.resolve({"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"})
    assert mp.chunk_chars(small) < mp.chunk_chars(big)
    # 8K 模型：9000 字一块装不下，必须明显小于旧的写死值
    assert mp.chunk_chars(small) < 3500


def test_chunk_is_capped_even_for_huge_context():
    huge = {"context_window": 1000000, "max_output": 8192}
    assert mp.chunk_chars(huge) == mp.CHUNK_MAX


def test_initial_budget_leaves_room_for_body():
    p = {"context_window": 32768, "max_output": 8192}
    b = mp.initial_budget(p)
    assert 0.4 * 8192 <= b <= 0.7 * 8192, b
    # 输出上限只有 4K 的模型，起点不能超过它
    assert mp.initial_budget({"context_window": 8192, "max_output": 4096}) <= 4096


def test_describe_mentions_effective_thinking():
    p = mp.resolve({"base_url": BASE, "model": "local_llm"})
    text = mp.describe(p)
    assert "上下文" in text and "输出上限" in text
    forced = mp.resolve({"base_url": "https://api.deepseek.com/v1", "model": "deepseek-reasoner"})
    assert "无法关闭" in mp.describe(forced)


# ---------------------------------------------------------------- 思考 开/关 + 强度
def test_user_can_switch_thinking_on():
    """界面上把「思考」打开，档案要真的变成 on，而不是只覆盖 dialect。"""
    p = mp.resolve({"base_url": BASE, "model": "local_llm",
                    "overrides": {"thinking": "on"}})
    assert p["thinking"]["mode"] == "on"
    assert p["thinking"]["dialect"] == "chat_template_kwargs"
    assert p["source"] == "user"
    assert mp.thinking_patch(p) == {"chat_template_kwargs": {"enable_thinking": True}}


def test_user_effort_only_accepted_on_reasoning_effort_dialect():
    """强度分级只有 reasoning_effort 一族认，别的方言给档位会被拒。"""
    gpt = mp.resolve({"base_url": "https://api.openai.com/v1", "model": "gpt-5",
                      "overrides": {"thinking": "on", "effort": "high"}})
    assert mp.supports_effort(gpt)
    assert mp.thinking_patch(gpt) == {"reasoning_effort": "high"}

    local = mp.resolve({"base_url": BASE, "model": "local_llm",
                        "overrides": {"thinking": "on", "effort": "high"}})
    assert not mp.supports_effort(local)
    # 不认强度的方言，打开思考就只发「开」，不能塞档位进去
    assert mp.thinking_patch(local) == {"chat_template_kwargs": {"enable_thinking": True}}


def test_effort_without_value_falls_back_to_medium():
    p = mp.resolve({"base_url": "https://api.openai.com/v1", "model": "gpt-5",
                    "overrides": {"thinking": "on"}})
    assert mp.thinking_patch(p) == {"reasoning_effort": "medium"}


def test_bogus_effort_is_dropped():
    p = mp.resolve({"base_url": "https://api.openai.com/v1", "model": "gpt-5",
                    "overrides": {"thinking": "on", "effort": "超高"}})
    assert p["effort"] is None


def test_thinking_off_ignores_effort():
    p = mp.resolve({"base_url": "https://api.openai.com/v1", "model": "gpt-5",
                    "overrides": {"thinking": "none"}})
    assert mp.thinking_patch(p) == {}


def test_forced_model_cannot_be_switched_on_at_ui_level():
    """强制思考的模型，describe 要能让人看懂为什么开关点不动。"""
    p = mp.resolve({"base_url": "https://api.deepseek.com/v1", "model": "deepseek-reasoner"})
    assert p["thinking"]["mode"] == "forced"
    assert "无法关闭" in mp.describe(p)


def test_describe_shows_effort_label():
    p = mp.resolve({"base_url": "https://api.openai.com/v1", "model": "gpt-5",
                    "overrides": {"thinking": "on", "effort": "low"}})
    assert "强度 低" in mp.describe(p)


# ---------------------------------------------------------------- 上下文窗口手填
def test_context_override_wins_over_probe():
    p = mp.resolve({"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat",
                    "overrides": {"context_window": 131072}})
    assert p["context_window"] == 131072
    assert p["source"] == "user"
    # 分块要跟着手填的窗口一起变，否则填了也白填
    assert mp.chunk_chars(p) > mp.chunk_chars(mp.resolve(
        {"base_url": "https://api.deepseek.com/v1", "model": "moonshot-v1-8k"}))


def test_clearing_context_override_falls_back_to_preset():
    """界面上把「上下文窗口」清空要真的回到自动，不能被旧值钉死。"""
    cfg = {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat",
           "overrides": {"context_window": 131072}}
    assert mp.resolve(cfg)["context_window"] == 131072
    cfg["overrides"]["context_window"] = None
    mp.reset_cache()
    assert mp.resolve(cfg)["context_window"] == mp.preset(BASE, "deepseek-chat")["context_window"]


def test_context_override_is_clamped_to_sane_range():
    tiny = mp.resolve({"base_url": BASE, "model": "local_llm",
                       "overrides": {"context_window": 512}})
    assert tiny["context_window"] >= 2048
