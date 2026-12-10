/* 桌面助理 · 前端逻辑 */
(function () {
  "use strict";
  function report(msg) {
    try {
      window.__errs = (window.__errs || []).concat([String(msg)]);
      // 后端日志留痕：界面出错时不能一点痕迹都没有
      const api = window.pywebview && window.pywebview.api;
      if (api && api.js_error) api.js_error(String(msg).slice(0, 500));
    } catch (e) {}
  }
  window.addEventListener("error", function (e) {
    report((e.message || "error") + " @ " + (e.filename || "").split("/").pop() + ":" + (e.lineno || 0));
  });
  window.addEventListener("unhandledrejection", function (e) {
    var r = e.reason;
    report("promise: " + ((r && (r.message || r)) || "unknown"));
  });
  window.__report = report;
})();

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const py = () => (window.pywebview && window.pywebview.api) || null;

  let seq = 0;
  let state = { listening: false, meeting: null, count: 0, busy: "", asr: {}, llm_ready: false };
  let lastText = "";
  let tickTimer = null;
  let pollTimer = null;
  let histItems = [];
  let histSelected = null;
  let mtPath = null;
  let mtTab = "minutes";

  // ---------------------------------------------------------------- 工具
  function hhmm(ts) {
    const d = new Date(ts * 1000);
    return String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0");
  }
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  let toastTimer = null;
  function toast(msg, kind) {
    const t = $("toast");
    if (!msg) { t.classList.remove("show"); return; }
    t.textContent = msg.length > 70 ? msg.slice(0, 70) + "…" : msg;
    t.className = "toast show" + (kind === "err" ? " err" : kind === "ok" ? " ok" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 4200);
  }

  // ---------------------------------------------------------------- 字幕
  function addLine(rec) {
    const feed = $("feed");
    const empty = $("empty");
    if (empty) empty.remove();

    const line = el("div", "line" + (rec.scope === "meeting" ? " meeting" : ""));
    line.appendChild(el("span", "t", hhmm(rec.ts)));
    line.appendChild(el("span", "c", rec.text || ""));

    const nearBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 90;
    feed.appendChild(line);
    while (feed.children.length > 400) feed.removeChild(feed.firstChild);
    if (nearBottom) feed.scrollTop = feed.scrollHeight;
    lastText = rec.text || "";
  }

  // 空状态由 index.html 里的静态 #empty 承担，不需要 JS 再造一份


  // ---------------------------------------------------------------- 状态渲染
  function applyState(s) {
    state = s;

    // 状态点与文案
    const dot = $("dot");
    const st = $("statusText");
    const audio = s.audio || { ok: true, msg: "" };
    dot.className = "dot";
    if (audio.ok === false) {
      dot.classList.add("err");
      st.textContent = "录音异常";
    } else if (s.busy) {
      dot.classList.add("busy");
      st.textContent = s.busy;
    } else if (s.meeting) {
      dot.classList.add("meeting");
      st.textContent = "会议记录中";
    } else if (s.listening) {
      dot.classList.add("on");
      st.textContent = "正在监听";
    } else {
      dot.classList.add("idle");
      st.textContent = "未开始";
    }

    // 音频降级提示：绿点但没录到是最坏的情况，必须显式说明
    const warn = $("audioWarn");
    if (warn) {
      if (audio.ok === false && audio.msg) {
        warn.textContent = audio.msg;
        warn.className = "audio-warn show";
      } else if (audio.hint) {
        warn.textContent = audio.hint;
        warn.className = "audio-warn show warn";
      } else {
        warn.textContent = "";
        warn.className = "audio-warn";
      }
    }

    // 按钮
    const bl = $("btnListen");
    bl.textContent = s.listening ? "暂停监听" : "开始监听";
    bl.className = "btn primary" + (s.listening ? " stop" : "");

    const bm = $("btnMeeting");
    bm.textContent = s.meeting ? "结束会议" : "开始会议";
    bm.className = "btn " + (s.meeting ? "danger" : "outline-danger");

    // 监听按钮不跟着 busy 禁用：生成日报/纪要跟采集互不影响，
    // 之前禁用会把这个点击静默吞掉，用户以为"点了没反应"
    const lock = !!s.busy;
    bl.disabled = false;
    bm.disabled = lock;
    $("btnDaily").disabled = lock;

    // 计数
    $("count").textContent = "今天 " + (s.count || 0) + " 条";

    // 页脚
    const asr = s.asr || {};
    const map = { ready: "就绪", loading: "加载中", error: "异常", idle: "未启动" };
    const fa = $("footAsr");
    fa.textContent = "识别 · " + (map[asr.status] || "未启动");
    fa.style.color = asr.status === "ready" ? "#12A150"
      : asr.status === "error" ? "#E5484D" : "";
    fa.title = asr.text || "";
    const fl = $("footLlm");
    fl.textContent = s.llm_ready ? "LLM 已配置" : "LLM 未配置";
    fl.style.color = s.llm_ready ? "#12A150" : "#E8A33D";

    updateClock();
  }

  function updateClock() {
    const c = $("clock");
    if (state.busy) { c.textContent = ""; return; }
    if (state.meeting && state.meeting.start) {
      const sec = Math.max(0, Math.floor((Date.now() - new Date(state.meeting.start).getTime()) / 1000));
      c.textContent = "会议 " + String(Math.floor(sec / 60)).padStart(2, "0") + ":" + String(sec % 60).padStart(2, "0");
    } else if (state.listening) {
      const d = new Date();
      c.textContent = String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0");
    } else {
      c.textContent = "";
    }
  }

  // ---------------------------------------------------------------- 事件
  function handleEvent(ev) {
    const d = ev.data;
    switch (ev.kind) {
      case "text":
        addLine(d);
        break;
      case "level":
        setLevel($("mMic"), d && d[0]);
        setLevel($("mSys"), d && d[1]);
        break;
      case "asr_status":
        if (d && d.status === "error") toast(d.text, "err");
        break;
      case "audio_state":
        if (d && d.ok === false) toast(d.msg || "录音异常", "err");
        break;
      case "daily_failed":
        toast("日报生成失败，已暂停自动重试（30 分钟后重试）", "err");
        break;
      case "hint":
        // 条状提示由 applyState 渲染；这里只把新出现的提示轻推一下
        if (d) toast(String(d));
        break;
      case "notice":
        toast(String(d || ""));
        break;
      case "error":
        toast(String(d || ""), "err");
        break;
      case "report_ready":
        toast((d.kind === "meeting" ? "会议纪要" : "日报") +
              (d.engine === "local" ? "已生成（本地整理）" : "已生成"), "ok");
        if (d.kind === "meeting") openMeeting(d.path);
        else openHistoryTo(d.path);
        break;
      case "meeting_started":
        toast("会议记录已开始", "ok");
        break;
      case "meeting_ended":
        toast("会议已结束，正在生成纪要…");
        break;
      default:
        break;
    }
  }

  const levelSmooth = { mic: 0, sys: 0 };
  function setLevel(node, v) {
    if (!node) return;
    const key = node.classList.contains("mic") ? "mic" : "sys";
    const val = Math.max(0, Math.min(1, v || 0));
    const mapped = val <= 0.00001 ? 0 : Math.min(1, (Math.log10(val) + 4) / 4);
    levelSmooth[key] = levelSmooth[key] * 0.55 + mapped * 0.45;
    node.style.width = (levelSmooth[key] * 100).toFixed(1) + "%";
  }

  // ---------------------------------------------------------------- 轮询
  let pollFails = 0;
  function markBroken(msg) {
    const fa = $("footAsr");
    if (fa) { fa.textContent = msg; fa.style.color = "#E5484D"; fa.title = "界面与后台通信失败"; }
  }

  async function pollLoop() {
    const api = py();
    if (!api) {
      pollFails++;
      if (pollFails === 12) markBroken("未连接后台");
    } else {
      try {
        const r = await api.poll(seq);
        if (r) {
          if (r.gap) toast("部分较早的记录已滚出内存缓存（磁盘上的记录仍在）");
          seq = r.seq;
          (r.events || []).forEach(handleEvent);
          applyState(r.state);
        }
        pollFails = 0;
      } catch (e) {
        pollFails++;
        // 连续失败才提示，避免模型加载时的瞬时异常刷屏
        if (pollFails === 12) markBroken("通信异常");
      }
    }
    clearTimeout(pollTimer);
    pollTimer = setTimeout(pollLoop, 260);
  }

  // ---------------------------------------------------------------- 动作
  async function toggleListen() {
    const api = py();
    if (!api) { toast("后台还没连上，请稍后重试", "err"); return; }
    try { applyState(await api.toggle_listen()); } catch (e) { toast("操作失败", "err"); }
  }
  async function toggleMeeting() {
    const api = py();
    if (!api) { toast("后台还没连上，请稍后重试", "err"); return; }
    try { applyState(await api.toggle_meeting()); } catch (e) { toast("操作失败", "err"); }
  }
  async function makeDaily() {
    const api = py();
    if (!api) { toast("后台还没连上，请稍后重试", "err"); return; }
    toast("正在整理今天的记录…");
    try { await api.make_daily(null); } catch (e) { toast("生成失败", "err"); }
  }
  function openPath(p) {
    const api = py(); if (api && p) api.open_path(p);
  }

  // ---------------------------------------------------------------- 设置
  async function openSettings() {
    const api = py(); if (!api) return;
    try {
      const s = await api.get_settings();
      const dev = await api.get_devices();

      $("cbMic").checked = !!s.mic_enabled;
      $("cbSys").checked = !!s.system_audio;
      $("selModel").value = s.asr_model || "sensevoice";
      $("selLang").value = s.asr_language || "auto";
      $("cbDaily").checked = !!s.daily_report_enabled;
      $("inTime").value = s.daily_report_time || "18:30";
      $("cbTop").checked = !!s.always_on_top;
      $("cbAuto").checked = s.auto_listen !== false;

      const sel = $("selMic");
      sel.innerHTML = "";
      sel.appendChild(new Option("自动选择", ""));
      (dev.mic || []).forEach((d) => sel.appendChild(new Option(d.name, d.id)));
      sel.value = s.mic_device_id || "";

      const llm = s.llm || {};
      $("inBase").value = llm.base_url || "";
      $("inKey").value = llm.api_key || "";
      $("inModel").value = llm.model || "";
      $("testMsg").textContent = "";
      $("llmProfile").textContent = s.llm_profile ? "当前生效：" + s.llm_profile : "";
      $("modelList").innerHTML = "";
      applyLlmCap(s.llm_cap);
      // 已保存的手填值要回显到下拉里，否则「打开设置」看起来像被重置成了自动
      setCtxSelect((llm.overrides || {}).context_window);
      syncCtxHint();

      openSheet("sheetSettings");
    } catch (e) {
      report("openSettings: " + (e && e.message));
      toast("打开设置失败：" + (e && e.message), "err");
    }
  }

  // 思考 / 推理强度两个控件按模型能力开关：能关才能关，能分级才能选档。
  // 用户不需要知道背后是 thinking.type 还是 chat_template_kwargs。
  let llmCap = {};

  function syncEffort() {
    const c = llmCap;
    const cb = $("cbThink");
    const sel = $("selEffort");
    const eh = $("effortHint");
    if (!cb || !sel || !eh) return;
    const usable = !cb.disabled && cb.checked && !!c.effort_supported;
    sel.disabled = !usable;
    if (!c.effort_supported) {
      eh.textContent = "该模型只支持「开 / 关」，不支持强度分级。";
    } else if (!cb.checked) {
      eh.textContent = "打开思考后才能选强度。";
    } else {
      eh.textContent = "档位越高越费额度、越慢。";
    }
    eh.style.color = "#7A8494";
  }

  function applyLlmCap(cap) {
    llmCap = cap || {};
    const c = llmCap;
    const mode = c.thinking || "none";
    const dialect = c.dialect || "none";
    const cb = $("cbThink");
    const sel = $("selEffort");
    const th = $("thinkHint");
    if (!cb || !sel || !th) return;
    const controllable = dialect !== "none" && mode !== "forced";
    cb.checked = mode === "on" || mode === "forced";
    cb.disabled = !controllable;
    sel.value = c.effort || "";

    if (mode === "forced") {
      th.textContent = "该模型强制思考，关不掉。日报/纪要会被思考占用额度，建议改用非推理版本。";
      th.style.color = "#E5484D";
    } else if (dialect === "none") {
      th.textContent = "该模型没有思考开关（本来就不思考，或服务商不提供开关）。";
      th.style.color = "#7A8494";
    } else {
      th.textContent = "日报/纪要是改写任务，一般建议关闭，省时间也省额度。";
      th.style.color = "#7A8494";
    }

    // 上下文窗口：只给常用枚举，「自动」就是用探测值。分块大小跟着它走。
    syncCtxHint();
    syncEffort();
  }

  // 把已保存的手填值放回下拉。老版本可能存过不在枚举里的值（比如 131072），
  // 临时补一项，避免「一打开设置就变成自动」把用户的选择悄悄丢掉。
  function setCtxSelect(bytes) {
    const sel = $("selCtx");
    if (!sel) return;
    const k = bytes ? Math.round(bytes / 1024) : 0;
    if (k) {
      const hit = Array.prototype.some.call(sel.options, (o) => o.value === String(k));
      if (!hit) sel.add(new Option(k + "K（已保存）", String(k)));
    }
    sel.value = k ? String(k) : "";
  }

  function syncCtxHint() {
    const sel = $("selCtx");
    const ch = $("ctxHint");
    if (!sel || !ch) return;
    const k0 = llmCap.context ? Math.round(llmCap.context / 1024) : 0;
    const pick = Number(sel.value || 0);
    const src = { probe: "探测", preset: "预置", user: "手填", local: "本地默认",
                  learned: "学习中修正", default: "默认" }[llmCap.context_source] || "";
    // 「自动」那一项直接把探测到的值写出来，省得用户去猜自动到底是多少。
    // 但如果当前值本身就是手填的，就别再标成「探测值」了。
    if (llmCap.context_source === "user") {
      sel.options[0].textContent = "自动（跟随探测值）";
    } else {
      sel.options[0].textContent = k0 ? "自动（探测值 " + k0 + "K）" : "自动（按探测值）";
    }
    if (!pick) {
      ch.textContent = k0
        ? "跟随探测值 " + k0 + "K" + (src ? "（" + src + "）" : "") + "。分块按它算，一般不用改。"
        : "跟随探测值。一般不用改。";
    } else if (llmCap.context_source === "user" && pick === k0) {
      ch.textContent = "当前固定 " + pick + "K（你之前手填的）。改回「自动」即重新跟随探测值。";
    } else if (pick < 8) {
      ch.textContent = "固定 " + pick + "K：转写稿会被切得很碎，一天的日报要跑很多次请求。";
    } else {
      ch.textContent = "固定 " + pick + "K：分块按它重算。比真实窗口填得小只是多切几块，填得超过真实窗口才会报「上下文超长」。";
    }
    ch.style.color = "#7A8494";
  }

  async function saveSettings() {
    const api = py(); if (!api) return;
    if (!$("cbMic").checked && !$("cbSys").checked) {
      toast("至少要启用一个音源", "err");
      return;
    }
    const timeVal = $("inTime").value.trim();
    if (timeVal && !/^([01]?\d|2[0-3]):[0-5]\d$/.test(timeVal)) {
      toast("时间请按 18:30 这样填写", "err");
      return;
    }
    const patch = {
      mic_enabled: $("cbMic").checked,
      system_audio: $("cbSys").checked,
      mic_device_id: $("selMic").value || null,
      asr_model: $("selModel").value,
      asr_language: $("selLang").value,
      daily_report_enabled: $("cbDaily").checked,
      daily_report_time: timeVal || "18:30",
      always_on_top: $("cbTop").checked,
      auto_listen: $("cbAuto").checked,
      llm: {
        base_url: $("inBase").value.trim(),
        api_key: $("inKey").value.trim(),
        model: $("inModel").value.trim(),
        // 只存语义：开/关 + 强度档位。翻译成各家字段是后端的事。
        // 上下文窗口只存所选枚举值，留空（自动）传 null，表示「继续跟随探测结果」。
        overrides: {
          thinking: $("cbThink").checked ? "on" : "off",
          effort: $("selEffort").value || null,
          context_window: $("selCtx").value ? Number($("selCtx").value) * 1024 : null,
        },
      },
    };
    try {
      const r = await api.save_settings(patch);
      if (r && r.state) applyState(r.state);
      if (r && r.ok === false) {
        toast(r.msg || "保存失败", "err");
        return;
      }
      closeSheet("sheetSettings");
      toast((r && r.msg) || "设置已保存", "ok");
    } catch (e) {
      report("saveSettings: " + (e && e.message));
      toast("保存失败：" + (e && e.message), "err");
    }
  }

  async function testLLM() {
    const api = py(); if (!api) return;
    const msg = $("testMsg");
    const btn = $("btnTest");
    const cfg = {
      base_url: $("inBase").value.trim(),
      api_key: $("inKey").value.trim(),
      model: $("inModel").value.trim(),
    };
    msg.textContent = "检测中…（要发几次小请求，约 10 秒）";
    msg.style.color = "#7A8494";
    btn.disabled = true;
    try {
      // 顺手把模型候选拉下来，用户就不用背模型 id 了
      api.list_llm_models(cfg).then((m) => {
        const list = $("modelList");
        list.innerHTML = "";
        ((m && m.models) || []).slice(0, 300).forEach((id) => list.appendChild(new Option(id, id)));
      }).catch(() => {});
      const r0 = await api.test_llm(cfg);
      let r = r0;
      // 网关抖一下（超时 / 限流 / 刚好在重启）时，别直接把红字甩给用户，先自己再试一次
      if (r && r.ok === false && r.transient) {
        msg.textContent = "刚才没成功（" + (r.msg || "网络问题") + "），正在自动重试…";
        await new Promise((ok) => setTimeout(ok, 1200));
        r = await api.test_llm(cfg);
      }
      if (!r) throw new Error("接口没有返回结果");
      msg.textContent = r.msg || (r.ok ? "连接成功" : "失败");
      msg.style.color = r.ok ? "#12A150" : "#E5484D";
      if (r.ok && r.profile) {
        $("llmProfile").textContent = "当前生效：" +
          (r.desc || (r.msg || "").replace(/^连接成功 · /, ""));
        applyLlmCap(r.llm_cap);
      }
    } catch (e) {
      // 以前这里只写「测试失败」，什么原因都看不到，也没进日志
      report("testLLM: " + (e && e.message));
      msg.textContent = "测试失败：" + ((e && e.message) || "未知错误");
      msg.style.color = "#E5484D";
    }
    btn.disabled = false;
  }

  // ---------------------------------------------------------------- 简易 Markdown 渲染
  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function inlineMd(s) {
    return escHtml(s)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
  }
  function mdToHtml(md) {
    const lines = String(md || "").split(/\r?\n/);
    let out = [], listOpen = false, tableRows = [];

    const closeList = () => { if (listOpen) { out.push("</ul>"); listOpen = false; } };
    const flushTable = () => {
      if (!tableRows.length) return;
      let t = "<table>";
      tableRows.forEach((row, i) => {
        const cells = row.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        if (i === 0) {
          t += "<thead><tr>" + cells.map((c) => `<th>${inlineMd(c)}</th>`).join("") + "</tr></thead><tbody>";
        } else if (!cells.every((c) => /^:?-{2,}:?$/.test(c))) {
          t += "<tr>" + cells.map((c) => `<td>${inlineMd(c)}</td>`).join("") + "</tr>";
        }
      });
      t += "</tbody></table>";
      out.push(t);
      tableRows = [];
    };

    for (const raw of lines) {
      const line = raw.replace(/\s+$/, "");
      if (/^\|/.test(line)) { closeList(); tableRows.push(line); continue; }
      flushTable();
      if (!line.trim()) { closeList(); continue; }
      let m;
      if ((m = line.match(/^(#{1,4})\s+(.*)$/))) {
        closeList();
        const lv = Math.min(m[1].length, 3);
        out.push(`<h${lv}>${inlineMd(m[2])}</h${lv}>`);
      } else if ((m = line.match(/^>\s?(.*)$/))) {
        closeList();
        out.push(`<blockquote>${inlineMd(m[1])}</blockquote>`);
      } else if ((m = line.match(/^\s*[-*]\s+(.*)$/))) {
        if (!listOpen) { out.push("<ul>"); listOpen = true; }
        out.push(`<li>${inlineMd(m[1]).replace(/^\[ \]\s*/, "☐ ").replace(/^\[x\]\s*/i, "☑ ")}</li>`);
      } else if (/^\s*-{3,}\s*$/.test(line)) {
        closeList();
        out.push("<hr>");
      } else {
        closeList();
        out.push(`<p>${inlineMd(line)}</p>`);
      }
    }
    closeList();
    flushTable();
    return out.join("");
  }

  // ---------------------------------------------------------------- 会议详情
  function metaLine(r) {
    const m = r.meta || {};
    const parts = [];
    if (m.start) parts.push(m.end && m.end !== m.start ? m.start + " — " + m.end : m.start);
    if (m.duration) parts.push("时长 " + m.duration);
    if (m.segments) parts.push("转写 " + m.segments + " 段");
    parts.push(r.engine === "llm" ? "AI 整理" : r.engine === "local" ? "本地整理" : "来源未知");
    return parts.join(" ｜ ");
  }

  function renderRaw(list) {
    const box = $("mtRaw");
    box.innerHTML = "";
    if (!list.length) {
      box.appendChild(el("div", "hist-empty", "没有找到这场会议的转写原文"));
      return;
    }
    list.forEach((r) => {
      const row = el("div", "raw-line");
      row.appendChild(el("span", "rt", hhmm(r.ts)));
      row.appendChild(el("span", "rc", r.text || ""));
      box.appendChild(row);
    });
  }

  function setMtTab(tab) {
    mtTab = tab;
    $("tabMinutes").classList.toggle("active", tab === "minutes");
    $("tabRaw").classList.toggle("active", tab === "raw");
    $("mtMinutes").classList.toggle("active", tab === "minutes");
    $("mtRaw").classList.toggle("active", tab === "raw");
  }

  async function openMeeting(path) {
    const api = py(); if (!api || !path) return;
    try {
      const r = await api.read_meeting(path);
      if (!r || !r.ok) {
        toast((r && r.msg) || "读取会议记录失败", "err");
        return;
      }
      mtPath = r.path;
      $("mtTitle").textContent = r.title || "会议纪要";
      $("mtMeta").textContent = metaLine(r);
      const note = $("mtNote");
      if (r.note) {
        note.textContent = r.note;
        note.classList.add("show");
      } else {
        note.textContent = "";
        note.classList.remove("show");
      }
      $("mtMinutes").innerHTML = mdToHtml(r.minutes || "");
      renderRaw(r.transcript || []);
      $("mtRawCount").textContent = (r.transcript || []).length ? " " + r.transcript.length : "";
      setMtTab(mtTab);
      openSheet("sheetMeeting");
      $("mtMinutes").scrollTop = 0;
      $("mtRaw").scrollTop = 0;
    } catch (e) {
      report("openMeeting: " + (e && e.message));
      toast("打开会议记录失败：" + (e && e.message), "err");
    }
  }

  async function redoMeeting() {
    const api = py(); if (!api || !mtPath) return;
    const btn = $("btnRedo");
    btn.disabled = true;
    btn.textContent = "整理中…";
    try {
      const r = await api.redo_meeting(mtPath);
      if (r && r.ok === false) toast(r.msg || "无法重新整理", "err");
      else toast("正在重新整理，完成后会自动刷新");
    } catch (e) {
      toast("重新整理失败：" + (e && e.message), "err");
    }
    setTimeout(() => { btn.disabled = false; btn.textContent = "重新整理"; }, 3000);
  }

  // 从历史里跳到某份日报
  async function openHistoryTo(path) {
    await openHistory();
    const row = document.querySelector('.hist-item[data-path="' + path + '"]');
    if (row) selectReport(path, row);
  }

  // ---------------------------------------------------------------- 历史
  async function openHistory() {
    try {
      await loadHistory();
      openSheet("sheetHistory");
    } catch (e) {
      report("openHistory: " + (e && e.message));
      toast("打开历史记录失败：" + (e && e.message), "err");
    }
  }

  async function loadHistory() {
    const api = py(); if (!api) return;
    try {
      histItems = (await api.list_reports()) || [];
      const list = $("histList");
      list.innerHTML = "";
      if (!histItems.length) {
        list.appendChild(el("div", "hist-empty", "还没有生成过记录"));
        return;
      }
      histItems.forEach((it) => {
        const row = el("div", "hist-item" + (histSelected === it.path ? " active" : ""));
        row.dataset.path = it.path;
        const top = el("div", "hi-top");
        top.appendChild(el("span", "badge " + it.kind, it.kind === "meeting" ? "会议" : "日报"));
        top.appendChild(el("span", "hi-title",
          it.title || String(it.name).replace(/^(日报|会议)_/, "")));
        if (it.kind === "meeting" && it.engine === "local") {
          top.appendChild(el("span", "badge local", "本地"));
        }
        row.appendChild(top);
        row.appendChild(el("span", "hi-time", it.mtime));
        row.addEventListener("click", () => {
          document.querySelectorAll(".hist-item").forEach((n) => n.classList.remove("active"));
          row.classList.add("active");
          histSelected = it.path;
          // 会议有独立的详情页（纪要 + 原文），日报还在右侧预览
          if (it.kind === "meeting") openMeeting(it.path);
          else selectReport(it.path, row);
        });
        list.appendChild(row);
      });
      if (!histSelected && histItems.length && list.firstChild) {
        list.firstChild.click();      // 会议/日报的首项行为不同，统一走点击
      }
    } catch (e) {
      report("loadHistory: " + (e && e.message));
      toast("读取记录列表失败：" + (e && e.message), "err");
    }
  }

  async function selectReport(path, row) {
    const api = py(); if (!api) return;
    histSelected = path;
    document.querySelectorAll(".hist-item").forEach((n) => n.classList.remove("active"));
    if (row) row.classList.add("active");
    const pv = $("histPreview");
    try {
      const r = await api.read_report(path);
      if (r.ok) {
        pv.innerHTML = mdToHtml(r.text);
      } else {
        pv.innerHTML = `<div class="hist-empty">${escHtml(r.text || "读取失败")}</div>`;
      }
    } catch (e) {
      report("selectReport: " + (e && e.message));
      pv.innerHTML = `<div class="hist-empty">读取失败：${escHtml(e && e.message)}</div>`;
    }
    pv.scrollTop = 0;
  }

  // ---------------------------------------------------------------- 抽屉
  function openSheet(id) { $(id).classList.add("open"); }
  function closeSheet(id) { $(id).classList.remove("open"); }

  // ---------------------------------------------------------------- 窗口拖动
  // WebView2 平台不支持 pywebview 的 easy_drag，这里只在标题栏自己实现
  let drag = null;
  function initDrag() {
    const bar = document.querySelector(".titlebar");
    if (!bar) return;
    bar.addEventListener("mousedown", async (e) => {
      if (e.button !== 0 || e.target.closest("button")) return;
      const api = py();
      if (!api) return;
      e.preventDefault();
      try {
        const p = await api.win_pos();
        drag = { sx: e.screenX, sy: e.screenY, wx: p.x, wy: p.y, last: 0 };
      } catch (err) { drag = null; }
    });
    window.addEventListener("mousemove", (e) => {
      if (!drag) return;
      // 鼠标移出窗口后松开，mouseup 收不到，拖拽会一直粘着 —— 用按键状态兜底
      if (e.buttons === 0) { drag = null; return; }
      const now = performance.now();
      if (now - drag.last < 26) return;
      drag.last = now;
      const api = py();
      if (api) api.win_move(drag.wx + (e.screenX - drag.sx), drag.wy + (e.screenY - drag.sy));
    });
    window.addEventListener("mouseup", () => { drag = null; });
    window.addEventListener("blur", () => { drag = null; });
  }

  // ---------------------------------------------------------------- 初始化
  function bind() {
    initDrag();
    $("btnListen").addEventListener("click", toggleListen);
    $("btnMeeting").addEventListener("click", toggleMeeting);
    $("btnDaily").addEventListener("click", makeDaily);
    $("btnHistory").addEventListener("click", openHistory);
    $("btnSettings").addEventListener("click", openSettings);
    $("btnMin").addEventListener("click", () => { const a = py(); if (a) a.minimize(); });
    $("btnClose").addEventListener("click", () => {
      if (state.listening || state.meeting) {
        if (!confirm("监听或会议仍在进行，确定退出吗？\n（已记录的内容会自动保存）")) return;
      }
      const a = py(); if (a) a.quit();
    });

    document.querySelectorAll("[data-close]").forEach((b) => {
      b.addEventListener("click", () => closeSheet(b.dataset.close));
    });

    $("presets").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      $("inBase").value = b.dataset.url;
      $("inModel").value = b.dataset.model;
      $("testMsg").textContent = "";
    });

    $("btnSave").addEventListener("click", saveSettings);
    $("btnTest").addEventListener("click", testLLM);
    // 关掉思考后强度档位立刻置灰，避免「选了中却没生效」的错觉
    $("cbThink").addEventListener("change", syncEffort);
    $("selCtx").addEventListener("change", syncCtxHint);
    $("btnEye").addEventListener("click", () => {
      const k = $("inKey");
      const hidden = k.type === "password";
      k.type = hidden ? "text" : "password";
      $("btnEye").textContent = hidden ? "隐藏" : "显示";
    });
    $("btnOpenDir").addEventListener("click", () => { const a = py(); if (a) a.open_reports_dir(); });
    $("btnOpenFile").addEventListener("click", () => {
      if (histSelected) openPath(histSelected);
    });

    $("tabMinutes").addEventListener("click", () => setMtTab("minutes"));
    $("tabRaw").addEventListener("click", () => setMtTab("raw"));
    $("btnRedo").addEventListener("click", redoMeeting);
    $("btnMtOpenFile").addEventListener("click", () => { if (mtPath) openPath(mtPath); });

    document.querySelectorAll(".titlebar").forEach((n) => n.classList.add("pywebview-drag-region"));

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        document.querySelectorAll(".sheet.open").forEach((s) => s.classList.remove("open"));
      }
    });
  }

  let booted = false;
  async function boot() {
    if (booted) return;
    booted = true;
    try {
      bind();
    } catch (e) {
      report("bind 失败: " + (e && e.message));
      toast("界面初始化失败：" + (e && e.message), "err");
    }
    const api = py();
    if (api) {
      try {
        const recent = await api.get_recent(40);
        if (recent && recent.length) {
          const empty = $("empty");
          if (empty) empty.remove();
          recent.forEach(addLine);
          $("feed").scrollTop = $("feed").scrollHeight;
        }
      } catch (e) { /* ignore */ }
    }
    tickTimer = setInterval(updateClock, 1000);
    pollLoop();
  }

  // 看门狗：8 秒还没桥接成功，就把问题摆到界面上，不留给用户"点了没反应"
  setTimeout(() => {
    if (!py()) {
      const st = $("statusText");
      if (st) st.textContent = "界面未连接后台";
      markBroken("未连接后台");
      toast("界面没能连上后台，请关闭后重新打开", "err");
    }
  }, 8000);

  window.addEventListener("pywebviewready", boot);
  if (window.pywebview) boot();
})();
