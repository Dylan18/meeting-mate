"""桌面助理 · 语音记录与总结

启动入口：WebView2 窗口 + Python 后端。
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEB_DIR = ROOT / "app" / "ui" / "web"

WIDTH, HEIGHT = 468, 712
_DEBUG = "--debug" in sys.argv

# 界面 15 秒还没加载完 → 判定 WebView2 渲染进程被限制（沙箱起不来），
# 关掉沙箱重启一次。现场表现就是"窗口打开了但一片空白、连标题栏都不画"。
_NOSANDBOX_ARGS = "--no-sandbox"
_UI_LOAD_TIMEOUT = 15.0
_UI_LOADED = threading.Event()


def _rotate(path: Path, max_bytes: int = 5 * 1024 * 1024) -> None:
    """简单轮转：给 fd 重定向用的日志没法挂 Handler，只能开文件前手动挪一次。"""
    try:
        if path.exists() and path.stat().st_size > max_bytes:
            path.replace(path.with_suffix(path.suffix + ".1"))
    except Exception:
        pass


def _ensure_stdio() -> None:
    """pythonw.exe 启动时没有控制台，stdout/stderr 是 None。

    WebView2/.NET 初始化会往标准输出写东西，句柄失效会导致窗口创建静默失败
    （进程活着但永远不出现窗口）。这里把 fd 1/2 接到日志文件上，两头都补。
    """
    log = ROOT / "data" / "logs" / "app.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        return
    _rotate(log)
    for fd, name in ((1, "stdout"), (2, "stderr")):
        try:
            # 故意不关：这个句柄要活到进程结束，接管的正是 fd 1/2
            f = open(log, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
            os.dup2(f.fileno(), fd)
            stream = getattr(sys, name)
            if stream is None:
                setattr(sys, name, f)
        except Exception:
            pass


def _enable_dpi() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _screen_rect() -> tuple[int, int, int, int]:
    """返回虚拟桌面矩形 (x, y, w, h)，多屏时覆盖所有显示器。"""
    try:
        u = ctypes.windll.user32
        return (u.GetSystemMetrics(76), u.GetSystemMetrics(77),
                u.GetSystemMetrics(78), u.GetSystemMetrics(79))
    except Exception:
        return 0, 0, 1920, 1080


def _clamp_pos(x: int, y: int) -> tuple[int, int]:
    """拔掉副屏后，上次保存的坐标可能落在屏幕外，用户只能删配置自救。

    这里保证窗口至少有一小块（标题栏区域）落在虚拟桌面内，能拖得回来。
    """
    vx, vy, vw, vh = _screen_rect()
    x = max(vx - WIDTH + 120, min(x, vx + vw - 120))
    y = max(vy, min(y, vy + vh - 80))
    return x, y


def main() -> None:
    _ensure_stdio()
    _enable_dpi()
    import webview

    from app.log import install_hooks
    from app.ui.bridge import Bridge

    install_hooks()
    bridge = Bridge()
    vx, vy, vw, vh = _screen_rect()
    x = max(0, vx + vw - WIDTH - 80)
    y = max(0, vy + (vh - HEIGHT) // 2 - 20)

    from app.config import config

    if config.get("webview_no_sandbox"):
        # 上次启动时渲染进程起不来（界面一片空白），记下来了：这次直接关沙箱。
        # 只放我们自己通过 127.0.0.1 端出来的页面，风险面很小。
        # 追加而不是覆盖：用户/调试时设的其它参数（--remote-debugging-port 之类）要保留。
        _prev_args = os.environ.get("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "").strip()
        os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = f"{_prev_args} {_NOSANDBOX_ARGS}".strip()

    saved_pos = config.get("window_pos")
    if isinstance(saved_pos, (list, tuple)) and len(saved_pos) == 2:
        try:
            x, y = _clamp_pos(int(saved_pos[0]), int(saved_pos[1]))
        except Exception:
            pass

    window = webview.create_window(
        "桌面助理",
        url=str(WEB_DIR / "index.html"),
        js_api=bridge,
        width=WIDTH,
        height=HEIGHT,
        x=x,
        y=y,
        resizable=False,
        frameless=True,
        easy_drag=False,
        on_top=False,
        background_color="#F4F5F7",
        text_select=True,
        min_size=(WIDTH, HEIGHT),
    )
    bridge.attach_window(window)

    def _on_loaded() -> None:
        _UI_LOADED.set()
        try:
            from app.log import log_exc

            log_exc("界面已加载", "", level=20)
        except Exception:
            pass

    try:
        window.events.loaded += _on_loaded
    except Exception:
        pass

    if not os.environ.get("MEETING_MATE_RELAUNCH"):
        threading.Thread(target=_ui_watchdog, daemon=True).start()

    def on_closing() -> bool:
        try:
            config.update({"window_pos": [int(window.x), int(window.y)]})
        except Exception:
            pass
        bridge.shutdown()
        return True

    try:
        window.events.closing += on_closing
    except Exception:
        pass

    if bridge_state_top():
        try:
            window.on_top = True
        except Exception:
            pass

    webview.start(debug=bool(_DEBUG))


def bridge_state_top() -> bool:
    try:
        from app.config import config
        return bool(config.get("always_on_top", False))
    except Exception:
        return False


_MUTEX_HANDLE: list = []


def _ui_watchdog() -> None:
    """界面迟迟没加载出来就带 --no-sandbox 重来一次。

    现场症状：窗口出现了，但整屏只有背景色，连 HTML 里的标题栏文字都不渲染；
    后端日志里页面取到 200，却再没有 style.css / app.js 的请求 —— 说明渲染进程
    根本没起来（导航卡在未提交状态）。实测同一页面加 --no-sandbox 立刻正常。

    只有在默认沙箱下失败才降级，并记进配置，下次直接走降级路径，不再每次白等 15 秒。
    """
    if _UI_LOADED.wait(_UI_LOAD_TIMEOUT):
        return
    from app.log import log_exc

    log_exc("界面 15 秒未加载，判定 WebView2 渲染受限制，改用 --no-sandbox 重启", "")
    try:
        from app.config import config

        config.update({"webview_no_sandbox": True})
    except Exception:
        pass
    _relaunch()
    os._exit(0)


def _release_mutex() -> None:
    """重启前主动放掉单实例互斥体，否则新进程要等老进程彻底结束才能抢到。"""
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        while _MUTEX_HANDLE:
            k32.CloseHandle(_MUTEX_HANDLE.pop())
    except Exception:
        _MUTEX_HANDLE.clear()


def _relaunch() -> None:
    _release_mutex()
    env = dict(os.environ)
    # 保留用户已设的 WebView2 参数（调试端口之类），只追加关沙箱
    prev = env.get("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "").strip()
    env["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = f"{prev} {_NOSANDBOX_ARGS}".strip()
    env["MEETING_MATE_RELAUNCH"] = "1"      # 告诉新进程：别再用默认沙箱、别弹"已在运行"
    try:
        p = subprocess.Popen([sys.executable, str(ROOT / "main.py")],
                             cwd=str(ROOT), env=env, close_fds=True)
        from app.log import log_exc

        log_exc("已带 --no-sandbox 重启", f"子进程 pid={p.pid}", level=20)
    except Exception as e:
        try:
            from app.log import log_exc

            log_exc("重启失败", e)
        except Exception:
            pass


def _already_running() -> bool:
    """命名互斥体保证只跑一个实例，避免重复双击录出两份文件。

    注意 use_last_error=True：ctypes 在两次调用之间可能重置线程的 last error，
    直接 `windll.kernel32` + `GetLastError()` 会偶发拿到 0，判成"没在运行"。
    """
    relaunching = bool(os.environ.get("MEETING_MATE_RELAUNCH"))
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        for _ in range(8):
            h = k32.CreateMutexW(None, False, "meeting-mate-single-instance")
            if ctypes.get_last_error() != 183:      # ERROR_ALREADY_EXISTS
                _MUTEX_HANDLE.append(h)             # 持有引用，进程存活期间不释放
                return False
            if not relaunching:
                ctypes.windll.user32.MessageBoxW(
                    None, "meeting-mate 已经在运行了。\n\n看下屏幕右侧的小窗口。",
                    "桌面助理 · 已在运行", 0x40,
                )
                return True
            # 自动重启时老进程可能还没退干净，等它释放互斥体再抢
            time.sleep(0.4)
        if relaunching:
            # 走到这里说明互斥体还没被放掉，但它是我们自己刚触发重启的那个实例，
            # 不会再有人录第二份音频；与其卡死不让界面出来，不如直接继续。
            from app.log import log_exc

            log_exc("重启后互斥体仍被占用，继续启动（老实例正在退出）", "", level=30)
            return False
        return True
    except Exception:
        return False


def _report_crash(exc: BaseException) -> None:
    """无控制台启动时，错误只能靠弹窗告诉用户，否则就是"双击没反应"。"""
    tb = traceback.format_exc()
    log = ROOT / "data" / "logs" / "crash.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(tb, encoding="utf-8")
    except Exception:
        log = None

    head = [ln for ln in tb.strip().splitlines() if ln.strip()][-1:]
    msg = f"启动失败：{head[0] if head else exc}\n\n完整日志：\n{log or '（写入失败）'}"
    try:
        ctypes.windll.user32.MessageBoxW(None, msg, "桌面助理 · 启动失败", 0x10)
    except Exception:
        pass


if __name__ == "__main__":
    try:
        if _already_running():
            sys.exit(0)
        main()
    except Exception as exc:
        _report_crash(exc)
        raise
