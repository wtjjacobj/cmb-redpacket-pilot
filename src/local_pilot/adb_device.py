"""Serial Redmi ADB controller with guaranteed IME restore and single-slot phone lock."""

from __future__ import annotations

import fcntl
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional


DEFAULT_LOCK_PATH = Path("/tmp/local_pilot_redmi_slot.lock")
PREFERRED_IMES = (
    "com.sohu.inputmethod.sogou.xiaomi/.SogouIME",
    "com.sohu.inputmethod.sogou/.SogouIME",
    "com.iflytek.inputmethod/.FlyIME",
)


def _resolve_adb_bin(adb_bin: str) -> str:
    if adb_bin != "adb":
        return adb_bin
    found = shutil.which("adb")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/adb", "/usr/local/bin/adb"):
        if Path(cand).exists():
            return cand
    return adb_bin


class AdbDeviceError(RuntimeError):
    pass


class AdbDevice:
    def __init__(self, serial: Optional[str] = None, adb_bin: str = "adb"):
        self.adb_bin = _resolve_adb_bin(adb_bin)
        self.serial = serial or self.detect_online_device()

    def _cmd(self, *args: str) -> list[str]:
        base = [self.adb_bin]
        if self.serial:
            base += ["-s", self.serial]
        return base + list(args)

    def run(self, *args: str, timeout: float = 15.0, check: bool = True) -> str:
        res = subprocess.run(
            self._cmd(*args),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if check and res.returncode != 0:
            raise AdbDeviceError(f"adb {' '.join(args)} failed ({res.returncode}): {res.stderr.strip()}")
        return res.stdout

    def detect_online_device(self) -> str:
        res = subprocess.run([self.adb_bin, "devices", "-l"], capture_output=True, text=True, timeout=10.0)
        lines = [l.strip() for l in res.stdout.splitlines()[1:] if l.strip()]
        usb_devices = []
        wifi_devices = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                serial = parts[0]
                if ":" in serial:
                    wifi_devices.append(serial)
                else:
                    usb_devices.append(serial)
        if usb_devices:
            return usb_devices[0]
        if wifi_devices:
            return wifi_devices[0]
        raise AdbDeviceError("adb 设备列表为空，请插上数据线并允许调试，或开启无线调试。")

    def get_ime(self) -> str:
        return self.run("shell", "settings", "get", "secure", "default_input_method", check=False).strip()

    def set_ime(self, ime_id: str) -> None:
        if not ime_id or ime_id == "null":
            return
        self.run("shell", "ime", "set", ime_id, check=False)

    @contextmanager
    def session_guard(self, lock_path: Path = DEFAULT_LOCK_PATH) -> Iterator[str]:
        """Acquire exclusive serial Redmi phone lock and guarantee IME restoration on exit."""
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = open(lock_path, "w")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_fh.close()
            raise AdbDeviceError("手机槽位被其他任务占用（slot_busy），请勿抢占手机。") from exc

        orig_ime = self.get_ime()
        try:
            yield self.serial
        finally:
            try:
                target_ime = orig_ime
                if not target_ime or "adbkeyboard" in target_ime.lower():
                    # Restore to an installed user IME (Sogou / iFlytek)
                    avail = self.run("shell", "ime", "list", "-s", check=False)
                    for pref in PREFERRED_IMES:
                        if pref in avail:
                            target_ime = pref
                            break
                if target_ime:
                    self.set_ime(target_ime)
            finally:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_fh.close()

    def wake(self) -> None:
        self.run("shell", "input", "keyevent", "KEYCODE_WAKEUP", check=False)
        time.sleep(0.3)

    def launch_app(self, package: str, wait_sec: float = 5.0) -> None:
        self.run("shell", "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1", check=False)
        time.sleep(wait_sec)

    def open_deep_link(self, uri: str, component: Optional[str] = None, wait_sec: float = 5.0) -> None:
        cmd = ["shell", "am", "start"]
        if component:
            cmd += ["-n", component]
        cmd += ["-a", "android.intent.action.VIEW", "-d", uri]
        self.run(*cmd, check=False, timeout=15.0)
        time.sleep(wait_sec)

    def current_activity(self) -> str:
        out = self.run("shell", "dumpsys", "activity", "activities", check=False, timeout=8.0)
        for pat in (r"mResumedActivity:.*?\s([A-Za-z0-9_.\$]+/[A-Za-z0-9_.\$]+)", r"topResumedActivity=.*?\s([A-Za-z0-9_.\$]+/[A-Za-z0-9_.\$]+)"):
            m = re.search(pat, out)
            if m:
                return m.group(1)
        return ""

    def screencap(self, out_path: str | Path) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(self._cmd("exec-out", "screencap", "-p"), capture_output=True, timeout=12.0)
        if res.returncode != 0 or not res.stdout.startswith(b"\x89PNG"):
            raise AdbDeviceError(f"screencap failed: {res.stderr.decode(errors='ignore')[:120]}")
        out.write_bytes(res.stdout)
        return out

    def dump_ui_xml(self) -> str:
        try:
            self.run("shell", "uiautomator", "dump", "/sdcard/window_dump.xml", timeout=8.0, check=False)
            xml_txt = self.run("shell", "cat", "/sdcard/window_dump.xml", timeout=8.0, check=False)
            return xml_txt if "<hierarchy" in xml_txt else ""
        except Exception:
            return ""

    def tap(self, x: int, y: int, post_sleep: float = 1.2) -> None:
        self.run("shell", "input", "tap", str(int(x)), str(int(y)))
        time.sleep(post_sleep)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350, post_sleep: float = 0.9) -> None:
        self.run("shell", "input", "swipe", str(int(x1)), str(int(y1)), str(int(x2)), str(int(y2)), str(int(duration_ms)))
        time.sleep(post_sleep)

    def swipe_direction(self, direction: str, width: int, height: int) -> None:
        cx, cy = width // 2, height // 2
        if direction == "up":
            self.swipe(cx, int(height * 0.78), cx, int(height * 0.32), 360)
        elif direction == "down":
            self.swipe(cx, int(height * 0.30), cx, int(height * 0.76), 360)
        elif direction == "left":
            self.swipe(int(width * 0.82), cy, int(width * 0.18), cy, 300)
        elif direction == "right":
            self.swipe(int(width * 0.18), cy, int(width * 0.82), cy, 300)
        elif direction == "scratch":
            # Multi-pass scratch across Xueqiu 刮奖区 (y=50%..65%, x=18%..82%)
            for frac in (0.50, 0.57, 0.64):
                y = int(height * frac)
                self.swipe(int(width * 0.18), y, int(width * 0.82), y, 360, post_sleep=0.2)
                self.swipe(int(width * 0.82), y + 25, int(width * 0.18), y + 25, 360, post_sleep=0.2)
            time.sleep(0.8)

    def back(self, post_sleep: float = 1.0) -> None:
        self.run("shell", "input", "keyevent", "KEYCODE_BACK")
        time.sleep(post_sleep)

    def input_text(self, text: str, post_sleep: float = 0.8) -> None:
        """Type safe ASCII text via ADB without touching or switching the user's IME."""
        clean = "".join(ch for ch in (text or "") if 32 <= ord(ch) <= 126).strip()
        if not clean:
            return
        # Escape shell metacharacters and encode spaces as %s for Android `input text`
        escaped = re.sub(r"([\"'\\&|;()<>$`!*?])", r"\\\1", clean).replace(" ", "%s")
        self.run("shell", "input", "text", escaped, check=False)
        time.sleep(post_sleep)
