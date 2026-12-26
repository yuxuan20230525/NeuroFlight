"""Paths for the packaged desktop app. Never infer a database from the working directory."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import sqlite3
from time import time

from neuroflight.training.artifacts import write_json


def xdg(variable: str, fallback: str) -> Path:
    configured = os.environ.get(variable)
    return (Path(configured) if configured and Path(configured).is_absolute()
            else Path.home() / fallback) / "neuroflight"


def document(path: Path) -> dict:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(raw, dict):
        raise ValueError(f"设置文件格式错误，请检查 {path.name}")
    return raw


@dataclass(frozen=True)
class Storage:
    config: Path
    logs: Path
    data: Path
    mount: bool

    @classmethod
    def discover(cls):
        config = xdg("XDG_CONFIG_HOME", ".config")
        logs = xdg("XDG_STATE_HOME", ".local/state") / "logs"
        config.mkdir(mode=0o700, parents=True, exist_ok=True)
        logs.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = config / "storage.json"
        saved = document(path)
        disk = Path("/mnt/neuroflight-data")
        default = disk if disk.exists() else xdg("XDG_DATA_HOME", ".local/share") / "data"
        selected = os.environ.get("NEUROFLIGHT_DATA_DIR") or saved.get("data_dir", str(default))
        if not isinstance(selected, str) or not Path(selected).is_absolute():
            raise ValueError("实验目录需要使用绝对路径。")
        root = Path(selected).resolve()
        mount = root == disk or disk in root.parents or (not os.environ.get("NEUROFLIGHT_DATA_DIR") and saved.get("require_mount", False))
        instance = cls(config, logs, root, mount)
        instance.check()
        if not saved and not os.environ.get("NEUROFLIGHT_DATA_DIR"):
            write_json(path, {"data_dir": str(root), "require_mount": mount})
        return instance

    def check(self):
        if self.mount:
            fixed = Path("/mnt/neuroflight-data")
            root = fixed if fixed in self.data.parents else self.data
            if not root.is_mount():
                raise RuntimeError(f"实验盘 {root} 尚未挂载，请挂载后重试。")
        self.data.mkdir(parents=True, exist_ok=True)
        if not os.access(self.data, os.R_OK | os.W_OK | os.X_OK):
            raise PermissionError("实验目录不可读写。")
        db = self.data / "experiments.sqlite3"
        if db.exists():
            from neuroflight.training.registry_schema import SCHEMA_VERSION
            from contextlib import closing
            with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=2)) as conn:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise RuntimeError("实验数据库版本较新，请升级软件。")
                if version < SCHEMA_VERSION and shutil.disk_usage(self.data).free < db.stat().st_size + 2**28:
                    raise RuntimeError("空间不足，无法安全备份旧版实验数据库。")

    @property
    def preferences(self):
        return document(self.config / "preferences.json")

    def save(self, values: dict):
        flags = ("rememberWindow", "autostart", "autoUpdate", "notifyCompleted", "notifyPaused",
                 "notifyFailed", "notifyStorage")
        if any(key in values and type(values[key]) is not bool for key in flags):
            raise ValueError("偏好开关需要布尔值。")
        if values.get("profile", "x500") not in ("x500", "generic") or values.get("logDays", 14) not in (7,14,30,90):
            raise ValueError("机型或日志保留期限无效。")
        if "autostart" in values and self.preferences.get("autostart", False) != values["autostart"]:
            target = self.config.parent / "autostart/neuroflight.desktop"
            if values["autostart"]:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("[Desktop Entry]\nType=Application\nName=NeuroFlight\n"
                                  "Exec=neuroflight-desktop\nTerminal=false\n", encoding="utf8")
            else:
                target.unlink(missing_ok=True)
        write_json(self.config / "preferences.json", values)

    def prune(self):
        cutoff = time() - self.preferences.get("logDays", 14) * 86400
        for path in self.logs.glob("desktop-*.log"):
            if path.is_file() and not path.is_symlink() and path.stat().st_mtime < cutoff:
                path.unlink()
