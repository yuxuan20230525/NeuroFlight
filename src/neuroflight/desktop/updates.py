"""Only verified, newer packages from the official stable release may be opened."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from . import VERSION, REPOSITORY
from .storage import xdg


def version(text):
    if not isinstance(text, str) or not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", text):
        raise ValueError("版本号无效。")
    return tuple(int(i) for i in text.split("."))


def fetch(url, limit=65536, file=None):
    req = Request(url, headers={"User-Agent": "NeuroFlight/" + VERSION})
    with urlopen(req, timeout=12) as response:
        if not response.url.startswith("https://"):
            raise ValueError("下载地址无效。")
        if file is None:
            data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError("更新元数据过大。")
            return data
        digest = sha256()
        with file.open("xb") as stream:
            while block := response.read(1024 * 1024):
                limit -= len(block)
                if limit < 0:
                    raise ValueError("安装包超出大小限制。")
                stream.write(block)
                digest.update(block)
        return digest.hexdigest()


def latest():
    try:
        release = json.loads(fetch(f"https://api.github.com/repos/{REPOSITORY}/releases/latest"))
    except HTTPError as error:
        if error.code == 404:
            return {"message": "尚无已发布的稳定版。"}
        raise
    tag = release["tag_name"].removeprefix("v")
    if version(tag) <= version(VERSION):
        return {"message": "已是最新版本。"}
    return {"update": tag, "message": f"发现新版本 {tag}。 " + str(release.get("body") or "")[:500]}


def verified_manifest(raw, signature, expected):
    with TemporaryDirectory() as tmp:
        manifest, sig = Path(tmp) / "manifest", Path(tmp) / "signature"
        manifest.write_bytes(raw)
        sig.write_bytes(signature)
        key = Path(__file__).with_name("release.pub")
        result = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", key,
                                 "-rawin", "-in", manifest, "-sigfile", sig], capture_output=True)
        if result.returncode != 0:
            raise ValueError("更新清单签名无效。")
    values = json.loads(raw)
    if (version(expected) <= version(VERSION) or values["version"] != expected or
            values["file"] != f"neuroflight_{expected}_amd64.deb" or
            not re.fullmatch(r"[a-f0-9]{64}", values["sha256"])):
        raise ValueError("安装包版本或摘要无效。")
    return values


def download(expected):
    version(expected)
    base = f"https://github.com/{REPOSITORY}/releases/download/v{expected}/"
    info = verified_manifest(fetch(base + "update.json"), fetch(base + "update.sig"), expected)
    root = xdg("XDG_CACHE_HOME", ".cache") / "updates"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = root / info["file"]
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / info["file"]
        if fetch(base + info["file"], 2**31 - 1, staged) != info["sha256"]:
            raise ValueError("安装包校验失败。")
        os.replace(staged, target)
    return target
