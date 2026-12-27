"""Compile and compare only local, freshly generated source in a private directory."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


TOLERANCE = 1e-5


def compare(predicted, expected):
    if (predicted.shape != expected.shape or predicted.shape[1:] != (4,) or len(predicted) < 1000
            or not np.isfinite(predicted).all() or not np.isfinite(expected).all()):
        raise ValueError("推理输出必须为至少 1000 组四路有限值。")
    error = np.abs(predicted.astype(np.float64) - expected)
    failed = np.flatnonzero((error > TOLERANCE).any(axis=1))
    return {
        "passed": not len(failed), "samples": len(expected), "tolerance": TOLERANCE,
        "matches": len(expected)-len(failed), "max_error": float(error.max()),
        "per_rotor_max": error.max(axis=0).tolist(),
        "failures": [{"index": int(i), "actual": predicted[i].tolist(), "expected": expected[i].tolist()}
                     for i in failed],
    }


def verify(folder: Path):
    from neuroflight.sitl import verify_sitl

    info = json.loads((folder / "manifest.json").read_bytes())
    vectors = folder / "test_vectors"
    expected = np.fromfile(vectors / "expected_actions.bin", dtype="<f4").reshape(-1, 4)
    obs = (vectors / "observations.bin").read_bytes()
    if len(expected) != info["samples"] or len(obs) != 4*info["input_size"]*info["samples"]:
        raise ValueError("测试向量大小无效。")
    compiler = Path("/usr/bin/c++")
    if not compiler.exists():
        raise ValueError("请先安装 g++ 编译器，仍可单独导出开发包。")
    try:
        # Build outside the data mount, which can be mounted noexec.
        with TemporaryDirectory(prefix="nf-check-") as tmp:
            binary = Path(tmp) / "check"
            subprocess.run([compiler, "-std=c++17", "-ffp-contract=off", "-O2", "neuroflight_actor.cpp",
                            "check.cpp", "-o", binary], cwd=folder / "cpp", capture_output=True, timeout=20, check=True)
            run = subprocess.run([binary], input=obs, cwd=tmp, capture_output=True, timeout=20, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("C++ 编译或校验未完成，请检查本机 C++17 工具链和临时目录。") from exc
    result = compare(np.frombuffer(run.stdout, dtype="<f4").reshape(-1, 4), expected)
    result.update(mean_inference_us=float(run.stderr)/len(expected),
                  **{k: info[k] for k in ("actor_bytes", "run_id", "checkpoint", "step", "input_size",
                                           "model_sha256", "config_sha256")})
    result["sitl"] = (verify_sitl(folder) if result["passed"] else
                      dict(status="skipped", samples=0, max_error=None, message="本机输出不一致，未启动 SITL。"))
    (folder / "verification.json").write_text(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2))
    return result
