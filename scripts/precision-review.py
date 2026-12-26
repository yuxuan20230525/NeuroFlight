"""Read published PPO checkpoints. Write isolated fixed-panel diagnostics under the run."""
import argparse
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path

from neuroflight.training.artifacts import write_json
from neuroflight.training.checkpoints import config_sha256
from neuroflight.training.manager import experiment_registry
from neuroflight.training.precision_review import review_course
from neuroflight.training.review_selection import (
    HOLDOUT_SEED, PANEL_SIZE, SCREENING_SEED, compare_panels, panel_passes, review_rank, summarize_modes,
)


def select(points, start, end, interval):
    """Use only recent saved weights, never duplicate a stale checkpoint across an outage."""
    clocks = [p[0] for p in points]
    chosen = [points[0][1]]
    gaps = []
    for n in range(1, 1+int((end-start)//interval)):
        t = start + interval*n
        idx = bisect_right(clocks, t)-1
        if idx < 0 or t-clocks[idx] > 600:
            gaps.append(t)
        else:
            chosen.append(points[idx][1])
    chosen.append(points[-1][1])
    return list(dict.fromkeys(chosen)), gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--final", action="store_true", help="训练结束后按半小时回填")
    parser.add_argument("--latest", action="store_true", help="只复核最近保存点")
    args = parser.parse_args()
    registry = experiment_registry(args.data_dir)
    cfg = registry.run_config(args.run)
    if not cfg.get("goal_task_v2", {}).get("precision"):
        raise ValueError("指定实验未使用精度 PPO。")
    folder = registry.run_path(args.run)
    out = folder/"precision-review"
    out.mkdir(exist_ok=True)
    with registry.connect() as db:
        status, started, end = db.execute("select status,created_at,updated_at from runs where id=?",
                                          (args.run,)).fetchone()
        points = db.execute("""select c.path from checkpoints c where c.run_id=? and not exists
                        (select 1 from invalid_checkpoints b where b.run_id=c.run_id and b.path=c.path)
                        order by c.attempt_id,c.step""", (args.run,)).fetchall()
    if not points:
        raise ValueError("没有可评估的检查点。")
    if args.final and status not in ("completed","stopped","interrupted","failed"):
        raise ValueError("训练结束后再执行终局评估。")
    if args.latest:
        names, gaps = [Path(points[-1][0]).name], []
    else:
        clocks = []
        for (path,) in points:
            manifest = folder/path/"manifest.json"
            if manifest.is_file():
                clocks.append((manifest.stat().st_mtime, Path(path).name))
        if not clocks:
            raise ValueError("找不到可读的检查点清单。")
        names, gaps = select(sorted(clocks), started, end, 1800 if args.final else 3600)
    def check(name, first=SCREENING_SEED):
        path = out/f"{first}-{name}.json"
        if path.exists():
            data = json.loads(path.read_text())
            cp = folder/"checkpoints"/name
            if (data["config_sha256"] != config_sha256(cfg) or data["checkpoint"] != f"checkpoints/{name}"
                    or data["seeds"] != list(range(first,first+PANEL_SIZE))
                    or data["manifest_sha256"] != sha256((cp/"manifest.json").read_bytes()).hexdigest()
                    or data["model_sha256"] != sha256((cp/"model.zip").read_bytes()).hexdigest()):
                raise ValueError("历史复核与当前检查点不匹配。")
        else:
            data = review_course(folder, cfg, seeds=list(range(first, first+PANEL_SIZE)), checkpoint_id=name)
            write_json(path, data)
        route = cfg["goal_task_v2"].get("trajectory", {})
        for item in data["stages"].values():
            rows = item.pop("rows")
            if "tracking_rewards" in route:
                # Recompute from the same seed rows for fresh and cached reviews alike.
                item["heading_modes"] = summarize_modes(rows, route["motion"])
                item["mean_tracking_rewards"] = {
                    term: sum(row["reward_components"]["tracking_"+term] for row in rows) / len(rows)
                    for term in route["tracking_rewards"]
                }
        return data
    reviews = []
    errors = []
    for name in names:
        try:
            data = check(name)
        except (ValueError,OSError,RuntimeError) as error:
            errors.append({"checkpoint":name,"error":str(error)})
            continue
        if reviews and "tracking_rewards" in cfg["goal_task_v2"].get("trajectory", {}):
            changes = compare_panels(reviews[-1], data)
            for stage, change in changes.items():
                data["stages"][stage]["comparison"] = change
        reviews.append(data)
        print(data["step"],{k:v["successes"] for k,v in data["stages"].items()},flush=True)
    if not reviews:
        raise ValueError(str(errors))
    write_json(out/"latest.json",reviews[-1])
    if not args.latest:
        result = {"reviews":reviews, "gaps_unix":gaps, "errors":errors}
        if args.final:
            task = cfg["goal_task_v2"]
            for stages in ("A", "B", "C", "ABC"):
                screened = [r for r in reviews if panel_passes(r, stages, task)]
                best = max(screened or reviews, key=lambda r: review_rank(r, stages))
                validation = check(Path(best["checkpoint"]).name, HOLDOUT_SEED)
                result[stages] = {"screening": best, "holdout": validation, "qualified": all(
                    panel_passes(r, stages, task) for r in (best, validation))}
        write_json(out/("half-hour.json" if args.final else "hourly.json"), result)
    print(json.dumps(reviews[-1]["stages"],ensure_ascii=False))


if __name__=="__main__":
    main()
