"""Read-only unified PPO comparison at the latest published training speed."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from neuroflight.training.artifacts import training_data_directory
from neuroflight.training.gear_review import current_gear


def registered_pair(root, run):
    if not run or Path(run).name != run or run in (".", ".."):
        raise ValueError("实验编号无效。")
    uri = (root/"experiments.sqlite3").as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
        db.execute("BEGIN")
        row = db.execute("""SELECT config FROM runs r LEFT JOIN run_metadata m ON m.run_id=r.id
                            WHERE r.id=? AND m.deleted_at IS NULL""", (run,)).fetchone()
        if not row:
            raise ValueError("实验不存在或已移入回收站。")
        cfg = json.loads(row[0])
        points = db.execute("""SELECT c.path FROM checkpoints c WHERE c.run_id=? AND NOT EXISTS
              (SELECT 1 FROM invalid_checkpoints b WHERE b.run_id=c.run_id AND b.path=c.path)
              ORDER BY c.attempt_id,c.step""", (run,)).fetchall()
    if not points:
        raise ValueError("未找到可核验的检查点。")
    folder = root/"experiments"/run
    if folder.resolve()!=folder or json.loads((folder/"configuration.json").read_text())!=cfg:
        raise ValueError("实验目录或配置与登记信息不符。")
    return folder,cfg,Path(points[0][0]).name,Path(points[-1][0]).name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    pair = registered_pair(training_data_directory(args.data_dir), args.run)
    print(json.dumps(current_gear(*pair),ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    main()
