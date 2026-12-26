"""Comparable precision panels and the ranking used by the reviewer and workbench."""

SCREENING_SEED = 581001
HOLDOUT_SEED = 583001
PANEL_SIZE = 100


def review_rank(review, stages="ABC"):
    items = [review["stages"][stage] for stage in stages]
    # Break joint-success ties by the weakest heading before looking at any return.
    weakest = min((group["success_rate"] or 0. for item in items
                   for group in item.get("heading_modes", {}).values()), default=0.)
    if all("task_groups" in item for item in items):
        # Durations and mixes differ. Do not select a new actor by raw cumulative reward.
        weak_task = min(group["success_rate"] or 0. for item in items for group in item["task_groups"].values())
        def smaller(name):
            return -sum(item[name] if item.get(name) is not None else float("inf") for item in items)
        return (min(i["successes"] for i in items), sum(i["successes"] for i in items), weak_task, weakest,
                sum(i["completed"] for i in items), smaller("mean_tracking_rmse_m"),
                smaller("mean_tracking_p95_m"), smaller("max_tracking_peak_m"),
                smaller("mean_tracking_yaw_rmse_rad"), smaller("mean_steady_m_full"))
    return (min(i["successes"] for i in items), sum(i["successes"] for i in items), weakest,
            sum(i["completed"] for i in items), sum(i["mean_hold_s"] for i in items),
            -sum(i["mean_steady_m_full"] if i["mean_steady_m_full"] is not None
                 else float("inf") for i in items), sum(i["mean_return"] for i in items))


def summarize_modes(rows, motion):
    """Apply the frozen per-heading coverage and success floors to the entire panel."""
    groups = {}
    for mode in motion["yaw_modes"]:
        group = [row for row in rows if row["yaw_mode"] == mode]
        successes = sum(row["task_success"] for row in group)
        rate = successes / len(group) if group else None
        groups[mode] = {
            "episodes": len(group), "successes": successes, "success_rate": rate,
            "passed": bool(rows) and len(group) >= len(rows) * motion["mode_min_fraction"]
                      and (rate is None or rate >= motion["mode_success_floor"]),
        }
    return groups


def panel_passes(review, stages, task):
    """Require the same joint success and heading coverage on screening and holdout."""
    if "diagnostic_level" in review:
        return False
    threshold = task["curriculum"]["success_threshold"]
    route = task.get("trajectory", {})
    for stage in stages:
        item = review["stages"][stage]
        if not item["episodes"] or item["successes"] / item["episodes"] <= threshold:
            return False
        if "unified" in task:
            tasks = item.get("task_groups", {})
            if (item["episodes"] < task["curriculum"]["window_episodes"]
                    or not all(tasks.get(name, {}).get("passed")
                               for name, weight in task["unified"]["mix_percent"][stage].items() if weight)):
                return False
        if "tracking_rewards" in route or "unified" in task:
            groups = item["heading_modes"]
            if not all(groups[mode]["passed"] for mode in route["motion"]["yaw_modes"]):
                return False
    return True


def compare_panels(previous, current):
    """Compare unrounded means only within identical deterministic panels."""
    if any(previous.get(key) != current.get(key) for key in
           ("run_id", "config_sha256", "evaluation_task_sha256", "seeds", "policy", "simulation", "diagnostic_level")):
        return {}
    if current.get("policy") != "deterministic" or not current.get("seeds"):
        return {}
    if previous["step"] >= current["step"]:
        return {}
    result = {}
    for stage, now in current["stages"].items():
        before = previous["stages"].get(stage)
        if not before or before["episodes"] != now["episodes"] or before["yaw_limit_deg"] != now["yaw_limit_deg"]:
            continue
        change = now["successes"] - before["successes"]
        gain = now["mean_return"] - before["mean_return"]
        # Never offset a lost heading with gains in other modes. Skip unverifiable old summaries.
        heading_deltas = {}
        for mode, group in now.get("heading_modes", {}).items():
            prior = before.get("heading_modes", {}).get(mode)
            if prior and group.get("episodes") and prior.get("episodes") == group["episodes"]:
                heading_deltas[mode] = group["successes"] - prior["successes"]
        result[stage] = {
            "heading_deltas": heading_deltas,
            "previous_step": previous["step"], "success_delta": change, "return_delta": gain,
            "return_up_success_down": gain > 0 and change < 0,
        }
    return result
