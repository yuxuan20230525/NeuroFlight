"""Position and yaw goals on the same PyBullet DIRECT four-rotor world."""

from collections import deque
from copy import deepcopy
from math import acos, atan2, ceil, cos, degrees, dist, hypot, pi, radians, sin, tau
from sys import float_info

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as bullet

from neuroflight.configuration import ResolvedConfiguration
from neuroflight.sim.pybullet.world import finite_vector

from .goal import GoalConditionedEnv
from .goal_metrics import PositionEpisode
from .precision import penalty
from .motion import rate_error
from .trajectory import TrackingEpisode, fit_route, route_for
from .goal_task import draw_initial_state, draw_target_position, safe_initial_state
from .goal_v2_scoring import LEGACY_REWARD_VERSION, terminal_bonuses
from .goal_v2_task import (
    COURSE_STAGES, YAW_RANGE_RAD, draw_velocity, freeze_goal_task_v2, goal_v2_defaults, position_task_for_v2,
    safe_velocity,
)
from .hover import _exponential_reward, _position_cost, _up_component, normalize_target_position, validate_target_position


ENVIRONMENT_VERSION = "position-yaw-v2"
OBSERVATION_CONTRACT_VERSION = "position-yaw-obs-v2"
SUCCESS_CONTRACT_VERSION = "position-yaw-success-v2"
REWARD_CONTRACT_VERSION = LEGACY_REWARD_VERSION
OBSERVATION_DIMENSION = 19

_SAMPLE_STREAMS = ("target_position", "initial_pose", "initial_speed", "target_yaw")
_FIXED_RESET_KEYS = {"initial_position_m", "target_position_m", "target_yaw_rad",
                     "initial_linear_velocity_world_m_s"}
_PREPARED_FIELDS = {
    "episode_index", "start_step", "target_position_m", "target_yaw_rad", "initial_position_m",
    "initial_rpy_rad", "initial_angular_velocity_body_rad_s", "initial_linear_velocity_world_m_s",
    "initial_speed_m_s", "speed_stage", "yaw_stage", "curriculum_stage", "sample_seeds", "stage_transitions",
    "target_yaw_delta_rad",
}
_REWARD_TERMS = ("position", "linear_velocity", "tilt", "angular_velocity", "action_magnitude", "action_delta")
_BONUS_TERMS = ("early_arrival", "sustained_hover")


def wrap_to_pi(angle: float) -> float:
    return (angle + pi) % tau - pi if not -pi <= angle < pi else angle


def _yaw(orientation) -> float:
    x, y, z, w = orientation
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _as_floats(vector) -> list[float]:
    return [float(value) for value in vector]


def encode_reference(base, state, yaw, velocity=None, yaw_rate=None):
    """Encode the same position-error base for automatic and virtual-stick commands."""
    orientation = np.asarray(state.orientation_xyzw) / np.linalg.norm(state.orientation_xyzw)
    x, y, z, w = orientation
    if next(value for value in (w, x, y, z) if value != 0) < 0:
        orientation = -orientation
    base[3:7] = orientation
    yaw_error = wrap_to_pi(yaw - _yaw(state.orientation_xyzw))
    extra = [sin(yaw_error), cos(yaw_error)]
    if velocity is not None:
        extra.extend(velocity)
    if yaw_rate is not None:
        if velocity is None:
            raise ValueError("动态航向模式需要三维参考速度。")
        extra.append(yaw_rate)
    obs = np.concatenate((base, np.asarray(extra, dtype=np.float32)))
    if len(obs) != (23 if yaw_rate is not None else 22 if velocity is not None else 19) or not np.isfinite(obs).all():
        raise ValueError("完整参考指令必须包含有限数值。")
    return obs


class PositionYawEnv(GoalConditionedEnv):
    """Append sin/cos of relative yaw while retaining the position task and rotor state."""

    def __init__(self, *, configuration: ResolvedConfiguration, task: dict):
        self.v2_task = freeze_goal_task_v2(
            configuration.airframe, task, initial_rpy_rad=configuration.scene["initial_rpy_rad"],
        )
        super().__init__(configuration=configuration, task=position_task_for_v2(self.v2_task))
        self._scoring = self.v2_task.get("scoring")
        if self._scoring is not None:
            self._reward_weights = {**self._reward_weights, "position_weight": self._scoring["position_weight"]}
        self.observation_space = spaces.Box(
            np.concatenate((self.observation_space.low, [-1.0, -1.0])).astype(np.float32),
            np.concatenate((self.observation_space.high, [1.0, 1.0])).astype(np.float32),
            dtype=np.float32,
        )
        self._trajectory = self.v2_task.get("trajectory")
        self.tracking = None
        self._motion = (self._trajectory or {}).get("motion")
        self._yaw_rate = 0.0
        self._velocity_input = self._trajectory is not None and self._trajectory["variant"] == "velocity"
        if self._velocity_input:
            dim = 4 if self._motion else 3
            self.observation_space = spaces.Box(
                np.append(self.observation_space.low, [-np.inf]*dim).astype(np.float32),
                np.append(self.observation_space.high, [np.inf]*dim).astype(np.float32), dtype=np.float32,
            )
        self._target_yaw = 0.0
        self.environment_steps = 0
        self._episode_index = 0
        self._unified_course = self.v2_task.get("curriculum")
        if self._unified_course is None:
            self._course = dict(self.v2_task["initial_curriculum_stages"])
        else:
            self._course = dict.fromkeys(("yaw", "speed"), self._unified_course["initial_stage"])
            self._course_results = deque(maxlen=self._unified_course["window_episodes"])
        self._precision = self.v2_task.get("precision")
        if self._precision:
            self._yaw_limits = self._precision["yaw_levels_deg"]
            self._yaw_limit = self._yaw_limits[self._course["yaw"]][0]
        if self._motion:
            self._mode_window = deque(maxlen=self._course_results.maxlen)
            self._yaw_limit = self._yaw_limits[self._course["yaw"]][-1]
        self._mix = None
        if "unified" in self.v2_task:
            from .unified_course import MixedCourse
            self._mix = MixedCourse(self.v2_task["unified"])
        self._sample = None
        self._pending_episode = None
        self._hold_steps = max(1, ceil(self.v2_task["success"]["hold_s"] / self.control_dt_s - 1e-12))

    def seed_sampler(self, seed: int) -> None:
        """Initialize the independent reset sampler before publishing the step-zero checkpoint."""
        if type(seed) is not int or seed < 0:
            raise ValueError("初始状态采样种子必须是非负整数。")
        gym.Env.reset(self, seed=seed)
        self._pending_episode = None

    def curriculum_state(self) -> dict:
        pending = self._pending_episode
        if not self._needs_reset and self._decision == 0 and not self._evaluation:
            pending = {key: self._sample[key] for key in self._prepared_fields()}
        state = {
            **super().curriculum_state(),
            "environment_steps": self.environment_steps, "episode_index": self._episode_index,
            "yaw_stage": self._course["yaw"], "speed_stage": self._course["speed"],
            "rng_state": deepcopy(self.np_random.bit_generator.state),
            "sampler_seed": self.np_random_seed,
            "pending_episode": deepcopy(pending),
        }
        if self._unified_course is not None:
            state.update(course_stage=COURSE_STAGES[self._curriculum_stage - 1],
                         course_results=list(self._course_results))
        if self._precision:
            state["yaw_limit_deg"] = self._yaw_limit
        if self._motion:
            state["mode_window"] = list(self._mode_window)
        if self._mix:
            state["mixed"] = self._mix.snapshot()
        return state

    def _prepared_fields(self):
        fields = _PREPARED_FIELDS if self._unified_course is None else _PREPARED_FIELDS | {"course_stage"}
        if self._mix:
            fields |= {"task_kind", "reference_mode", "speed_level", "speed_limit_m_s", "stop_steps"}
        return fields | {"yaw_limit_deg"} if self._precision else fields

    def _validate_prepared(self, pending: dict, step: int, index: int, stages: dict, position_stage: int) -> None:
        if (not isinstance(pending, dict) or pending.keys() != self._prepared_fields()
                or type(pending["episode_index"]) is not int or pending["episode_index"] != index or index < 1
                or type(pending["start_step"]) is not int or pending["start_step"] != step
                or pending["speed_stage"] != stages["speed"] or pending["yaw_stage"] != stages["yaw"]
                or pending["curriculum_stage"] != position_stage):
            raise ValueError("检查点中的待开始回合无效。")
        if self._unified_course is not None and pending["course_stage"] != stages["yaw"]:
            raise ValueError("检查点中的待开始回合与统一课程阶段不一致。")
        airframe = self._sim.airframe
        validate_target_position(airframe, pending["target_position_m"])
        position = normalize_target_position(pending["initial_position_m"])
        rpy = finite_vector(pending["initial_rpy_rad"], 3, "初始姿态")
        velocity = finite_vector(pending["initial_linear_velocity_world_m_s"], 3, "初始线速度")
        finite_vector(pending["initial_angular_velocity_body_rad_s"], 3, "初始角速度")
        yaw = pending["target_yaw_rad"]
        yaw_delta = pending["target_yaw_delta_rad"]
        max_yaw_delta = YAW_RANGE_RAD[COURSE_STAGES.index(stages["yaw"])]
        if self._precision:
            max_yaw_delta = radians(pending["yaw_limit_deg"])
            if self._mix and pending["task_kind"] == "yaw":
                max_yaw_delta = radians(self._mix.settings["yaw_practice_deg"][stages["yaw"]])
        speed = pending["initial_speed_m_s"]
        limits = self.v2_task["speed_curriculum"]["stages"][COURSE_STAGES.index(stages["speed"])]
        seeds = pending["sample_seeds"]
        transitions = pending["stage_transitions"]
        if (not safe_initial_state(airframe, position, rpy) or not safe_velocity(airframe, position, rpy, velocity, limits)
                or type(yaw) not in (int, float) or not -pi <= yaw < pi
                or type(yaw_delta) not in (int, float) or not -max_yaw_delta <= yaw_delta <= max_yaw_delta
                or type(speed) not in (int, float) or speed != hypot(*velocity)
                or not isinstance(seeds, dict) or set(seeds) != set(_SAMPLE_STREAMS)
                or any(type(value) is not int or not 0 <= value < 2**32 for value in seeds.values())
                or not isinstance(transitions, list)):
            raise ValueError("检查点中的待开始回合采样数据无效。")
        expected_stages = stages if self._unified_course is None else {"unified": stages["yaw"]}
        courses = set()
        for event in transitions:
            course = event.get("course") if isinstance(event, dict) else None
            if (not isinstance(course, str) or course not in expected_stages or course in courses
                    or set(event) != {"course", "from_stage", "to_stage", "step", "time_s"}
                    or event["to_stage"] != expected_stages[course] or event["from_stage"] not in COURSE_STAGES
                    or COURSE_STAGES.index(event["to_stage"]) <= COURSE_STAGES.index(event["from_stage"])
                    or type(event["step"]) is not int or event["step"] != step
                    or event["time_s"] != step * self.control_dt_s):
                raise ValueError("检查点中的课程切换事件无效。")
            if course == "unified" and (
                COURSE_STAGES.index(event["to_stage"]) != COURSE_STAGES.index(event["from_stage"]) + 1
                or COURSE_STAGES.index(event["from_stage"]) < COURSE_STAGES.index(self._unified_course["initial_stage"])
            ):
                raise ValueError("统一课程切换事件必须从前一阶段推进。")
            courses.add(course)

    def restore_curriculum(self, state: dict) -> None:
        keys = {"stage", "recent_successes", "environment_steps", "episode_index", "yaw_stage", "speed_stage",
                "rng_state", "sampler_seed", "pending_episode"}
        if self._unified_course is not None:
            keys.update(("course_stage", "course_results"))
        if self._precision:
            keys.add("yaw_limit_deg")
        if self._motion:
            keys.add("mode_window")
        if self._mix:
            keys.add("mixed")
        if not isinstance(state, dict) or state.keys() != keys:
            raise ValueError("v2 课程与采样状态格式无效。")
        step, index, seed = state["environment_steps"], state["episode_index"], state["sampler_seed"]
        if any(type(value) is not int or value < 0 for value in (step, index, seed)):
            raise ValueError("v2 决策步数、回合编号或采样种子无效。")
        stages = {course: state[f"{course}_stage"] for course in self._course}
        if self._unified_course is None:
            for course, stage in stages.items():
                start = self.v2_task["initial_curriculum_stages"][course]
                # A reached schedule may still be spent in the previous stage until the next reset.
                available = self._stage_at_reset(course, start, step)
                if stage not in COURSE_STAGES[COURSE_STAGES.index(start):COURSE_STAGES.index(available) + 1]:
                    raise ValueError("v2 恢复阶段与已完成步数不一致。")
        else:
            stage, results = state["course_stage"], state["course_results"]
            if (stage not in COURSE_STAGES or type(state["stage"]) is not int
                    or state["stage"] != COURSE_STAGES.index(stage) + 1
                    or any(value != stage for value in stages.values()) or state["recent_successes"] != []
                    or not isinstance(results, list) or len(results) > self._course_results.maxlen
                    or any(type(result) is not bool for result in results)):
                raise ValueError("检查点中的统一课程阶段或成功率窗口无效。")
        if self._motion and (not isinstance(state["mode_window"], list)
                or len(state["mode_window"]) != len(results)
                or any(mode not in self._motion["yaw_modes"] for mode in state["mode_window"])):
            raise ValueError("航向模式窗口损坏。")
        rng = np.random.default_rng(seed)
        try:
            rng.bit_generator.state = state["rng_state"]
        except (TypeError, ValueError, KeyError, OverflowError) as error:
            raise ValueError("v2 随机数状态无效。") from error
        pending = state["pending_episode"]
        if self._precision:
            limit = state["yaw_limit_deg"]
            if (type(limit) is not int or limit not in self._yaw_limits[stage]
                    or pending is not None and (not isinstance(pending, dict) or pending.get("yaw_limit_deg") != limit)):
                raise ValueError("检查点的航向范围与统一课程不一致。")
        if self._mix:
            from .unified_course import MixedCourse
            from .unified_task import validate_mission
            restored = MixedCourse(self._mix.settings)
            restored.restore(state["mixed"],stage,state["mode_window"])
        if pending is not None:
            self._validate_prepared(pending, step, index, stages, state["stage"])
            if self._mix:
                validate_mission(pending, self._mix.settings, restored, self.control_dt_s)
        super().restore_curriculum({key: state[key] for key in ("stage", "recent_successes")})
        if self._unified_course is not None:
            self._course_results.clear()
            self._course_results.extend(results)
            if self._motion:
                self._mode_window.clear()
                self._mode_window.extend(state["mode_window"])
        self.environment_steps, self._episode_index = step, index
        self._course = stages
        if self._precision:
            self._yaw_limit = limit
        self._np_random, self._np_random_seed = rng, seed
        self._pending_episode = deepcopy(pending)
        if self._mix:
            self._mix = restored

    def _stage_at_reset(self, course: str, current: str, step: int) -> str:
        schedule = self.v2_task[f"{course}_curriculum"]
        reached = int(step >= schedule["stage_b_step"]) + int(step >= schedule["stage_c_step"])
        return COURSE_STAGES[max(COURSE_STAGES.index(current), reached)]

    def _unified_stage_at_reset(self) -> int:
        current = self._curriculum_stage
        results = self._course_results
        if (len(results) == results.maxlen
                and sum(results) / len(results) > self._unified_course["success_threshold"]):
            if self._mix:
                stage = self._mix.advance(current, self.task["max_stage"], results, self._mode_window)
                self._yaw_limit = self._yaw_limits[COURSE_STAGES[stage - 1]][-1]
                return stage
            if self._motion:
                for mode in self._motion["yaw_modes"]:
                    group = [ok for ok, tag in zip(results,self._mode_window,strict=True) if tag == mode]
                    if (len(group) < len(results)*self._motion["mode_min_fraction"]
                            or group and sum(group)/len(group) < self._motion["mode_success_floor"]):
                        return current
                if current < self.task["max_stage"]:
                    self._yaw_limit = self._yaw_limits[COURSE_STAGES[current]][-1]
                    return current+1
                return current
            if self._precision:
                levels = self._yaw_limits[COURSE_STAGES[current - 1]]
                if self._yaw_limit != levels[-1]:
                    self._yaw_limit = levels[levels.index(self._yaw_limit) + 1]
                    results.clear()
                    return current
                if current < self.task["max_stage"]:
                    self._yaw_limit = self._yaw_limits[COURSE_STAGES[current]][0]
            if current < self.task["max_stage"]:
                return current + 1
        return current

    def _stage_transition(self, course: str, previous: str, current: str) -> dict:
        return {"course": course, "from_stage": previous, "to_stage": current,
                "step": self.environment_steps, "time_s": self.environment_steps * self.control_dt_s}

    def _draw_reset(self, options, route_factory=route_for):
        airframe = self._sim.airframe
        values = self.np_random.integers(0, 2**32, size=len(_SAMPLE_STREAMS))
        seeds = {kind: int(value) for kind, value in zip(_SAMPLE_STREAMS, values, strict=True)}
        generators = {kind: np.random.default_rng(seed) for kind, seed in seeds.items()}
        transitions = []
        course = dict.fromkeys(self._course, "C") if options else dict(self._course)
        position_stage = self._curriculum_stage
        if not options:
            if self._unified_course is None:
                for name, previous in self._course.items():
                    course[name] = self._stage_at_reset(name, previous, self.environment_steps)
                    if course[name] != previous:
                        transitions.append(self._stage_transition(name, previous, course[name]))
            else:
                position_stage = self._unified_stage_at_reset()
                if position_stage != self._curriculum_stage:
                    current = COURSE_STAGES[position_stage - 1]
                    transitions.append(self._stage_transition("unified", self._course["yaw"], current))
                    course = dict.fromkeys(self._course, current)

        limits = self.v2_task["speed_curriculum"]["stages"][COURSE_STAGES.index(course["speed"])]
        stage = self.task["stages"][position_stage - 1]
        if options:
            position = normalize_target_position(options["initial_position_m"])
            target = validate_target_position(airframe, options["target_position_m"])
            rpy, angular = self._initial_rpy, (0.0,) * 3
            if options.get("perturb_initial_state", False):
                _, rpy, _, angular = draw_initial_state(
                    airframe, generators["initial_pose"], stage, target, self._initial_rpy, position=position,
                )
            velocity = finite_vector(options["initial_linear_velocity_world_m_s"], 3, "初始线速度")
            if not safe_initial_state(airframe, position, rpy) or not safe_velocity(airframe, position, rpy, velocity, limits):
                raise ValueError("评估初始条件不满足 v2 的净空、物理边界或速度条件。")
            yaw = options["target_yaw_rad"]
            if type(yaw) not in (float, int) or not -float_info.max <= yaw <= float_info.max:
                raise ValueError("评估目标航向须为有限弧度数。")
            target_yaw, yaw_delta = wrap_to_pi(yaw), None
        else:
            target = draw_target_position(airframe, generators["target_position"], stage, self.task["heldout_exclusion_radius_m"])
            position, rpy, _, angular = draw_initial_state(
                airframe, generators["initial_pose"], stage, target, self._initial_rpy,
            )
            velocity = draw_velocity(airframe, generators["initial_speed"], position, rpy, limits)
            yaw_bounds = (radians(self._yaw_limit) if self._precision
                          else YAW_RANGE_RAD[COURSE_STAGES.index(course["yaw"])])
            yaw_delta = float(generators["target_yaw"].uniform(-yaw_bounds, yaw_bounds))
            target_yaw = 0.0  # The actual Bullet initial yaw is available after reset.
            self._course = course
            if position_stage != self._curriculum_stage:
                self._curriculum_stage = position_stage
                self._course_results.clear()
                if self._motion:
                    self._mode_window.clear()

        self._episode_index += 1
        sample = {
            "episode_index": self._episode_index, "start_step": self.environment_steps,
            "target_position_m": _as_floats(target), "target_yaw_rad": float(target_yaw),
            "target_yaw_delta_rad": yaw_delta,
            "initial_position_m": _as_floats(position), "initial_rpy_rad": _as_floats(rpy),
            "initial_angular_velocity_body_rad_s": _as_floats(angular),
            "initial_linear_velocity_world_m_s": _as_floats(velocity), "initial_speed_m_s": hypot(*velocity),
            "speed_stage": course["speed"], "yaw_stage": course["yaw"], "curriculum_stage": position_stage,
            "sample_seeds": seeds, "stage_transitions": transitions,
        }
        if self._unified_course is not None:
            sample["course_stage"] = COURSE_STAGES[position_stage - 1]
        if self._precision and not options:
            sample["yaw_limit_deg"] = self._yaw_limit
        if self._mix:
            from .unified_task import set_mission
            stage = sample["course_stage"]
            if self._probe is not None:
                kind, mode, level = self._probe
            else:
                kind, mode = self._mix.draw(stage, self.np_random)
                level = self._mix.level
            set_mission(sample, self._mix.settings, kind, mode, level, self.control_dt_s)
        if self._trajectory:
            if self._motion:
                sample["target_yaw_rad"] = wrap_to_pi(rpy[2] + sample["target_yaw_delta_rad"])
            fit_route(sample, self._trajectory, self.control_dt_s, airframe, limits, route_factory=route_factory)
        return sample

    def reset(self, *, seed: int | None = None, options: dict | None = None, evaluation_yaw_deg=None, mission=None,
              evaluation_route=None):
        if not self._sim.is_open:
            raise RuntimeError("位置航向仿真环境已关闭。")
        # A preview may supply a geometry for a standalone evaluation mission.
        # Never retain a factory across resets or allow one in the training sampler.
        if evaluation_route is not None and (mission is None or not callable(evaluation_route)):
            raise ValueError("预览航线仅用于指定的独立评估任务。")
        route_factory = route_for if evaluation_route is None else evaluation_route
        if options is not None and not isinstance(options, dict):
            raise ValueError("位置航向环境重置选项须为对象。")
        if options and self._trajectory:
            raise ValueError("轨迹评估应指定独立课程和种子，不能使用固定终点探针。")
        if options and (
            set(options) - (_FIXED_RESET_KEYS | {"perturb_initial_state"})
            or not _FIXED_RESET_KEYS <= set(options)
            or type(options.get("perturb_initial_state", False)) is not bool
        ):
            raise ValueError("固定 v2 评估须同时指定初始位置、目标位置、目标航向和世界系初始线速度。")
        if seed is not None:
            self.seed_sampler(seed)
        if evaluation_yaw_deg is not None:
            if (not self._precision or options is not None or self.environment_steps or self._pending_episode
                    or self._course_results or evaluation_yaw_deg not in self._yaw_limits[self._course["yaw"]]):
                raise ValueError("课程评估须使用独立的空白环境和有效航向范围。")
            self._yaw_limit = evaluation_yaw_deg
        self._probe = None
        if mission is not None and (not self._mix or evaluation_yaw_deg is None):
            raise ValueError("指定任务仅用于独立统一 Actor 评估。")
        if self._mix and evaluation_yaw_deg is not None:
            if mission is not None and (not isinstance(mission, tuple) or len(mission)!=3):
                raise ValueError("任务探针应包含任务、航向和速度档。")
            from .unified_course import TASKS, TRACKS, MODES
            stage = self._course["yaw"]
            speeds = self._mix.settings["speeds_m_s"][stage]
            kind, mode, level = mission or ("track", None, len(speeds)-1)
            if mode is None:
                # Match the existing heading random stream without consuming training quotas.
                rng = deepcopy(self.np_random)
                yaw_seed = rng.integers(0, 2**32, size=len(_SAMPLE_STREAMS))[-1]
                mode = str(np.random.default_rng([yaw_seed, 23]).choice(MODES)) if kind in TRACKS else "fixed"
            if (kind not in TASKS or not self._mix.settings["mix_percent"][stage][kind]
                    or mode not in (MODES if kind in TRACKS else ("fixed",))
                    or type(level) is not int or not 0 <= level < len(speeds)):
                raise ValueError("评估任务、航向或速度档不适用。")
            self._probe = kind, mode, level
        if self._pending_episode is not None and not options:
            sample, self._pending_episode = self._pending_episode, None
        else:
            sample = self._draw_reset(options, route_factory)
        state = self._sim.reset(
            position=sample["initial_position_m"], orientation=bullet.getQuaternionFromEuler(sample["initial_rpy_rad"]),
            linear_velocity_world=sample["initial_linear_velocity_world_m_s"],
            angular_velocity_body=sample["initial_angular_velocity_body_rad_s"],
        )
        if not np.allclose(state.linear_velocity_world, sample["initial_linear_velocity_world_m_s"], rtol=0, atol=1e-9):
            raise RuntimeError("PyBullet 实际初始线速度与 v2 样本不一致。")
        actual_yaw = _yaw(state.orientation_xyzw)
        if sample["target_yaw_delta_rad"] is not None:
            sample["target_yaw_rad"] = wrap_to_pi(actual_yaw + sample["target_yaw_delta_rad"])
        self._sample = {
            **sample, "initial_yaw_rad": actual_yaw,
            "sampled_initial_linear_velocity_world_m_s": sample["initial_linear_velocity_world_m_s"],
            "initial_linear_velocity_world_m_s": _as_floats(state.linear_velocity_world),
            "initial_speed_m_s": hypot(*state.linear_velocity_world),
        }
        self._target_position, self._target_yaw = tuple(sample["target_position_m"]), sample["target_yaw_rad"]
        if self._trajectory:
            route = route_factory(self._sample, self._trajectory, self.control_dt_s)
            if self._mix:
                from .unified_route import UnifiedTracking
                settings = self._mix.settings
                self.tracking = UnifiedTracking(route, self._trajectory, settings["gate_radius_m"])
                self.max_episode_steps = route.end + ceil(settings["endpoint_s"]/self.control_dt_s)
                if not route.duration:
                    self.max_episode_steps = max(self.max_episode_steps, 500*(1+COURSE_STAGES.index(sample["course_stage"])))
                if self.max_episode_steps > self.v2_task["max_episode_steps"]:
                    raise ValueError("航线超过冻结任务的回合步数上限。")
                self._sample.update(episode_horizon=self.max_episode_steps, stop_interval=route.stop)
                if route.duration and "timing" in self._motion:
                    self._sample.update(
                        planned_mean_speed_m_s=float(route.distance[-1]/(route.duration*route.dt)),
                        planned_peak_speed_m_s=float(np.hypot(abs(route.velocity), route.vz).max()),
                        planned_peak_yaw_accel_rad_s2=float(np.max(np.abs(np.diff(route.rates)))/route.dt),
                    )
            else:
                self.tracking = TrackingEpisode(route, self._trajectory)
            if self._motion:
                self._yaw_rate = 0.
                self._phase_totals = {p: {"steps":0,"base":0.} for p in ("settle","track","hold")}
                if self._mix:
                    self._phase_components = {p: {} for p in self._phase_totals}
                self._sample.update(yaw_mode=route.mode, route_seed=route.seed, peak_curvature_m_inv=route.curvature,
                                    final_target_yaw_rad=route.yaw_at(route.end)[0])
            self._sample.update(route_spec=route.spec.copy(), route_angle_rad=route.angle,
                                final_target_position_m=list(route.at(route.end)[0]))
        self._decision, self._needs_reset = 0, False
        self._evaluation, self._elapsed_s = bool(options) or evaluation_yaw_deg is not None, 0.0
        self._episode_stage = sample["curriculum_stage"]
        arrival = self.task["arrival"] if self._unified_course is None else self.v2_task["success"]
        self._episode = PositionEpisode(
            state.position_world, self._target_position, arrival, self.max_episode_steps,
            self.control_dt_s, self._hover_thrust, self._thrusts(state),
        )
        self._joint_streak, self._arrival_time_s = 0, None
        self._gate_streaks = dict.fromkeys(("position", "linear_speed", "tilt", "yaw", "angular_speed"), 0)
        self._yaw_error_deg = []
        self._reward_sum = dict.fromkeys(("baseline", *_REWARD_TERMS, "failure", "yaw"), 0.0)
        if self._scoring is not None:
            self._first_stable_start_step = None
            self._stable_confirmation_step = None
            self._interrupted_stable_steps = 0
            self._longest_interrupted_stable_steps = 0
            self._base_return = 0.0
            self._confirmed_steps = 0
            self._cost_sum = dict.fromkeys(_REWARD_TERMS, 0.0)
            self._reward_sum.update(dict.fromkeys(_BONUS_TERMS, 0.0))
            if self._mix:
                from .unified_reward import WEIGHTS
                self._reward_sum = dict.fromkeys(("baseline","failure",*_BONUS_TERMS,*WEIGHTS),0.)
                self._cost_sum = dict.fromkeys(WEIGHTS.keys()-{"pace"},0.)
            elif self.tracking and self.tracking.strict:
                self._reward_sum.update({"tracking_"+key: 0. for key in self._trajectory["tracking_rewards"]})
            if self._precision and not self._mix:
                names = ["precision_" + key for key in self._precision["cost_caps"]]
                self._reward_sum.update(dict.fromkeys(names, 0.0))
                self._cost_sum.update(dict.fromkeys(names, 0.0))
        info = self._info(state, None, dist(state.position_world, self._target_position))
        info.update(self._telemetry(state, np.zeros(4), self._hover_thrust, self._thrusts(state)))
        if self.tracking:
            info.update(self.tracking.telemetry())
        info.update(self._yaw_telemetry(state), episode_sample=deepcopy(self._sample))
        return self._observation(state), info

    def _observation(self, state):
        base = super()._observation(state)
        if self.tracking and self.tracking.aim != self.tracking.position:
            # Only the controller sees a lead. Reward, gates and recording use the scheduled point.
            base[:3] = np.subtract(self.tracking.aim, state.position_world)
        return encode_reference(base, state, self._target_yaw,
                                self.tracking.velocity if self._velocity_input else None,
                                self._yaw_rate if self._motion else None)

    def _update_reference(self):
        if self.tracking:
            self.tracking.set_reference(self._decision)
            self._target_position = self.tracking.position
            if self._motion:
                self._target_yaw,self._yaw_rate = self.tracking.route.yaw_at(self._decision)

    def _angular_error(self, state):
        if self._motion and self.tracking.phase == "track":
            return rate_error(state.orientation_xyzw,state.angular_velocity_body,self._yaw_rate)**2
        return super()._angular_error(state)

    def _velocity_cost(self, state):
        if self.tracking and self.tracking.phase == "track" and self._velocity_input:
            return self._trajectory["velocity_weight"] * dist(state.linear_velocity_world, self.tracking.velocity)**2
        return super()._velocity_cost(state)

    def _yaw_telemetry(self, state):
        yaw = _yaw(state.orientation_xyzw)
        info = {
            "target_yaw_rad": self._target_yaw, "yaw_rad": yaw, "yaw_error_rad": wrap_to_pi(self._target_yaw - yaw),
            "speed_stage": self._sample["speed_stage"], "yaw_stage": self._sample["yaw_stage"],
        }
        if self._unified_course is not None:
            info["course_stage"] = self._sample["course_stage"]
        if self._motion:
            info.update(reference_yaw_rate_rad_s=self._yaw_rate, yaw_mode=self.tracking.route.mode)
        return info

    def _reward_components(self, base_reward, terminated, command, position_error, state, up_component, action_delta2, yaw_error):
        weights = self._reward_weights
        components = dict.fromkeys(self._reward_sum, 0.0)
        costs = dict.fromkeys(_REWARD_TERMS, 0.0)
        if terminated:
            components["failure"] = base_reward
        else:
            costs.update(zip(_REWARD_TERMS, (
                _position_cost(position_error, weights["position_weight"]),
                self._velocity_cost(state),
                weights["tilt_weight"] * (1 - up_component),
                weights["angular_velocity_weight"] * self._angular_error(state),
                weights["action_magnitude_weight"] * float(np.mean(command**2)), weights["action_delta_weight"] * action_delta2,
            ), strict=True))
            # Allocate the exponential penalty proportionally to its original weighted costs.
            total_cost = sum(costs.values())
            multiplier = (base_reward - 1) / total_cost if total_cost else 0.0
            components.update({name: value * multiplier for name, value in costs.items()})
            components["baseline"] = 1.0
        components["yaw"] = -self.v2_task["yaw_weight"] * (1 - cos(yaw_error))
        return components, costs

    def _precision_costs(self, state, distance, up, yaw):
        limits = self.v2_task["success"]
        speed = hypot(*state.linear_velocity_world)
        if self.tracking and self.tracking.phase == "track" and self._velocity_input:
            speed = dist(state.linear_velocity_world, self.tracking.velocity)
        omega = hypot(*state.angular_velocity_body)
        if self._motion and self.tracking.phase == "track":
            factors = self._precision["half_cost_multiples"]
            limits = {**limits, "position_m": self._motion["position_scale_m"]/factors["position"],
                      "yaw_error_deg": self._motion["yaw_scale_deg"]/factors["yaw"],
                      "angular_speed_rad_s": self._motion["angular_scale_rad_s"]/factors["angular_velocity"]}
            omega = self._angular_error(state)**.5
        return {
            "precision_position": penalty("position", distance, limits["position_m"],
                                          self._scoring["position_weight"], profile=self._precision),
            "precision_linear_velocity": penalty("linear_velocity", speed,
                                                 limits["linear_speed_m_s"], profile=self._precision),
            "precision_tilt": penalty("tilt", degrees(acos(up)), limits["tilt_deg"], profile=self._precision),
            "precision_yaw": penalty("yaw", abs(degrees(yaw)), limits["yaw_error_deg"],
                                     self.v2_task["yaw_weight"] / 0.2, profile=self._precision),
            "precision_angular_velocity": penalty("angular_velocity", omega,
                                                  limits["angular_speed_rad_s"], profile=self._precision),
        }

    def _record_joint(
        self, state, position_error: float, up_component: float, yaw_error: float, terminated: bool,
    ) -> tuple[bool, bool, bool]:
        success = self.v2_task["success"]
        yaw_deg = abs(degrees(yaw_error))
        self._yaw_error_deg.append(yaw_deg)
        if self.tracking and self.tracking.phase != "hold":
            # No hover credit during the launch dwell, pass-through points or reversals.
            return False, position_error <= success["position_m"], False
        gates = {
            "position": position_error <= success["position_m"],
            "linear_speed": hypot(*state.linear_velocity_world) <= success["linear_speed_m_s"],
            "tilt": up_component >= cos(np.deg2rad(success["tilt_deg"])),
            "yaw": yaw_deg <= success["yaw_error_deg"],
            "angular_speed": hypot(*state.angular_velocity_body) <= success["angular_speed_rad_s"],
        }
        all_gates_met = all(gates.values())
        previous_streak = self._joint_streak
        for key, valid in gates.items():
            self._gate_streaks[key] = self._gate_streaks[key] + 1 if valid and not terminated else 0
        self._joint_streak = previous_streak + 1 if all_gates_met and not terminated else 0
        arrival = self._arrival_time_s is None and self._joint_streak >= self._hold_steps
        if arrival:
            self._arrival_time_s = state.time_s
        if self._scoring is not None:
            if previous_streak and not self._joint_streak:
                self._interrupted_stable_steps += previous_streak
                self._longest_interrupted_stable_steps = max(self._longest_interrupted_stable_steps, previous_streak)
            if arrival:
                # A passing sample at decision k counts for the interval [k−1, k].
                self._first_stable_start_step = self._decision - self._joint_streak
                self._stable_confirmation_step = self._decision
        return arrival, gates["position"], all_gates_met

    def _summarize_v2(self, metrics: dict, truncated: bool, *, task_success: bool) -> dict:
        success = self.v2_task["success"]
        yaw_error = np.asarray(self._yaw_error_deg)
        yaw_tail = float(yaw_error[-100:].mean())
        return {
            **metrics, **deepcopy(self._sample),
            "arrival_time_s": self._arrival_time_s, "hover_success": task_success, "task_success": task_success,
            "full_500_step_success": task_success and self.max_episode_steps == 500,
            "position_precision_success": truncated and metrics["steady_state_error_m"] <= success["position_m"],
            "yaw_precision_success": truncated and yaw_tail <= success["yaw_error_deg"],
            "steady_state_yaw_error_deg": yaw_tail, "yaw_rmse_deg": float(np.sqrt(np.mean(np.square(yaw_error)))),
            **{f"{key}_success": truncated and streak >= self._hold_steps for key, streak in self._gate_streaks.items()},
            "reward_components": dict(self._reward_sum),
            **({"hold_gate_passes": sum(streak >= self._hold_steps for streak in self._gate_streaks.values())
                if truncated else 0} if self._precision else {}),
        }

    @property
    def continuous_hold_s(self) -> float:
        return self._joint_streak * self.control_dt_s

    def _score_metrics(self) -> dict:
        dt = self.control_dt_s
        start, confirmation = self._first_stable_start_step, self._stable_confirmation_step
        return {
            "base_return": self._base_return,
            "early_arrival_bonus": self._reward_sum["early_arrival"],
            "sustained_hover_bonus": self._reward_sum["sustained_hover"],
            "first_stable_start_s": None if start is None else start * dt,
            "stable_confirmation_s": None if confirmation is None else confirmation * dt,
            "tail_stable_s": self.continuous_hold_s,
            **({"confirmed_segments_s": self._confirmed_steps * dt}
               if self._precision and self._precision.get("bonus_mode") == "segments" else {}),
            "interrupted_stable_s": self._interrupted_stable_steps * dt,
            "longest_interrupted_stable_s": self._longest_interrupted_stable_steps * dt,
            "reward_costs": dict(self._cost_sum),
            "initial_distance_m": dist(self._sample["initial_position_m"], self._sample["target_position_m"]),
        }

    def step(self, action):
        transition = self._advance(action, score=False) if self._mix else self._advance(action)
        obs, reward, terminated, truncated, info, state, command, targets = transition
        if not self._evaluation:
            self.environment_steps += 1
        thrusts = self._thrusts(state)
        info.update(self._telemetry(state, command, targets, thrusts))
        info.update(self._yaw_telemetry(state))
        up_component = _up_component(state)
        position_error, yaw_error = info["position_error_m"], info["yaw_error_rad"]
        action_delta2, _ = self._episode.record(
            state, up_component, command, targets, thrusts, position_error, state.time_s - self._elapsed_s,
        )
        self._elapsed_s = state.time_s
        if self._mix:
            from .unified_reward import step_score
            components, costs = step_score(self.v2_task, self.tracking, self._decision, state, command,
                                           action_delta2, yaw_error, up_component, terminated)
            reward = sum(components.values())
        else:
            if not terminated:
                reward *= _exponential_reward(self._reward_weights["action_delta_weight"] * action_delta2)
            components, costs = self._reward_components(reward, terminated, command, position_error, state,
                                                        up_component, action_delta2, yaw_error)
        if self._precision and not self._mix and not terminated:
            extra = self._precision_costs(state, position_error, up_component, yaw_error)
            total = sum(extra.values())
            revised = reward * _exponential_reward(total)
            multiplier = (revised - reward) / total if total else 0.0
            components.update({name: value * multiplier for name, value in extra.items()})
            costs.update(extra)
            reward = revised
        arrival, in_range, all_gates_met = self._record_joint(state, position_error, up_component, yaw_error, terminated)
        info.update(in_target_position_range=in_range, all_stability_conditions_met=all_gates_met)
        task_success = truncated and self._joint_streak >= self._hold_steps
        tracking_metrics = {}
        if self.tracking:
            if self.tracking.strict and not self._mix and not terminated:
                tracking_scores = self.tracking.score_step(self._decision, position_error, yaw_error)
                components.update(tracking_scores)
                reward += sum(tracking_scores.values())
            self.tracking.record(self._decision, state, command, position_error,yaw_error)
            info.update(self.tracking.telemetry())
            if self._mix and self.tracking.first_breach == self._decision:
                info["first_peak_breach"] = True
            if terminated or truncated:
                tracking_metrics = self.tracking.metrics(truncated, task_success)
                task_success = tracking_metrics["task_success"]
        if not self._mix:
            reward += components["yaw"]
        elif task_success and tracking_metrics.get("effective_speed_m_s") is not None:
            components["pace"] = self._mix.settings["weights"]["pace"] * min(
                1., tracking_metrics["effective_speed_m_s"]/self.tracking.route.speed_limit)
            reward += components["pace"]
        if self._scoring is not None:
            info["reward_costs"] = costs
            self._base_return += reward
            if self._motion:
                totals = self._phase_totals[self.tracking.phase]
                totals["steps"] += 1
                totals["base"] += reward
            for name, value in costs.items():
                self._cost_sum[name] += value
            segments = self._precision and self._precision.get("bonus_mode") == "segments"
            if segments and self._joint_streak >= self._hold_steps:
                # Count the complete interval once it qualifies, then only new steps.
                self._confirmed_steps += self._hold_steps if self._joint_streak == self._hold_steps else 1
            if task_success or (segments and truncated and self._confirmed_steps):
                offset = self.tracking.route.end if self._motion else 0
                early, hover = terminal_bonuses(
                    self._scoring, first_start=self._first_stable_start_step-offset,
                    tail_steps=self._confirmed_steps if segments else self._joint_streak,
                    horizon=self.max_episode_steps-offset,
                )
                components.update(early_arrival=early, sustained_hover=hover)
                reward += early + hover
        for name, value in components.items():
            self._reward_sum[name] += value
            if self._mix:
                phase = self._phase_components[self.tracking.phase]
                phase[name] = phase.get(name, 0.) + value
        info["reward_components"] = components
        info["arrival_event"] = arrival
        info["arrival_time_s"] = self._arrival_time_s
        if terminated or truncated:
            old_metrics = self._episode.summarize(completed_horizon=truncated, stage=self._episode_stage)
            metrics = self._summarize_v2(old_metrics, truncated, task_success=task_success)
            if self._scoring is not None:
                metrics.update(self._score_metrics())
            if self.tracking:
                metrics.update(tracking_metrics)
                metrics["overshoot_m"] = None  # The reference changes over the route.
            if self._motion:
                metrics["phase_mean_reward"] = {p: t["base"]/t["steps"] if t["steps"] else None
                                                for p,t in self._phase_totals.items()}
            if self._mix:
                metrics["phase_reward_components"] = self._phase_components
                metrics["phase_mean_reward"] = {
                    p: sum(self._phase_components[p].values())/t["steps"] if t["steps"] else None
                    for p,t in self._phase_totals.items()
                }
                metrics["mean_reward_per_step"] = sum(self._reward_sum.values()) / self._decision
                metrics["reward_per_second"] = sum(self._reward_sum.values()) / state.time_s
                metrics["full_500_step_success"] = task_success and self.max_episode_steps==500
            if not self._evaluation:
                if self._mix:
                    self._mix.finish(self._sample["task_kind"],self.tracking.route.mode,self._course_results.maxlen)
                if self._motion:
                    self._mode_window.append(self.tracking.route.mode)
                if self._unified_course is None:
                    self._record_curriculum(old_metrics["task_success"])
                else:
                    self._course_results.append(metrics["task_success"])
            info["episode_metrics"] = metrics
            info["next_curriculum_stage"] = self._curriculum_stage
        return obs, reward, terminated, truncated, info
