import { t, tr } from './i18n.ts'
import { gateSummary, trackingKeys, trackingTerms, yawNames, type YawMode } from './trajectory.ts'
import { missionNames, flightWeights, referenceInputs, referenceTransferFacts, transferFacts, unifiedFlightTitle,
  type FlightSettings, type Mission } from './flightTask.ts'
import { useState } from 'react'
import { trackingPrecision } from './trainingMetrics.ts'
import { useApi } from './api.ts'
import { arrivalFields, stageRanges } from './GoalTaskFields.tsx'
import { PrecisionSnapshot } from './PrecisionScoring.tsx'
import { RewardScoreSummary } from './RewardScoring.tsx'
import { precisionKeys, precisionTerms, rewardSummaryFrom, scoreValue, stableTimeLabel } from './trainingScoring.ts'
import type { RecentRewards, RewardSummary } from './trainingScoring.ts'
import { runRoot } from './trainingManagement.ts'
import type { RunMetadata } from './trainingManagement.ts'
import type { EpisodeSample, Precision, SuccessV2 } from './trainingTaskV2.ts'
import { degrees, successFields, speedFields, yawDegreesPerStage } from './trainingTaskV2.ts'

type Snapshot = {
  configuration: Record<string, unknown> | null
  sha256: string | null
  history_available: boolean
  creation_metadata?: Pick<RunMetadata, 'display_name' | 'category_id' | 'category_name' | 'group_id' | 'group_name'> | null
}

const fallback = '—'
const missing = '未记录'
const endReasons: Record<string, string> = {
  time_limit: '达到回合时限', ground_contact: '接地', out_of_bounds: '超出边界', excessive_tilt: '倾角超限',
}
const episodeCostLabels: Record<string, string> = {
  position: '位置误差', linear_velocity: '线速度', tilt: '机体倾角', angular_velocity: '角速度',
  action_magnitude: '动作幅度', action_delta: '动作变化',
}
const parameterLabels: Record<string, string> = {
  learning_rate: '学习率', gamma: '折扣因子', gae_lambda: 'GAE λ', clip_range: 'PPO 裁剪范围',
  batch_size: '批大小', n_steps: '每轮采样步数', n_epochs: '更新轮数', ent_coef: '熵系数',
  tau: '目标网络软更新系数', buffer_size: '回放容量', learning_starts: '预热步数',
  train_freq: '更新频率', gradient_steps: '梯度步数', optimize_memory_usage: '节省回放内存',
}
const algorithmFields: Record<string, string[]> = {
  ppo: ['learning_rate', 'gamma', 'gae_lambda', 'clip_range', 'n_epochs', 'ent_coef'],
  sac: ['learning_rate', 'gamma', 'tau', 'ent_coef', 'learning_starts', 'train_freq', 'gradient_steps', 'optimize_memory_usage'],
}
const rewardFields = {
  position_weight: '位置误差权重', linear_velocity_weight: '线速度权重', tilt_weight: '姿态误差权重',
  angular_velocity_weight: '角速度权重', action_magnitude_weight: '动作幅度权重', action_delta_weight: '动作变化率权重',
  failure_reward: '失败回报',
}

function object(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {}
}

function display(value: unknown): string {
  if (value == null) return missing
  if (typeof value === 'string') return value
  if (typeof value === 'number') return value.toLocaleString('zh-CN', { maximumFractionDigits: 20 })
  if (typeof value === 'boolean') return value ? '是' : '否'
  return JSON.stringify(value)
}

function withUnit(value: unknown, suffix: string): string {
  return value == null ? missing : `${display(value)} ${suffix}`
}

function pass(value: boolean | undefined) {
  return value == null ? fallback : value ? '通过' : '未通过'
}

function vector(value?: number[], digits = 4): string {
  return value ? value.map((part) => part.toFixed(digits)).join(', ') : fallback
}

function Facts({ rows, compact = false }: { rows: [string, string][]; compact?: boolean }) {
  return <dl className={`run-facts ${compact ? 'mission-facts' : ''}`}>
    {rows.map(([label, value]) => <div key={label}><dt>{tr(label)}</dt><dd>{value}</dd></div>)}
  </dl>
}

export function EpisodeFacts({ sample, heading, controlHz }: { sample: EpisodeSample; heading?: string; controlHz?: number }) {
  const metrics = sample.completed ? sample.metrics : null
  const tracking = trackingPrecision(metrics?.tracking_gate_results)
  return <div className="episode-facts">
    {heading && <h3>{tr(heading)}</h3>}
    <Facts compact rows={[
      ['回合', `第 ${sample.episode_index?.toLocaleString('zh-CN') ?? fallback} 回合 · 起始 ${sample.start_step.toLocaleString('zh-CN')} 步`],
      ...(sample.task_kind ? [
        ['任务', missionNames[sample.task_kind]],
        ['本回合时限', withUnit(sample.episode_horizon, '步')],
        ['当前速度档', sample.speed_level == null ? missing : String(sample.speed_level+1)],
        ...(sample.task_kind === 'hover' || sample.task_kind === 'yaw' ? [] :
          [['本回合参考速度上限', withUnit(sample.speed_limit_m_s, 'm/s')]] satisfies [string,string][]),
        ...(sample.planned_mean_speed_m_s != null ? [
          ['航线计划均速（含途中停车）', scoreValue(sample.planned_mean_speed_m_s, 'm/s')],
          ['航线计划峰值速度', scoreValue(sample.planned_peak_speed_m_s, 'm/s')],
          ['计划航向角加速度峰值', scoreValue(sample.planned_peak_yaw_accel_rad_s2, 'rad/s²')],
        ] satisfies [string,string][] : []),
        ...(metrics?.space_gates ? [
          ['按序穿门', display(metrics.passed_space_gates)+' / '+display(metrics.space_gates)],
          ['有效速度', scoreValue(metrics.effective_speed_m_s, 'm/s')],
          ['速度加分', scoreValue(metrics.reward_components?.pace, '分')],
        ] satisfies [string,string][] : []),
      ] satisfies [string,string][] : []),
      ...(sample.route_spec && sample.task_kind !== 'hover' && sample.task_kind !== 'yaw' ? [
        ['航线终点', vector(sample.final_target_position_m, 3) + ' m'],
        ['航线跨度与段数', sample.route_spec.span_m + ' m × ' + sample.route_spec.repeats],
      ] satisfies [string, string][] : []),
      [sample.route_spec ? '参考起点' : '目标位置（世界）', `${vector(sample.target_position_m, 3)} m`],
      ...(sample.yaw_mode ? [['航向模式',yawNames[sample.yaw_mode]]] satisfies [string,string][] : []),
      [sample.yaw_mode ? '初始参考航向' : '目标航向', typeof sample.target_yaw_rad === 'number' ? `${degrees(sample.target_yaw_rad).toFixed(3)}°` : fallback],
      ['初始线速度 X / Y / Z', `${vector(sample.initial_linear_velocity_world_m_s, 5)} m/s`],
      ['初始速度范数', typeof sample.initial_speed_m_s === 'number' ? `${sample.initial_speed_m_s.toFixed(5)} m/s` : fallback],
      sample.course_stage ? ['统一课程阶段', sample.course_stage] :
        ['速度课程 / 航向课程', `${sample.speed_stage ?? fallback} / ${sample.yaw_stage ?? fallback}`],
      ...(metrics ? [
        ['总回报', scoreValue(metrics.return, '分')],
        ['基础回报', scoreValue(metrics.base_return, '分')],
        ['实际早到分', scoreValue(metrics.early_arrival_bonus, '分')],
        ['实际持续悬停分', scoreValue(metrics.sustained_hover_bonus, '分')],
        ['首次稳定区间起点', stableTimeLabel(metrics.first_stable_start_s)],
        ['首次确认到达时刻', stableTimeLabel(metrics.stable_confirmation_s)],
        ...(metrics.confirmed_segments_s != null ? [['累计达标片段时长', scoreValue(metrics.confirmed_segments_s, 's')]] satisfies [string, string][] : []),
        ['末段连续保持时长', scoreValue(metrics.tail_stable_s, 's')],
        ['回合中已中断的稳定时长', scoreValue(metrics.interrupted_stable_s, 's')],
        ['最长已中断的稳定区间', scoreValue(metrics.longest_interrupted_stable_s, 's')],
        ...(sample.route_spec && sample.task_kind !== 'hover' && sample.task_kind !== 'yaw' ? [
          ['途中位置精度', pass(metrics.tracking_gate_results === undefined ? metrics.tracking_precision_success : tracking.tracking_position)],
          ['途中航向精度', tracking.tracking_yaw == null ? missing : pass(tracking.tracking_yaw)],
          ['途中位置 RMSE', scoreValue(metrics.tracking_rmse_m,'m')],
          ['途中峰值', scoreValue(metrics.tracking_peak_m,'m')],
          ...(metrics.tracking_gate_results !== undefined ? [
            ['途中六项验收',gateSummary(metrics.tracking_gate_results)],
            ['位置 P95',scoreValue(metrics.tracking_p95_m,'m')],
            ['最大航点误差',scoreValue(metrics.tracking_waypoint_peak_m,'m')],
            ['航向 RMSE',scoreValue(metrics.tracking_yaw_rmse_rad == null ? undefined : degrees(metrics.tracking_yaw_rmse_rad),'°')],
            ['航向峰值',scoreValue(metrics.tracking_yaw_peak_rad == null ? undefined : degrees(metrics.tracking_yaw_peak_rad),'°')],
            ...trackingKeys.filter(key=>metrics.reward_components?.['tracking_'+key] != null).map((key): [string,string]=>[trackingTerms[key],scoreValue(metrics.reward_components?.['tracking_'+key],'分')]),
          ] satisfies [string,string][] : []),
          ['移动速度 RMSE', scoreValue(metrics.tracking_speed_rmse_m_s,'m/s')],
          [metrics.tracking_gate_results === undefined ? '航线 / 途中位置 / 终点' : '航线 / 途中六项 / 终点', [metrics.route_completed,metrics.tracking_precision_success,metrics.hover_success].map(pass).join(' / ')],
        ] satisfies [string, string][] : []),
        ['任务成功', pass(metrics.task_success)],
        ['终止原因', metrics.end_reason == null ? '无记录' :
          endReasons[metrics.end_reason] ?? metrics.end_reason],
        ...(metrics.stable_confirmation_s === undefined ? [
          ['首次联合达标（原口径）', stableTimeLabel(metrics.arrival_time_s)] as [string, string],
        ] : []),
        ...precisionKeys.map((key): [string, string] => {
          const term = precisionTerms[key]
          return [term.label + '连续达标', pass(metrics[`${term.gate}_success`])]
        }),
        ['末段位置精度（平均误差）', pass(metrics.position_precision_success)],
        ['末段航向精度（平均绝对误差）', pass(metrics.yaw_precision_success)],
      ] satisfies [string, string][] : []),
    ]} />
    {metrics?.reward_costs && <details className="training-advanced">
      <summary>{t("逐步加权代价累计")}</summary>
      <Facts compact rows={Object.entries(sample.task_kind ? Object.fromEntries(Object.entries(flightWeights).filter(([k]) => k !== 'pace')) : { ...episodeCostLabels, ...(metrics.reward_costs?.precision_position != null ? {
        precision_position: '近目标位置', precision_linear_velocity: '低速保持', precision_tilt: '倾角精度',
        precision_yaw: '航向精度', precision_angular_velocity: '角速度精度',
      } : {}) }).map(([key, label]) =>
        [label, scoreValue(metrics.reward_costs?.[key], '')])} />
    </details>}
    {sample.completed && <details className="training-advanced">
      <summary>{t("采样与指标数据")}</summary>
      <pre className="run-json">{JSON.stringify({ ...sample, control_hz: controlHz }, null, 2)}</pre>
    </details>}
  </div>
}

function revisionLabel(value: unknown): string {
  const revision = object(value)
  return revision.id == null || revision.revision == null ? missing : `${display(revision.id)} · 修订 ${display(revision.revision)}`
}

function courseRanges(position: Record<string, unknown>, speed: Record<string, unknown>, v2: boolean, levels: Record<string, unknown>, motion: boolean) {
  const stages = Array.isArray(position.stages) ? position.stages : []
  const speedStages = Array.isArray(speed.stages) ? speed.stages : []
  return ['A', 'B', 'C'].map((name, index) => {
    const ranges = object(stages[index])
    const velocity = object(speedStages[index])
    return <details key={name} className="training-advanced goal-stage">
      <summary>{t("阶段")} {v2 ? name : index + 1} {t("的取值范围")}</summary>
      <Facts compact rows={[
        ...Object.entries(stageRanges).filter(([key]) => !v2 || key !== 'initial_linear_velocity_range_m_s').map(
          ([key, label]): [string, string] => [label, display(ranges[key])]),
        ...(v2 ? [
          ['目标航向（相对初始航向）', Array.isArray(levels[name]) ? '±' + (motion ? levels[name].slice(-1) : levels[name]).join('° → ±') + '°' : `±${yawDegreesPerStage[index]}°`],
          ...Object.entries(speedFields).map(([key, label]): [string, string] => [label, withUnit(velocity[key], 'm/s')]),
        ] satisfies [string, string][] : []),
      ]} />
    </details>
  })
}

function FrozenCourse({ v2, position, scoring, recent }: {
  recent: RecentRewards
  v2: unknown; position: Record<string, unknown>; scoring: RewardSummary | null
}) {
  const v2Task = object(v2)
  const precision = object(v2Task.precision)
  const unified = v2Task.curriculum != null
  const curriculum = object(unified ? v2Task.curriculum : position.curriculum)
  const arrival = object(position.arrival)
  const success = object(v2Task.success)
  const yaw = object(v2Task.yaw_curriculum)
  const speed = object(v2Task.speed_curriculum)
  const initialStages = object(v2Task.initial_curriculum_stages)
  const reward = object(position.reward)

  const flight = v2Task.unified as FlightSettings | undefined
  const combined = Boolean(!flight && scoring && precision.cost_caps && precision.half_cost_multiples)
  return <>
    <section className="run-subsection">
      <h3>{t("课程与取值范围")}</h3>
      <Facts compact rows={[
        ['课程类型', flight ? '统一 Actor · 五类任务与分档速度' : unified ? '统一课程 · 位置、航向与初始速度' : v2 ? '历史课程 · 位置、航向与初始速度独立' : '位置课程'],
        ...(precision.version ? [
          ['课程推进', '逐档清空窗口，按严格任务成功率晋级'],
          ['策略特征', '水平航向坐标 · 悬停配平中心化'],
          ['探索标准差（初始 / 近目标）', display(object(precision.noise).initial_std) + ' / ' + display(object(precision.noise).near_std)],
        ] satisfies [string, string][] : []),
        ['初始阶段', display(unified ? curriculum.initial_stage : position.stage)],
        ['最高阶段', display(unified ? curriculum.max_stage : position.max_stage)],
        ['推进统计窗口', withUnit(curriculum.window_episodes, '回合')],
        ['推进成功率门槛', typeof curriculum.success_threshold === 'number' ?
          `${unified ? '严格高于 ' : '至少 '}${display(curriculum.success_threshold * 100)}%` : missing],
        ...(v2 && !unified ? [
          ['初始航向 / 初始速度阶段', `${display(initialStages.yaw)} / ${display(initialStages.speed)}`],
          ['航向阶段 B 切换步数', withUnit(yaw.stage_b_step, '步')],
          ['航向阶段 C 切换步数', withUnit(yaw.stage_c_step, '步')],
          ['初始速度阶段 B 切换步数', withUnit(speed.stage_b_step, '步')],
          ['初始速度阶段 C 切换步数', withUnit(speed.stage_c_step, '步')],
        ] satisfies [string, string][] : []),
      ]} />
      {courseRanges(position, speed, Boolean(v2), object(precision.yaw_levels_deg), Boolean(object(v2Task.trajectory).motion))}
    </section>
    {v2 && <section className="run-subsection">
      <h3>{tr(combined ? '成功判定与精度代价' : '回合成功判定')}</h3>
      <Facts compact rows={[
        [flight ? '按航线动态计算时限，最多' : '必须正常完成', withUnit(v2Task.max_episode_steps, '步')],
        ...Object.entries(successFields).filter(([key]) => !combined || key === 'hold_s').map(([key, { label, unit }]): [string, string] => [label, withUnit(success[key], unit)]),
      ]} />
      {combined && <PrecisionSnapshot profile={precision as Precision} success={success as SuccessV2} recent={recent} />}
    </section>}
    {!unified && <section className="run-subsection">
      <h3>{tr(v2 ? '历史位置课程到达条件' : '目标到达条件')}</h3>
      <Facts compact rows={Object.entries(arrivalFields).map(([key, label]) => [label, display(arrival[key])])} />
    </section>}
    <section className="run-subsection">
      <h3>{tr(flight || scoring ? '奖励与评分' : '奖励设置')}</h3>
      {flight ? <Facts compact rows={[
        ['版本', flight.version],
        ['任务成功率下限 / 最少回合', display(flight.task_success_floor)+' / '+display(flight.task_min_samples)],
        ...Object.entries(flight.mix_percent).map(([stage,mix]): [string,string] => [
          stage+' 阶段配比', Object.entries(mix).map(([key,n])=>missionNames[key as Mission]+' '+n+'%').join(' · ')]),
        ...Object.entries(flight.speeds_m_s).map(([stage,v]): [string,string] => [stage+' 阶段速度档', v.join(' → ')+' m/s']),
        ['穿越倍率',display(flight.race_multiplier)],
        ['空间门半径',withUnit(flight.gate_radius_m,'m')],
        ['停车概率 / 时间',display(flight.pause_probability)+' / '+withUnit(flight.pause_s,'s')],
        ['末端停留',withUnit(flight.endpoint_s,'s')],
        ...Object.entries(flight.weights).map(([k,v]): [string,string] => [flightWeights[k] ?? k,display(v)]),
        ['早到分上限',display(object(v2Task.scoring).early_arrival_max)],
        ['持续悬停分上限',display(object(v2Task.scoring).sustained_hover_max)],
      ]}/> : <>
      {scoring && <Facts compact rows={[
        ['航向奖励权重', display(scoring.weights.yaw_weight)],
        ['逐步位置误差权重', display(scoring.weights.position_weight)],
        ...(combined ? [['早到分与悬停分结算', precision.bonus_mode === 'segments' ? '跑满后按达标片段结算' : '严格成功后结算']] satisfies [string, string][] : []),
      ]} />}
      {scoring ? <RewardScoreSummary summary={scoring} /> : <Facts compact rows={[
        ...Object.entries(rewardFields).map(([key, label]): [string, string] => [label, display(reward[key])]),
        ...(v2 ? [['航向奖励权重', display(v2Task.yaw_weight)]] satisfies [string, string][] : []),
      ]} />}</>}
    </section>
  </>
}

function ConfigurationFacts({ data, sha256, metadata, recent, inherited }: {
  inherited: boolean
  recent: RecentRewards
  data: Record<string, unknown>; sha256: string | null; metadata: Snapshot['creation_metadata'];
}) {
  const contract = object(data.contract)
  const vehicle = object(data.vehicle)
  const scene = object(data.scene)
  const revisions = object(data.configuration_revisions)
  const physics = object(data.resolved_physics)
  const timing = object(data.episode_timing)
  const settings = object(data.hyperparameters)
  const v2 = data.goal_task_v2
  const task = v2 ?? data.goal_task
  const taskSettings = object(task)
  const dimensions = typeof contract.observation_dimensions === 'number' ? contract.observation_dimensions : undefined
  const transfer: [string, string][] = inherited ? [['Actor 初始化', '继承来源检查点权重，详见 Fork 来源']] : dimensions === 30 ? referenceTransferFacts(object(data.reference_transfer)) :
    transferFacts(object(data.unified_transfer))
  const guidance = object(object(taskSettings.trajectory).guidance)
  const motion = object(object(taskSettings.trajectory).motion)
  const position = v2 ? object(taskSettings.position_task) : taskSettings
  const algo = typeof data.algo === 'string' ? data.algo : ''
  const layout = Array.isArray(data.net_arch) ? data.net_arch.join(' × ') : missing
  const duration = timing.nominal_duration_s ?? (typeof physics.physics_dt_s === 'number' &&
    typeof physics.control_substeps === 'number' && typeof data.max_episode_steps === 'number' ?
    physics.physics_dt_s * physics.control_substeps * data.max_episode_steps : null)
  const metadataLabel = (value: unknown) => metadata ? value == null ? '未设置' : display(value) : missing

  return <>
    <Facts compact rows={[
      ['创建时名称', metadataLabel(metadata?.display_name)],
      ['创建时分类', metadataLabel(metadata?.category_name ?? metadata?.category_id)],
      ['创建时实验系列', metadataLabel(metadata?.group_name ?? metadata?.group_id)],
      ['训练任务', taskSettings.unified ? unifiedFlightTitle(dimensions) + ' PPO' : taskSettings.trajectory ? '连续轨迹跟踪 PPO' : v2 ? '位置与航向控制 v2' : task ? '目标条件位置控制 v1' : algo ? '固定目标悬停' : missing],
      ...(dimensions === 30 || dimensions === 32 ? [
        ['参考输入', dimensions === 32 ? referenceInputs + '、航向前视残差和参考航向角速度变化' : referenceInputs],
        ['位置前视时间', withUnit(contract.reference_lookahead_s, 's')],
        ...(contract.yaw_lookahead_s != null ? [['航向前视时间', withUnit(contract.yaw_lookahead_s, 's')]] satisfies [string, string][] : []),
      ] satisfies [string, string][] : []),
      ...(!task ? [['悬停目标（世界坐标）', withUnit(data.target_position_m, 'm')]] satisfies [string, string][] : []),
      ...(taskSettings.trajectory ? [
        ['途中 RMSE / 峰值（m）', display(object(taskSettings.trajectory).rmse_m) + ' / ' + display(object(taskSettings.trajectory).peak_m)],
        ...(taskSettings.unified || object(taskSettings.trajectory).tracking_rewards ? [
          ['途中位置 P95 上限',withUnit(object(taskSettings.trajectory).p95_m,'m')],
          ['途中航向 RMSE / 峰值（°）',display(object(taskSettings.trajectory).yaw_rmse_deg)+' / '+display(object(taskSettings.trajectory).yaw_peak_deg)],
          ...trackingKeys.filter(key=>key in object(object(taskSettings.trajectory).tracking_rewards)).map((key): [string,string]=>[
            trackingTerms[key]+(key.endsWith('_mse') ? '系数' : '上限'),
            withUnit(object(object(taskSettings.trajectory).tracking_rewards)[key],'分')]),
        ] satisfies [string,string][] : []),
        ['准备步数', display(object(taskSettings.trajectory).settle_steps)],
        ['速度补偿', guidance.enabled ? '前向 ' + display(guidance.forward_s) + ' s · 侧向 ' + display(guidance.lateral_s)
          + ' s · 最大偏移 ' + display(guidance.max_offset_m) + ' m · ' + display(guidance.version) : '关闭'],
        ...(motion.yaw_modes ? [
          ['航向模式',(motion.yaw_modes as YawMode[]).map(k=>yawNames[k]).join(' · ')],
          ...(taskSettings.unified ? [['静止指令', '统一 Actor']] satisfies [string,string][] : [
          ['静止指令悬停保护',display(motion.hold_anchor)],
          ['途中位置 / 转动 / 航向尺度',display(motion.position_scale_m)+' m · '+display(motion.angular_scale_rad_s)+' rad/s · '+display(motion.yaw_scale_deg)+'°'],
          ] satisfies [string,string][]),
          ['航向模式最低占比 / 成功率',display(motion.mode_min_fraction)+' / '+display(motion.mode_success_floor)],
          ['速度 / 加速度 / 加加速度限制',display(motion.max_speed_m_s)+' m/s · '+display(motion.max_acceleration_m_s2)+' m/s² · '+display(motion.max_jerk_m_s3)+' m/s³'],
          ['航向速率限制',withUnit(motion.max_yaw_rate_rad_s,'rad/s')],
          ...(motion.timing ? [
            ['机型余量调速', display(object(motion.timing).version)],
            ['配平航向角加速度上限', withUnit(object(motion.timing).yaw_acceleration_rad_s2, 'rad/s²')],
            ['航向角加加速度上限', withUnit(object(motion.timing).yaw_jerk_rad_s3, 'rad/s³')],
          ] satisfies [string,string][] : []),
        ] satisfies [string,string][] : [['圆形航线放置', object(taskSettings.trajectory).circle_placement === 'centered' ? '优先居中' : '最小平移']] satisfies [string,string][]),
        ['途经点容差（m）', display(object(taskSettings.trajectory).waypoint_m)],
        ['速度模式', taskSettings.unified ? '三维速度跟踪 · 分档' : object(taskSettings.trajectory).variant === 'velocity' ? '参考速度 · 权重 ' + display(object(taskSettings.trajectory).velocity_weight) : '位置对照'],
        ...((object(taskSettings.trajectory).stages ?? []) as Record<string,unknown>[]).map((leg, i): [string,string] =>
          ['航线 ' + 'ABC'[i], (leg.shape==='weave-v1'
            ? '三维随机换向 · 曲率上限 '+display(leg.curvature_max_m_inv)+' m⁻¹ · 转向间距 '+display(leg.turn_span_m)
              +' m · 高度振幅 '+display(leg.height_amplitude_m)+' m · 基准波长 '+display(leg.height_wavelength_m)+' m'
            : leg.shape==='random' ? '历史等高径向曲线 · 弯曲 '+display(leg.bend)+' · 频率 '+display(leg.waves) : display(leg.shape)) + ' · ' + display(leg.span_m) + ' m · ' + (taskSettings.unified ? '动态时长' : display(leg.segment_steps) + ' 步') + ' × ' + display(leg.repeats)]),
      ] satisfies [string,string][] : []),
      ['算法', algo ? algo.toUpperCase() : missing],
      ['策略类型', display(data.policy)],
      ...(data.ppo_training_recipe === 'stable-arrival-undiscounted-v1' ? [
        ['训练方案', '稳定到达 PPO v2'],
        ['策略输入', '目标航向坐标 · 近目标横滚与俯仰反馈调整'],
        ['终局加分折扣', '1.0'],
      ] satisfies [string, string][] : []),
      ['网络隐藏层', layout],
      ...(transfer.length ? transfer : [
        ['Actor 初始化', data.actor_initialization === 'legacy_ppo_actor' ? '迁移固定目标 PPO 策略' : display(data.actor_initialization)],
      ] satisfies [string, string][]),
      ['总训练步数（total_timesteps）', withUnit(data.steps, '步')],
      ['单回合最大步数（max_episode_steps）', withUnit(taskSettings.max_episode_steps ?? data.max_episode_steps, '步')],
      ['单回合仿真时长', withUnit(duration, 's')],
      ['实际控制频率', withUnit(timing.control_hz, 'Hz')],
      ['物理子步长', withUnit(physics.physics_dt_s, 's')],
      ...(algo === 'ppo' ? [['每轮采样（n_steps）', withUnit(settings.n_steps, '步')]] satisfies [string, string][] : []),
      ['批大小（Batch Size）', display(settings.batch_size)],
      ['随机种子', display(data.seed)],
      ['计算设备', display(data.device)],
      ['CPU 线程', display(data.cpu_threads)],
      ['环境实例', display(data.env_count)],
      ['检查点保存间隔', withUnit(data.checkpoint_interval, '步')],
      ...(algo === 'sac' ? [
        ['SAC 回放容量', withUnit(data.buffer_size ?? settings.buffer_size, '条')],
        ['SAC 预热采样方式', display(data.sac_warmup_action_source)],
      ] satisfies [string, string][] : []),
      ...(algorithmFields[algo] ?? []).map((key): [string, string] => [parameterLabels[key], display(settings[key])]),
    ]} />
    <section className="run-subsection">
      <h3>{t("机型与场景")}</h3>
      <Facts compact rows={[
        ['机型', display(vehicle.name ?? vehicle.id)],
        ['机型修订', revisionLabel(revisions.vehicle)],
        ['机型 Schema 版本', display(vehicle.schema_version)],
        ['机型参数来源', display(vehicle.source)],
        ['机型配置哈希', display(data.vehicle_sha256)],
        ['场景', display(scene.name ?? scene.id)],
        ['场景修订', revisionLabel(revisions.scene)],
        ['场景 Schema 版本', display(scene.schema_version)],
        ['场景参数来源', display(scene.source)],
        ['场景初始位置', withUnit(scene.initial_position_m, 'm')],
        ['场景初始姿态', withUnit(scene.initial_rpy_rad, 'rad')],
        ['场景重力', withUnit(scene.gravity_m_s2, 'm/s²')],
        ['场景配置哈希', display(data.scene_sha256)],
      ]} />
    </section>
    {task && <FrozenCourse recent={recent} v2={v2} position={position} scoring={rewardSummaryFrom(data.reward_scoring)} />}
    <section className="run-subsection">
      <h3>{t("配置与契约版本")}</h3>
      <Facts compact rows={[
        ['配置 SHA-256', display(sha256)],
        ['配置格式版本', display(data.format_version)],
        ['环境契约', display(contract.environment_version)],
        ['观测契约', display(contract.observation_contract_version)],
        ['观测维度', display(contract.observation_dimensions)],
        ['动作契约', display(contract.action_contract_version)],
        ['奖励版本', display(contract.reward_version ?? contract.reward_contract_version)],
        ['成功判定版本', display(contract.success_criteria_version)],
      ]} />
    </section>
    <details className="training-advanced"><summary>{t("原始配置 JSON")}</summary><pre className="run-json">{JSON.stringify(data, null, 2)}</pre></details>
  </>
}

export function useFrozenConfiguration(id: string | null) {
  return useApi<Snapshot>(id ? `${runRoot}/${encodeURIComponent(id)}/configuration` : null)
}

export function FrozenConfiguration({ snapshot, recent, inherited }: { inherited: boolean; recent: RecentRewards; snapshot: ReturnType<typeof useFrozenConfiguration> }) {
  const data = snapshot.value?.configuration

  return <section aria-label={t("创建时配置")}>
    {snapshot.error ? <p className="form-feedback error" role="alert">
      {tr(snapshot.error)}<button className="run-link continuation-jump" type="button" onClick={snapshot.reload}>{t("重试")}</button>
    </p> : snapshot.value?.history_available === false ? <p className="section-empty">{t("历史配置不可用。")}</p> :
      data && snapshot.value ? <ConfigurationFacts inherited={inherited} recent={recent} data={data} sha256={snapshot.value.sha256} metadata={snapshot.value.creation_metadata} /> :
      <p className="section-empty">{t("正在读取创建时配置…")}</p>}
  </section>
}

type EpisodeList = { episodes: EpisodeSample[]; next_cursor: number | null }

export function EpisodeHistory({ id }: { id: string }) {
  const [open, setOpen] = useState(false)
  const [cursors, setCursors] = useState<number[]>([])
  const cursor = cursors.at(-1)
  const url = `${runRoot}/${encodeURIComponent(id)}/episodes?limit=12${cursor == null ? '' : `&cursor=${cursor}`}`
  const page = useApi<EpisodeList>(open ? url : null, cursor == null ? 2500 : undefined)

  return <details className="training-advanced organization-settings" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>{t("历史回合采样")}</summary>
    {page.error ? <p className="form-feedback error" role="alert">{tr(page.error)}</p> : page.value ?
      page.value.episodes.length ? <>
        <div className="episode-list">{page.value.episodes.map((sample) =>
          <EpisodeFacts key={`${sample.attempt_id ?? 0}-${sample.episode_index}`} sample={sample} />)}</div>
        <div className="job-actions">
          <button className="action-button" type="button" disabled={!cursors.length} onClick={() => setCursors(cursors.slice(0, -1))}>{t("上一页")}</button>
          <button className="action-button" type="button" disabled={page.value.next_cursor == null} onClick={() => {
            const next = page.value?.next_cursor
            if (next != null) setCursors([...cursors, next])
          }}>{t("下一页")}</button>
        </div>
      </> : <p className="section-empty">{t("暂无回合采样记录。")}</p> :
      <p className="section-empty">{t("正在读取回合记录…")}</p>}
  </details>
}
