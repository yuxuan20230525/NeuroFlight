import { t, tr } from './i18n.ts'
import { useMemo, useState, type FormEvent } from 'react'
import { useApi } from './api.ts'
import { MetricChart, type ChartMarker, type Point } from './MetricChart.tsx'
import { chartSeries, episodeCharts, resourceCharts, type ChartKey, type Episode, type ResourceSample } from './trainingMetrics.ts'
import type { GoalTaskV2 } from './trainingTaskV2.ts'
import { scoreValue } from './trainingScoring.ts'

const groups: Record<string, ChartKey[]> = {
  训练表现: ['returns', 'length', 'success', 'route', 'tracking_pass', 'early_bonus', 'hover_bonus'],
  位置精度: ['position', 'tracking', 'path95', 'tracking_peak', 'along', 'lateral', 'height', 'tracking_speed',
    'waypointPeak', 'tracking_position', 'precision'],
  航向精度: ['motionYaw', 'motionYawPeak', 'tracking_yaw', 'yaw_success', 'yaw_precision', 'fixed', 'tangent', 'independent'],
  控制稳定性: ['position_hold', 'linear_hold', 'tilt_hold', 'angular', 'arrival',
    'stable_arrival', 'tail_hover', 'steady', 'terminal', 'saturation'],
  系统资源: ['cpu', 'rss', 'speed', 'disk'],
}

const charts = { ...episodeCharts, ...resourceCharts }
type Scope = 'recent' | 'all' | 'custom'
type History = { points: Point[]; markers: ChartMarker[]; scanned: number }

function movingAverage(points: Point[], limit: number): Point[] {
  if (limit <= 1) return points
  let window: number[] = []
  let sum = 0
  let segment: string | undefined
  return points.map(point => {
    if (point.segment !== segment) {
      window = []
      sum = 0
      segment = point.segment
    }
    window.push(point.y)
    sum += point.y
    if (window.length > limit) sum -= window.shift()!
    return { ...point, y: sum / window.length }
  })
}

function supported(key: ChartKey, v2?: GoalTaskV2 | null, goal?: boolean) {
  const route = v2?.trajectory
  const strict = Boolean(route?.tracking_rewards || v2?.unified)
  if (['fixed', 'tangent', 'independent'].includes(key)) return Boolean(v2?.unified)
  if (['motionYawPeak', 'waypointPeak', 'tracking_pass', 'tracking_yaw'].includes(key)) return strict
  if (['motionYaw', 'path95'].includes(key)) return Boolean(route?.motion)
  if (['along', 'lateral', 'height'].includes(key)) return route?.stages.some(
    leg => leg.shape === 'line' || leg.shape === 'random' || leg.shape === 'weave-v1')
  if (['tracking', 'tracking_peak', 'tracking_speed', 'route', 'tracking_position', 'terminal', 'saturation'].includes(key)) return Boolean(route)
  if (['stable_arrival', 'tail_hover', 'early_bonus', 'hover_bonus'].includes(key)) return Boolean(v2?.scoring)
  if (['yaw_success', 'yaw_precision', 'angular', 'position_hold', 'linear_hold', 'tilt_hold'].includes(key)) return Boolean(v2)
  if (key === 'arrival' && v2?.scoring) return false
  return v2 || goal || !['success', 'precision', 'arrival', 'steady'].includes(key)
}

function stepLabelFor(history: boolean) {
  return history ? '距首个资源样本（秒）' : '距近期首个资源样本（秒）'
}

function chartReference(key: ChartKey, route?: GoalTaskV2['trajectory'], ceiling?: number) {
  switch (key) {
    case 'returns': return ceiling
    case 'tracking': return route?.rmse_m
    case 'path95': return route?.p95_m
    case 'tracking_peak': return route?.peak_m
    case 'waypointPeak': return route?.waypoint_m
    case 'motionYaw': return route?.yaw_rmse_deg
    case 'motionYawPeak': return route?.yaw_peak_deg
    default: return undefined
  }
}

export function TrainingCharts({ runId, active, episodes, resources, v2, goal, ceiling, resumeMarkers }: {
  runId: string; active: boolean; episodes: Episode[]; resources?: ResourceSample[]
  v2?: GoalTaskV2 | null; goal: boolean; ceiling?: number; resumeMarkers: ChartMarker[]
}) {
  const [group, setGroup] = useState('训练表现')
  const [metric, setMetric] = useState<ChartKey>('returns')
  const [scope, setScope] = useState<Scope>('recent')
  const [window, setWindow] = useState(0)
  const [range, setRange] = useState<[number, number] | null>(null)
  const [showReference, setShowReference] = useState<boolean | null>(null)
  const options = groups[group].filter(key => supported(key, v2, goal))
  const chart = options.includes(metric) ? metric : options[0] ?? 'returns'
  const spec = charts[chart]
  const clock = chart === 'cpu' || chart === 'rss'
  const readHistory = scope === 'all' || (scope === 'custom' ? range != null : chart === 'disk' || chart === 'speed')
  const boundEpisodes = useMemo(() =>
    episodes.filter(episode => resumeMarkers.every(marker =>
      marker.segment == null || Number(marker.segment) <= Number(episode.segment) || episode.step <= marker.x)),
    [episodes, resumeMarkers])
  const effective = chart === 'tracking_position' && !(v2?.trajectory?.tracking_rewards || v2?.unified) ? 'tracking_pass' : chart
  const params = new URLSearchParams({ metric: effective, average: String(window) })
  if (scope === 'custom' && range) {
    params.set('start', String(range[0]))
    params.set('end', String(range[1]))
  }
  const historical = useApi<History>(readHistory ? '/api/training/runs/' + encodeURIComponent(runId) + '/curve?' + params : null,
    active ? 60000 : undefined)
  const recent = useMemo(() => movingAverage(chartSeries(effective, boundEpisodes, resources), window),
    [effective, boundEpisodes, resources, window])
  const recentMarkers = useMemo(() => {
    const markers = [...resumeMarkers]
    let previous = ''
    for (const episode of boundEpisodes) {
      if (!episode.course_stage || episode.speed_level == null) continue
      const label = `${episode.course_stage} 阶段 · 第 ${episode.speed_level + 1} 档`
      if (label !== previous) markers.push({ x: episode.start_step ?? episode.step, label })
      previous = label
    }
    return markers.sort((a, b) => a.x - b.x)
  }, [boundEpisodes, resumeMarkers])
  const reference = chartReference(chart, v2?.trajectory, ceiling)
  const displayReference = showReference ?? chart !== 'returns'
  const saved = historical.value?.points ?? []
  const series = readHistory ? scope === 'recent' ? saved.slice(-150) : saved : recent
  const markers = clock ? [] : readHistory ? historical.value?.markers ?? [] : recentMarkers
  const selectedMarkers = markers.filter(mark => !series.length || mark.x >= series[0].x)
  const xTitle = clock ? stepLabelFor(readHistory) : '累计训练步数'
  const successChart = spec.unit === '%' && chart !== 'cpu'
  function applyRange(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    setRange([Number(form.get('from')), Number(form.get('to'))].sort((a, b) => a-b) as [number, number])
  }
  return <section className="training-charts" aria-label={t("训练曲线")}>
    <div className="chart-heading"><h3>{t("训练曲线")}</h3>
      <span>{tr(group === '系统资源' ? '资源采样' : '训练回合 · 带探索')}</span></div>
    <div className="operation-tabs chart-groups" role="group" aria-label={t("指标分组")}>
      {Object.keys(groups).filter(name => groups[name].some(key => supported(key, v2, goal))).map(name =>
        <button type="button" key={name} aria-pressed={name === group} onClick={() => { setGroup(name); setRange(null); setShowReference(null) }}>{tr(name)}</button>)}
    </div>
    <div className="chart-controls">
      <label>{t("指标")}<select value={chart} onChange={event => { setMetric(event.target.value as ChartKey); setRange(null); setShowReference(null) }}>
        {options.map(key => <option key={key} value={key}>{charts[key].label}</option>)}
      </select></label>
      <label>{t("数据")}<select value={window} onChange={event => setWindow(Number(event.target.value))}>
        <option value={0}>{t("原始")}</option><option value={20}>{t("最近 20 个点滑动平均")}</option>
      </select></label>
      <label>{t("区间")}<select value={scope} onChange={event => { setScope(event.target.value as Scope); setRange(null) }}>
        <option value="recent">{t("近期")}</option><option value="all">{t("全部")}</option><option value="custom">{t("自定义")}</option>
      </select></label>
    </div>
    {scope === 'custom' && <form className="chart-controls chart-range" onSubmit={applyRange}>
      <label>{t("起点（")}{tr(clock ? '秒' : '步')}）<input type="number" name="from" min={0} required defaultValue={0} /></label>
      <label>{t("终点（")}{tr(clock ? '秒' : '步')}）<input type="number" name="to" min={0} required /></label>
      <button className="action-button" type="submit">{t("应用范围")}</button>
    </form>}
    {reference != null && <label className="chart-reference">
      <input type="checkbox" checked={displayReference} onChange={event => setShowReference(event.currentTarget.checked)} />
      {tr(chart === 'returns' ? '理论回报上限' : '验收门槛')} · {tr(scoreValue(reference, chart === 'returns' ? '分' : spec.unit))}
    </label>}
    {historical.error && <p className="form-feedback error" role="alert">{tr(historical.error)}
      <button type="button" className="run-link" onClick={historical.reload}>{t("重试")}</button></p>}
    {readHistory && !historical.value && !historical.error ? <p className="empty-chart">{t("正在读取历史曲线…")}</p>
      : <MetricChart label={tr(spec.label)} series={series} unit={spec.unit} markers={markers}
        reference={displayReference ? reference : undefined} yDomain={successChart ? [0, 100] : undefined}
        xDomain={scope === 'custom' && range ? range : undefined} dots={chart === 'stable_arrival'} />}
    <div className="chart-axis-label">{xTitle}{spec.unit && ' · ' + spec.unit}
      {tr(historical.value && historical.value.scanned > series.length
        ? ` · ${historical.value.scanned.toLocaleString('zh-CN')} 个采样点，保留区间峰谷` : '')}</div>
    {selectedMarkers.length > 0 && !clock && <details className="chart-events">
      <summary>{t("课程与恢复标记")}</summary>
      <ul>{selectedMarkers.map((mark, index) =>
        <li key={mark.x + ':' + index}>{mark.x.toLocaleString('zh-CN')} {t("步 ·")} {tr(mark.label)}</li>)}</ul>
    </details>}
  </section>
}
