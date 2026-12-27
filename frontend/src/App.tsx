import { t, tr } from './i18n.ts'
import { ParticleSky } from './ParticleSky.tsx'
import { Welcome } from './Welcome.tsx'
import { Zoom } from './Zoom.tsx'
import { appearance, subscribeDisplay } from './preferences.ts'
import { useCallback, useSyncExternalStore } from 'react'
import { Settings } from './Settings.tsx'
import { getPreferences, startPage, shortcutFor, useAppearance, type Preferences } from './preferences.ts'
import { savePreferences, type DesktopInfo } from './settingsStore.ts'
import { Component, lazy, Suspense, useEffect, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import type { CameraMode, SceneSettings } from './Scene.tsx'
import { attitudeDegrees } from './telemetry.ts'
import { sceneColors } from './sceneColors.ts'
import type { PolicyFrame, Snapshot, StreamStatus } from './telemetry.ts'
import { usePreview } from './usePreview.ts'
import { errorText, post, useApi } from './api.ts'
import { ConfigEditor } from './ConfigEditor.tsx'
import type { Catalog, PreviewSession, SceneConfig, VehicleConfig } from './configuration.ts'
import { yawNames } from './trajectory.ts'
import { degrees, successFields } from './trainingTaskV2.ts'
import { precisionKeys, precisionTerms } from './trainingScoring.ts'
import { SimulationPicker } from './SimulationPicker.tsx'
import { modelOptions, type PreviewModel, type PreviewOptions } from './previewOptions.ts'
import { TrainingConsole } from './TrainingConsole.tsx'
import { WorkstationHome, type WorkstationStatus } from './WorkstationHome.tsx'

const Developer = lazy(() => import('./Developer.tsx').then(({ Developer }) => ({ default: Developer })))
const Scene = lazy(() => import('./Scene.tsx').then(({ Scene }) => ({ default: Scene })))

type PreviewStatus = StreamStatus | 'paused' | 'stopped' | 'failed'
const pages = [
  ['overview', '工作台', 'layers'],
  ['simulation', '三维仿真', 'view'],
  ['training', '训练中心', 'attitude'],
  ['experiments', '实验管理', 'position'],
  ['evaluation', '模型评估', 'clock'],
  ['developer', '开发工作区', 'code'],
  ['configuration', '参数配置', 'rotor'],
] as const
type Page = typeof pages[number][0] | 'settings'

const statusText: Record<PreviewStatus, string> = {
  connecting: '正在连接',
  live: '实时连接',
  stale: '数据已过期',
  offline: '连接中断',
  paused: '仿真已暂停',
  stopped: '仿真已停止',
  failed: '仿真失败',
}

type IconName = 'brand' | 'code' | 'view' | 'reset' | 'position' | 'attitude' | 'rotor' | 'layers' | 'clock'

const icons: Record<IconName, ReactNode> = {
  code: <path d="m7 7-5 5 5 5m10-10 5 5-5 5m-3-14-4 18"/>,
  brand: <><path d="M3 14 12 9l9 5M6 17l6-3 6 3M12 2v7m-3-4 3-3 3 3" /><circle cx="4" cy="13.5" r="1.6"/><circle cx="20" cy="13.5" r="1.6"/></>,
  view: <><path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Z"/><path d="m4 7.5 8 4.7 8-4.7M12 21v-8.8"/></>,
  reset: <><path d="M3 12a9 9 0 1 1 3 6.7M3 5v7h7"/></>,
  position: <><path d="M12 3v4m0 10v4M3 12h4m10 0h4"/><circle cx="12" cy="12" r="6.3"/><circle cx="12" cy="12" r="1"/></>,
  attitude: <><path d="M3 14c3 0 2.5-7 5.5-7s2 11 5 11S16 9 19 9h2"/></>,
  rotor: <><circle cx="12" cy="12" r="2.5"/><path d="M12 9.5c-2 0-5.7-2.7-5.7-4.8a1.7 1.7 0 0 1 3.3-.6c.8 1.7 1.5 3.5 2.4 5.4Zm2.1 3.8c.8-1.4 4.9-3.2 6.8-2.3a1.7 1.7 0 0 1-1 3.1c-1.8-.1-3.9-.5-5.8-.8Zm-4.2 0c1.1 1.6.7 6.2-1 7.4a1.7 1.7 0 0 1-2.4-2.3c.8-1.5 2.1-3.2 3.4-5.1Z"/></>,
  layers: <><path d="m12 4 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5"/></>,
  clock: <><circle cx="12" cy="12" r="8.5"/><path d="M12 7.5v4.8l3 1.8"/></>,
}

function Icon({ name }: { name: IconName }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{icons[name]}</svg>
}

function format(value: number | undefined, places = 2): string {
  if (value === undefined) return '—'
  const rounded = Number(value.toFixed(places))
  return (Object.is(rounded, -0) ? 0 : rounded).toFixed(places)
}

function PanelTitle({ icon, children }: { icon: IconName; children: ReactNode }) {
  return <h2 className="panel-title"><span className="title-icon"><Icon name={icon} /></span>{tr(children)}</h2>
}

function ModelReadings({ policy, snapshot }: { policy: NonNullable<PreviewSession['policy']>; snapshot: Snapshot }) {
  const data = snapshot.policy!
  const tracking = data.tracking?.total === 0 ? undefined : data.tracking
  const moving = tracking && tracking.phase !== 'hold'
  const [x, y, z] = data.target_position_m
  const [qx, qy] = snapshot.orientation_xyzw
  const tilt = degrees(Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (qx * qx + qy * qy)))))
  const values = {
    position: data.position_error_m, linear_velocity: Math.hypot(...snapshot.linear_velocity_world),
    tilt, yaw: Math.abs(degrees(data.yaw_error_rad)), angular_velocity: Math.hypot(...snapshot.angular_velocity_body),
  }
  return <section className="telemetry-panel policy-readings" aria-label={t("模型实时表现")}>
    <div className="panel-heading">
      <PanelTitle icon="view">{tr(tracking ? '同步跟踪误差' : '目标与误差')}</PanelTitle>
      <span className="reading-unit" title={tr('种子 ' + data.seed)}>{t("第")} {data.episode} {t("回合 ·")} {data.decision_step} / {data.tracking?.horizon ?? policy.max_episode_steps} {t("步")}</span>
    </div>
    {tracking && <div className="route-live" data-testid="tracking-readings">
      <strong>{tr({settle:'起点准备',track:'航线移动',hold:'终点悬停'}[tracking.phase])}</strong>
      {tracking.yaw_mode && <><span>{tr(yawNames[tracking.yaw_mode])}</span>
        <span>{t("本档上限")} {format(tracking.speed_cap_m_s, 3)} m/s</span>
        {!!tracking.space_gates && <span>{t("空间门")} {tracking.crossed_gates} / {tracking.space_gates}</span>}</>}
      <span>{t("途经点")} {tracking.passed} / {tracking.total}</span>
      <span>{t("跟踪误差")} {format(data.position_error_m, 3)} m</span>
      <span>{t("途中 RMSE")} {format(tracking.rmse_m ?? undefined, 3)} m</span>
      <span>{t("参考高度")} {format(z, 3)} m</span>
      <span>{t("实际高度")} {format(snapshot.position_world[2], 3)} m</span>
      <span>{t("参考垂直速度")} {format(tracking.velocity_m_s[2], 3)} m/s</span>
      <span>{t("参考速度")} {format(Math.hypot(...tracking.velocity_m_s))} m/s</span>
      <span>{t("速度误差")} {format(Math.hypot(...tracking.velocity_m_s.map((v,i) => v-snapshot.linear_velocity_world[i])),3)} m/s</span>
    </div>}
    <div className="policy-target">{tr(tracking ? '参考点' : '目标')} ({[x, y, z].map(v => format(v, 3)).join(', ')}) m · {format(degrees(data.target_yaw_rad), 1)}°</div>
    {tracking?.guidance_position_m && policy.trajectory?.guidance?.enabled &&
      <div className="guidance-reading">{t("策略引导点 (")}{tracking.guidance_position_m.map(v=>format(v, 3)).join(', ')}) m
        {tr(tracking.guidance_limited && ' · 偏移已限幅')}<span>{t("按原参考点评分")}</span></div>}
    {moving ? <div className="field-note">{tr(data.end_reason ? '提前终止' : '航线结束后开始判定终点悬停。')}</div> : <><div className="policy-gates">
      <span>{t("指标")}</span><span>{t("当前值")}</span><span>{t("达标阈值")}</span>
      {precisionKeys.map(key => {
        const { label, limit } = precisionTerms[key]
        const value = values[key]
        return <div key={key} className={value <= policy.success[limit] ? 'within' : 'outside'}>
          <span>{tr(label)} <small>{successFields[limit].unit}</small></span>
          <b>{value > 0 && value < 0.0001 ? value.toExponential(2) : Number(value.toPrecision(4))}</b>
          <span>≤ {policy.success[limit]}</span>
        </div>
      })}
    </div>
    <div className="policy-hold"><span>{tr(data.task_success == null ? '连续达标' : data.task_success ? '回合成功' :
      data.end_reason === 'time_limit' ? (tracking ? '综合未通过' : '末段未达标') : '提前终止')}</span>
      <strong>{format(data.hold_s)} / {policy.success.hold_s} s</strong></div>
    <progress value={Math.min(data.hold_s, policy.success.hold_s)} max={policy.success.hold_s} aria-label={t("连续达标时间")} /></>}
  </section>
}

function FrozenResult({ data }: { data: PolicyFrame }) {
  const result = data.result
  const reasons: Record<string, string> = {
    ground_contact: '接地', excessive_tilt: '倾角超限', out_of_bounds: '飞出边界',
  }
  return <div className={'frozen-result ' + (data.task_success ? 'pass' : 'miss')} role="status">
    <strong>{t("冻结测试")}{tr(data.task_success ? '通过' : '未通过')}</strong>
    <span>{data.decision_step} {t("步")}</span>
    {data.end_reason && reasons[data.end_reason] && <b>{reasons[data.end_reason]}</b>}
    {result?.first_peak_breach_step != null && <b>{t("首次峰值超限 · 第")} {result.first_peak_breach_step} {t("步")}</b>}
    {data.tracking?.rmse_m != null && <span>{t("途中 RMSE")} {format(data.tracking.rmse_m, 4)} m</span>}
    {result?.tracking_p95_m != null && <span>P95 {format(result.tracking_p95_m, 4)} m</span>}
    {result?.tracking_peak_m != null && <span>{t("位置峰值")} {format(result.tracking_peak_m, 4)} m</span>}
    {result?.tracking_waypoint_peak_m != null && <span>{t("航点峰值")} {format(result.tracking_waypoint_peak_m, 4)} m</span>}
    {result?.tracking_yaw_rmse_rad != null && <span>{t("航向 RMSE")} {format(degrees(result.tracking_yaw_rmse_rad))}°</span>}
    {result?.tracking_yaw_peak_rad != null && <span>{t("航向峰值")} {format(degrees(result.tracking_yaw_peak_rad))}°</span>}
    {result?.effective_speed_m_s != null && <span>{t("有效速度")} {format(result.effective_speed_m_s, 3)} m/s</span>}
    <span>{t("终帧位置误差")} {format(data.position_error_m, 4)} m</span>
    <span>{t("终帧航向误差")} {format(Math.abs(degrees(data.yaw_error_rad)))}°</span>
    <span>{t("连续达标")} {format(data.hold_s)} s</span>
  </div>
}

function FlightReadings({ snapshot }: { snapshot: Snapshot | null }) {
  const angle = snapshot === null ? undefined : attitudeDegrees(snapshot.orientation_xyzw)
  const speed = snapshot ? Math.hypot(...snapshot.linear_velocity_world) : undefined
  const spread = snapshot ? Math.max(...snapshot.rotor_speeds_rad_s) - Math.min(...snapshot.rotor_speeds_rad_s) : undefined
  const legacyLimit = snapshot?.profile === 'x500' ? 1000 : snapshot?.profile === 'generic' ? 850 : undefined

  return (
    <aside className="readings" aria-label={t("飞行遥测")}>
      <section className="telemetry-panel position-panel">
        <PanelTitle icon="position">{t("世界位置")}</PanelTitle>
        <div className="position-grid">
          {(['X', 'Y', 'Z'] as const).map((axis, i) => (
            <div key={axis} className={`position-cell axis-${axis.toLowerCase()}`}>
              <div className="axis-label"><i />{axis}<span>{tr(['横坐标', '纵坐标', '高度'][i])}</span></div>
              <strong data-testid={`pose-${axis.toLowerCase()}`}>{format(snapshot?.position_world[i], 3)}</strong>
              <span className="reading-unit">{t("米")}</span>
            </div>
          ))}
        </div>
      </section>
      <section className="telemetry-panel attitude-panel">
        <PanelTitle icon="attitude">{t("姿态与速度")}</PanelTitle>
        <dl className="details-grid">
          {['横滚', '俯仰', '偏航'].map((name, i) => (
            <div key={name}><dt>{tr(name)}</dt><dd>{format(angle?.[i], 1)}<small>°</small></dd></div>
          ))}
          <div><dt>{t("线速度")}</dt><dd>{format(speed, 2)}<small>m/s</small></dd></div>
        </dl>
      </section>
      <section className="telemetry-panel rotor-panel">
        <div className="panel-heading">
          <PanelTitle icon="rotor">{t("实际旋翼转速")}</PanelTitle>
          <span className="reading-unit">rad/s</span>
        </div>
        <ul className="rotor-list">
          {[0, 1, 2, 3].map((index) => {
            const reading = snapshot?.rotor_speeds_rad_s[index]
            const physicalLimit = snapshot?.rotor_max_speeds_rad_s?.[index] ?? legacyLimit
            const fraction = reading !== undefined && physicalLimit !== undefined
              ? Math.min(reading / physicalLimit, 1) : 0
            return (
              <li key={index}>
                <span className="rotor-label">{t("旋翼")} {index}</span>
                {physicalLimit !== undefined && <span className="rotor-track" aria-hidden="true"><i style={{ width: `${fraction * 100}%` }} /></span>}
                <strong>{format(reading, 1)}</strong>
              </li>
            )
          })}
        </ul>
        <div className="rotor-spread" title={t("同一时刻最快和最慢旋翼的实际转速之差")}>
          <span>{t("最高与最低转速差")}</span><strong>{format(spread, 3)} rad/s</strong>
        </div>
      </section>
    </aside>
  )
}

function WorkspaceNavigation({ page, compact, toggle, onError }: { onError: (message: string) => void; page: Page; compact: boolean; toggle: () => void }) {
  const service = useApi<WorkstationStatus>('/api/workstation/status', 15000)
  return <aside className="workspace-side">
    <a href="#overview" className="brand" title={t("NeuroFlight 工作台")}>
      <span className="brand-mark"><Icon name="brand" /></span><span className="workspace-nav-text">NeuroFlight</span>
    </a>
    <button type="button" className="workspace-toggle" aria-label={tr(compact ? '展开导航' : '收起导航')}
      aria-expanded={!compact} onClick={toggle}>{compact ? '›' : '‹'}</button>
    <nav aria-label={t("工作台导航")}>
      {pages.map(([key, title, icon]) => <a key={key} href={'#' + key} title={tr(title)}
        aria-current={page === key ? 'page' : undefined}>
        <Icon name={icon} /><span className="workspace-nav-text">{tr(title)}</span>
      </a>)}
    </nav>
    <Zoom draft={page === 'settings'} onError={onError}/>
    <a href="#settings" className="settings-link" title={t("设置")} aria-label={t("设置")} aria-current={page === 'settings' ? 'page' : undefined}>
      <svg viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.8" fill="none" aria-hidden="true">
        <path d="M4 7H9M13 7H20M4 17H12M16 17H20"/><circle cx="11" cy="7" r="2.5"/><circle cx="14" cy="17" r="2.5"/>
      </svg><span className="workspace-nav-text">{t("设置")}</span>
    </a>
    <div className="workspace-service">
      <span className="workspace-indicator" data-active={service.value != null && !service.error}
        title={tr(service.error ? '本机服务连接中断' : service.value ? '本机服务已连接' : '正在连接本机服务')}>
        <span className="workspace-nav-text">{tr(service.error ? '服务连接中断' : service.value ? '本机服务已连接' : '正在连接')}</span>
      </span>
    </div>
  </aside>
}

type PreviewAction = 'start' | 'stop' | 'pause' | 'resume' | 'reset'

function SimulationWorkspace({ configurationOnly = false }: { configurationOnly?: boolean }) {
  const catalog = useApi<{models: PreviewModel[]}>(configurationOnly ? null : '/api/preview/models', 60000)
  const models = catalog.value?.models ?? []
  const training = useApi<WorkstationStatus>(configurationOnly ? null : '/api/workstation/status', 15000)
  const sessions = useApi<PreviewSession>('/api/preview/session', 1000)
  const vehicles = useApi<Catalog<VehicleConfig>>('/api/config/vehicle')
  const scenes = useApi<Catalog<SceneConfig>>('/api/config/scene')
  const [vehicleDraft, setVehicle] = useState<VehicleConfig | null>(null)
  const [sceneDraft, setScene] = useState<SceneConfig | null>(null)
  const [side, setSide] = useState<'readings' | 'config'>('readings')
  const [oldestFirst, setOldestFirst] = useState(() => getPreferences().oldestFirst)
  const [actionPending, setActionPending] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const session = sessions.value
  const stopped = session?.status === 'stopped' || session?.status === 'failed'
  const { latest, snapshot, status: streamStatus } = usePreview(!stopped && !configurationOnly, session?.session_id)
  const policy = session?.policy
  const picked = policy ?? session?.last_policy
  const trainingCheckpoint = training.value?.run?.id === policy?.run_id ? training.value?.run?.checkpoint : null
  const frozen = picked?.fixed_seed != null
  const status: PreviewStatus = session && session.status !== 'running' && !sessions.error ? session.status : streamStatus
  const visible = stopped || (session && snapshot?.session_id !== session.session_id) ? null : snapshot
  const vehicle = vehicleDraft ?? session?.vehicle ?? vehicles.value?.default ?? null
  const scene = sceneDraft ?? session?.scene ?? scenes.value?.default ?? null
  const [settings, setSettings] = useState<SceneSettings>(() => ({ ...getPreferences(), revision: 0 }))

  function setCamera(mode: CameraMode) {
    setSettings((current) => ({ ...current, camera: mode, revision: current.revision + 1 }))
  }

  function toggleOverlay(kind: 'worldAxes' | 'bodyAxes' | 'guidance') {
    setSettings((current) => ({ ...current, [kind]: !current[kind] }))
  }

  const aircraftName = session?.vehicle?.name ?? (visible?.profile === 'x500' ? 'X500' : visible?.profile === 'generic' ? '通用四旋翼' : visible?.profile)

  async function sendAction(action: PreviewAction, config?: { vehicle: VehicleConfig; scene: SceneConfig } | PreviewOptions) {
    if (!session) throw new Error('等待仿真会话状态。')
    setActionPending(true)
    setActionError(null)
    try {
      const updated = await post<PreviewSession>(`/api/preview/${action}`, { revision: session.revision, ...config })
      sessions.update(updated)
      sessions.reload()
      if (config && 'vehicle' in config) {
        setVehicle(null)
        setScene(null)
      }
    } catch (failure) {
      sessions.reload()
      throw failure
    } finally {
      setActionPending(false)
    }
  }

  function control(action: PreviewAction) {
    void sendAction(action).catch((error) => setActionError(errorText(error)))
  }

  function switchSource(options: PreviewOptions) {
    void sendAction(stopped ? 'start' : 'reset', options).then(() => {
      setSide('readings')
      catalog.reload()
    }).catch(error => setActionError(errorText(error)))
  }

  async function apply() {
    if (vehicle === null || scene === null) return
    await sendAction(stopped ? 'start' : 'reset', { vehicle, scene: { ...scene, motion: 'hover' } })
  }

  const editable = session !== null && sessions.error === null
  const finished = !!session?.finished || (frozen && visible?.policy?.task_success != null)
  const isRunning = !finished && session?.status === 'running'
  const isPaused = finished || session?.status === 'paused'

  const editor = <ConfigEditor
    session={session} vehicle={vehicle} scene={scene}
    vehicleCatalog={vehicles.value} sceneCatalog={scenes.value} busy={actionPending || !editable}
    setVehicle={setVehicle} setScene={setScene} apply={apply}
    reloadCatalog={(kind) => kind === 'vehicle' ? vehicles.reload() : scenes.reload()}
  />

  if (configurationOnly) return <main className="workbench configuration-workspace">
    <div className="page-heading"><h1>{t("参数配置")}</h1><a href="#simulation" className="action-button">{t("打开仿真")}</a></div>
    {(vehicles.error || scenes.error || sessions.error) && <p className="form-feedback error" role="alert">
      {vehicles.error ?? scenes.error ?? sessions.error}
    </p>}
    {editor}
  </main>

  return (
      <main className="workbench">
        <div className="page-heading">
          <h1>{t("四旋翼仿真")}</h1>
          <div className="simulation-heading-tools">
          <div className={`stream-status ${status}`} data-testid="stream-status" data-state={status} role="status"><i /><span>{tr(finished ? '测试已结束' : statusText[status])}</span></div>
          <div className="aircraft-label"><Icon name="layers" /><span>{t("当前机型")}</span><strong>{tr(aircraftName ?? '等待数据')}</strong></div>
          </div>
        </div>

        <div className="simulation-controls" role="group" aria-label={t("仿真控制")}>
          <div className="operation-tabs" role="group" aria-label={t("仿真来源")}>
            <button type="button" aria-pressed={session?.source === 'trajectory' || session?.source === 'best'}
              disabled={!editable || actionPending || !models.length}
              onClick={() => {
                if (picked && stopped) control('start')
                else if (!picked) switchSource(modelOptions(models[0], 'C'))
              }}>{t("轨迹跟踪")}</button>
            <button type="button" aria-pressed={session?.source === 'trim'} disabled={!editable || actionPending}
              onClick={() => { if (session?.source !== 'trim' || stopped) switchSource({ source: 'trim' }) }}>{t("配平仿真")}</button>
          </div>
          <span className="controls-space" />
          {stopped && <button className="action-button primary" type="button" disabled={!editable || actionPending} onClick={() => control('start')}>{tr(frozen ? '原样重跑' : '启动仿真')}</button>}
          {isRunning && <button className="action-button primary" type="button" disabled={!editable || actionPending} onClick={() => control('pause')}>{t("暂停仿真")}</button>}
          {isPaused && !finished && <button className="action-button primary" type="button" disabled={!editable || actionPending} onClick={() => control('resume')}>{t("继续仿真")}</button>}
          {!stopped && <button className="action-button" type="button" disabled={!(isRunning || isPaused) || !editable || actionPending} onClick={() => control('reset')}>{tr(frozen ? '原样重跑' : '重置仿真')}</button>}
          <button className="action-button" type="button" disabled={!(isRunning || isPaused) || !editable || actionPending} onClick={() => control('stop')}>{t("停止仿真")}</button>
          {actionPending && <span className="control-progress" role="status">{t("正在执行…")}</span>}
        </div>
        {picked && <SimulationPicker key={session?.session_id ?? 'stopped'} policy={picked} models={oldestFirst ? [...models].reverse() : models}
          oldestFirst={oldestFirst} toggleSort={() => {
            void savePreferences({ oldestFirst: !oldestFirst }).catch(e => setActionError(errorText(e)))
            setOldestFirst(!oldestFirst)
          }}
          busy={!editable || actionPending} stopped={stopped} finished={finished} currentSeed={visible?.policy?.seed}
          change={switchSource} onError={setActionError} />}
        {catalog.error && <p className="form-feedback warning" role="alert">{tr(catalog.error)}
          <button className="action-button" onClick={catalog.reload}>{t("重试")}</button></p>}
        {frozen && visible?.policy?.task_success != null && <FrozenResult data={visible.policy} />}
        {policy && <section className="policy-strip">
          <div><strong>{t("当前推理 ·")} {policy.step.toLocaleString('zh-CN')} {t("步")}</strong>
            <span>{t("已关闭探索 ·")} {tr(finished ? '测试结束' : isPaused ? '推理已暂停' : isRunning ? '实时推理' : '推理已停止')}</span>
            {trainingCheckpoint && <span>{t("训练最新已保存")} <b>{trainingCheckpoint.step.toLocaleString('zh-CN')} {t("步")}</b></span>}
          </div>
          {policy.trajectory && visible?.policy?.tracking?.total !== 0 && <div>
            <b>{t("途中 RMSE ≤")} {policy.trajectory.rmse_m} m</b><b>{t("峰值 ≤")} {policy.trajectory.peak_m} m</b>
            {(policy.trajectory.tracking_rewards || policy.trajectory.version === 'unified-actor-v1') && <><b>P95 ≤ {policy.trajectory.p95_m} {t("m · 航点 ≤")} {policy.trajectory.waypoint_m} m</b>
              <b>{t("航向 RMSE ≤")} {policy.trajectory.yaw_rmse_deg}{t("° · 峰值 ≤")} {policy.trajectory.yaw_peak_deg}°</b></>}</div>}
          <details><summary>{t("模型来源")}</summary>
            {policy.trajectory && <p>{t("航线评估配置 SHA-256 ·")} {policy.evaluation_task_sha256}</p>}
            {policy.preset && <p>{t("测试场景 ·")} {policy.preset} {t("· 课程")} {policy.stage}</p>}
            <code>{policy.run_id} / {policy.checkpoint}</code>
            {policy.reference_transfer && <>
              <p>{t("Actor 初始化来源 ·")} {policy.reference_transfer.source_run} / {policy.reference_transfer.checkpoint_id}</p>
              <p>{t("来源模型 SHA-256 ·")} {policy.reference_transfer.source_model_sha256}</p>
            </>}
            {trainingCheckpoint && <p>{t("训练已保存 ·")} {training.value?.run?.id} / {trainingCheckpoint.path}</p>}
            {policy.reference_lookahead_s != null && <p>{t("位置前视")} {policy.reference_lookahead_s.toFixed(2)} s
              {tr(policy.yaw_lookahead_s != null && ` · 航向前视 ${policy.yaw_lookahead_s.toFixed(2)} s`)}</p>}
            <p>{t("独立评估仅在同一实验的完整 A、B、C 面板中选择，先比较最弱阶段成功数，再比较总成功数。不同任务不混排。")}</p>
            <p>{t("模型 SHA-256 ·")} {policy.model_sha256}</p>
            <p>{t("配置 SHA-256 ·")} {policy.config_sha256}</p>
            {visible?.policy && <p>{t("当前回合种子 ·")} {visible.policy.seed}</p>}
          </details>
        </section>}
        {session?.notice && <p className="form-feedback neutral">{session.notice}</p>}
        {(actionError || sessions.error || session?.message) && <p className="form-feedback error" role="alert">{actionError ?? sessions.error ?? session?.message}</p>}

        <div className="workbench-grid">
          <section className="viewport-panel" aria-labelledby="viewport-title">
            <div className="viewport-header">
              <h2 id="viewport-title" className="panel-title"><span className="title-icon"><Icon name="view" /></span>{t("三维视图")}</h2>
              <button className="reset-button" onClick={() => setCamera('perspective')} title={t("重置相机视角")} type="button"><Icon name="reset" /><span>{t("重置视角")}</span></button>
            </div>
            <div className="viewport">
              <Suspense fallback={<div className="scene-error" role="status">正在加载三维视图</div>}>
                <Scene latest={latest} settings={settings} />
              </Suspense>
              <div className="camera-tabs" role="group" aria-label={t("相机视角")}>
                <button type="button" onClick={() => setCamera('perspective')} aria-pressed={settings.camera === 'perspective'}>{t("透视")}</button>
                <button type="button" onClick={() => setCamera('top')} aria-pressed={settings.camera === 'top'}>{t("俯视")}</button>
                <button type="button" onClick={() => setCamera('follow')} aria-pressed={settings.camera === 'follow'}>{t("跟随")}</button>
              </div>
              <div className="scene-legend" style={{'--scene-nose': sceneColors.nose, '--scene-gate': sceneColors.gate} as CSSProperties}><span>{t("机头")}</span>{visible?.policy && settings.guidance && <>
                <span>{tr(visible.policy.tracking?.total ? '参考航线' : '目标与航向')}</span><span>{t("实际轨迹")}</span>
                {policy?.trajectory?.guidance?.enabled && <span>{t("引导点")}</span>}
                {!!visible.policy.tracking?.gate_planes?.length && <span className="gate-legend">{t("空间门")}</span>}
              </>}</div>
              {visible === null && (
                <div className="viewport-message" role="status">
                  <span className="title-icon"><Icon name="view" /></span>
                  <strong>{tr(status === 'stopped' ? '仿真已停止' : status === 'failed' ? '仿真失败' : status === 'offline' ? '等待重新连接' : '等待仿真快照')}</strong>
                </div>
              )}
              {status === 'stale' && <div className="stale-notice" role="status">{t("正在显示最后接收的状态")}</div>}
              <div className="axis-controls" role="group" aria-label={t("三维图层")}>
                <button aria-pressed={settings.worldAxes} type="button" onClick={() => toggleOverlay('worldAxes')}>{t("世界坐标轴")}</button>
                <button aria-pressed={settings.bodyAxes} type="button" onClick={() => toggleOverlay('bodyAxes')}>{t("机体坐标轴")}</button>
                {visible?.policy && <button aria-pressed={settings.guidance} type="button" onClick={() => toggleOverlay('guidance')}>{t("目标与轨迹")}</button>}
              </div>
            </div>
            <div className="viewport-footer">
              <span className="coordinate-label">{t("Z 轴向上 · 大格 1 m")}</span>
              <span className="camera-help mouse-help">{t("左键旋转")} <i /> {t("右键平移")} <i /> {t("滚轮缩放")}</span>
              <span className="camera-help touch-help">{t("单指旋转")} <i /> {t("双指平移和缩放")}</span>
            </div>
            {visible?.policy && policy && <ModelReadings snapshot={visible} policy={policy} />}
          </section>
          <aside className="sim-sidebar" aria-label={t("仿真遥测与配置")}>
            <div className="operation-tabs" role="group" aria-label={t("仿真侧栏")}>
              <button type="button" aria-pressed={side === 'readings'} onClick={() => setSide('readings')}>{t("飞行遥测")}</button>
              <button type="button" aria-pressed={side === 'config'} onClick={() => setSide('config')}>{t("参数设置")}</button>
            </div>
            <div hidden={side !== 'readings'}>
              <FlightReadings snapshot={visible} />
            </div>
            <div hidden={side !== 'config'}>
              {editor}
              {(vehicles.error || scenes.error) && <p className="form-feedback error" role="alert">{vehicles.error ?? scenes.error}</p>}
            </div>
          </aside>
        </div>

        <footer className="session-bar" aria-label={t("仿真状态")}>
          <div><Icon name="clock" /><span>{t("仿真时间")}</span><strong>{format(visible?.sim_time_s, 3)}{tr(visible ? ' 秒' : '')}</strong></div>
          <div><span>{t("仿真步号")}</span><strong data-testid="sim-tick">{visible?.tick ?? '—'}</strong></div>
          <div><span>{t("接地状态")}</span><strong>{tr(visible ? visible.ground_contact ? '接地' : '未接地' : '—')}</strong></div>
          {visible?.policy && <div><span>{t("回合种子")}</span><strong>{visible.policy.seed}</strong></div>}
          <span className="source-note">{t("数据来源")} <strong>PyBullet DIRECT</strong></span>
        </footer>
      </main>
  )
}

class PageBoundary extends Component<{children: ReactNode}, {failed: boolean}> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() {
    return this.state.failed ? <div className="boot-note" role="alert">
      {t("此页面加载失败，后台训练独立运行。")}<button className="action-button" onClick={() => this.setState({ failed: false })}>{t("重新加载页面")}</button>
    </div> : this.props.children
  }
}

declare global { interface Window { neuroFlightDirty?: () => boolean } }
const dirty = () => !!document.querySelector('[data-unsaved="true"]')
function currentPage(): Page {
  return startPage(location.hash.split('/')[0], getPreferences())
}

export function App({info, warning}: {info: DesktopInfo | null; warning: string}) {
  const [page, setPage] = useState(currentPage)
  const display = useSyncExternalStore(subscribeDisplay, appearance)
  const [showWelcome, setWelcome] = useState(() => !getPreferences().nickname || getPreferences().welcome)
  const closeWelcome = useCallback(() => setWelcome(false), [])
  const [developerOpened, setDeveloperOpened] = useState(page === 'developer')
  const [compact, setCompact] = useState(getPreferences().compact)
  const [message, setMessage] = useState(warning)
  async function save(patch: Partial<Preferences>) {
    await savePreferences(patch)
    setCompact(getPreferences().compact)
  }
  function toggle() {
    void save({compact: !compact}).catch(e => setMessage(errorText(e)))
  }
  useEffect(() => {
    window.neuroFlightDirty = dirty
    const exit = (e: BeforeUnloadEvent) => {
      if (dirty()) { e.preventDefault(); e.returnValue = true }
    }
    const navigate = () => {
      const next = currentPage()
      if (next === page) return
      if (document.querySelector('.workspace-content > :not(.dev-host) [data-unsaved="true"],.workspace-content > [data-unsaved="true"]') && !window.confirm(t('有未保存的草稿，仍要离开此页面吗？'))) {
        history.replaceState(null, '', '#' + page)
        return
      }
      if (next === 'developer') setDeveloperOpened(true)
      setPage(next)
      window.scrollTo(0, 0)
    }
    if (page !== 'settings' && page !== getPreferences().lastPage) {
      void savePreferences({lastPage: page}).catch(e => setMessage(errorText(e)))
    }
    const keyboard = (e: KeyboardEvent) => {
      if (e.repeat || e.isComposing || document.querySelector('dialog[open]') ||
          (e.target instanceof HTMLElement && e.target.closest('input,textarea,select,[contenteditable]'))) return
      const key = shortcutFor(e)
      const name = Object.entries(getPreferences().shortcuts).find(([,v]) => v === key)?.[0]
      if (!name) return
      e.preventDefault()
      if (name === 'sidebar') toggle()
      else location.hash = name
    }
    const scheme = window.matchMedia('(prefers-color-scheme:dark)')
    const refresh = () => useAppearance({ ...appearance() })
    window.addEventListener('hashchange', navigate)
    window.addEventListener('beforeunload', exit)
    window.addEventListener('keydown', keyboard)
    scheme.addEventListener('change', refresh)
    window.addEventListener('languagechange',refresh)
    return () => {
      window.removeEventListener('hashchange', navigate)
      window.removeEventListener('beforeunload', exit)
      window.removeEventListener('keydown', keyboard)
      scheme.removeEventListener('change', refresh)
      window.removeEventListener('languagechange',refresh)
      delete window.neuroFlightDirty
    }
  }, [page, compact])
  return <div className="app-shell workspace-shell" data-compact={compact} data-welcoming={showWelcome}>
    {display.particles && display.quality !== 'economy' && <ParticleSky />}
    {showWelcome && <Welcome done={closeWelcome} />}
    <WorkspaceNavigation page={page} compact={compact} toggle={toggle} onError={setMessage} />
    <div className="workspace-content">
      {message && <p role="alert" className="form-feedback warning">{tr(message)}
        <button className="action-button" onClick={() => location.reload()}>{t("重试")}</button></p>}
      {developerOpened && <div hidden={page !== 'developer'} className="dev-host">
        <PageBoundary><Suspense fallback={<p className="boot-note">正在加载开发工作区…</p>}><Developer /></Suspense></PageBoundary>
      </div>}
      <PageBoundary key={page}>
        {page === 'developer' ? null : page === 'settings' ? <Settings info={info} save={save} /> :
          page === 'overview' ? <WorkstationHome /> :
          page === 'simulation' || page === 'configuration' ? <SimulationWorkspace configurationOnly={page === 'configuration'} /> :
          <TrainingConsole key={page} view={page} />}
      </PageBoundary>
    </div>
  </div>
}
