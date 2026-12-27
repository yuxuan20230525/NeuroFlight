import { t, tr } from './i18n.ts'
import { useApi } from './api.ts'
import type { ReviewedModel } from './configuration.ts'
import { CourseTimeline } from './CourseTimeline.tsx'

export type WorkstationStatus = {
  run: {
    id: string
    name: string | null
    status: string
    step: number
    target_steps: number | null
    steps_per_second: number | null
    eta_s: number | null
    cpu_percent: number | null
    rss_bytes: number | null
    checkpoint: { path: string; step: number } | null
  } | null
  storage: { free_bytes: number; total_bytes: number }
}

export function formatEta(seconds: number | null) {
  if (seconds == null || !Number.isFinite(seconds)) return '等待采样'
  const minutes = Math.max(1, Math.ceil(seconds / 60))
  const days = Math.floor(minutes / 1440)
  const hours = Math.floor(minutes % 1440 / 60)
  return (days ? days + ' 天 ' : '') + (hours ? hours + ' 小时 ' : '') + minutes % 60 + ' 分'
}

const count = (n: number | null) => n?.toLocaleString('zh-CN') ?? '—'
const gib = (bytes: number) => (bytes / 2 ** 30).toFixed(1) + ' GiB'

export function WorkstationHome() {
  const status = useApi<WorkstationStatus>('/api/workstation/status', 8000)
  const review = useApi<{model: ReviewedModel | null}>('/api/preview/best', 60000)
  const run = status.value?.run
  const best = review.value?.model
  const target = run?.target_steps
  return <main className="workbench overview-workspace">
    <div className="page-heading"><h1>{t("工作台")}</h1><div className="settings-actions">
      <a className="action-button" href="#training">{tr(run && ['paused','stopped','interrupted'].includes(run.status) ? '查看与恢复训练' : '打开训练中心')}</a>
      <a className="action-button primary" href="#training/new">{t("新建训练")}</a></div></div>
    <section className="overview-run" aria-label={t("当前训练")}>
      <div className="overview-run-title"><span>{t("当前训练")}</span><span className="workspace-indicator" data-active={!!run}>
        {tr(run ? run.status === 'running' ? '训练中' : '状态切换中' : status.value ? '空闲' : '正在连接')}
      </span></div>
      <h2>{run?.name ?? (run ? '当前实验' : status.value ? '暂无运行中的实验' : '正在加载训练状态')}</h2>
      {run && <>
        <div className="overview-progress"><strong>{count(run.step)}</strong><span> / {count(run.target_steps)} {t("步")}</span></div>
        {target != null && target > 0 && <progress aria-label={t("训练进度")} value={Math.min(run.step, target)} max={target} />}
        <dl className="overview-facts">
          <div><dt>{t("预计剩余")}</dt><dd>{formatEta(run.eta_s)}</dd></div>
          <div><dt>{t("训练速度")}</dt><dd>{run.steps_per_second?.toFixed(0) ?? '—'} {t("步/s")}</dd></div>
          <div><dt>{t("最近检查点")}</dt><dd>{count(run.checkpoint?.step ?? null)} {t("步")}</dd></div>
        </dl>
      </>}
      {status.error && <p className="form-feedback warning" role="alert">{tr(status.error)}</p>}
    </section>
    <div className="overview-columns">
      <section className="overview-panel">
        <header><h2>{t("模型评估")}</h2><a href="#evaluation">{t("查看评估 →")}</a></header>
        <p>{tr(best ? '独立悬停评估 · 关闭探索' : review.error ?? '暂无完整的独立评估结果')}</p>
        {best && <><strong className="overview-number">{count(best.step)} {t("步")}</strong>
          <dl className="overview-facts">{Object.entries(best.successes).map(([stage,n]) =>
            <div key={stage}><dt>{stage} {t("阶段")}</dt><dd>{n}/{best.episodes}</dd></div>)}</dl></>}
      </section>
      <section className="overview-panel">
        <header><h2>{t("系统资源")}</h2><a href="#simulation">{t("打开仿真 →")}</a></header>
        <dl className="overview-facts">
          <div><dt>{t("训练 CPU")}</dt><dd>{run?.cpu_percent == null ? '—' : run.cpu_percent.toFixed(0) + '%'}</dd></div>
          <div><dt>{t("训练内存")}</dt><dd>{run?.rss_bytes == null ? '—' : (run.rss_bytes / 2 ** 20).toFixed(0) + ' MiB'}</dd></div>
          <div><dt>{t("数据盘空闲")}</dt><dd>{status.value ? gib(status.value.storage.free_bytes) : '—'}</dd></div>
        </dl>
      </section>
    </div>
    {run && <CourseTimeline key={run.id} runId={run.id} active />}
  </main>
}
