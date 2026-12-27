import { useState } from 'react'
import { errorText, sessionToken } from './api.ts'
import { t } from './i18n.ts'
import { checkpointId } from './trainingManagement.ts'
import './modelExport.css'

type Checkpoint = { path: string; step: number; error?: string | null; valid?: boolean }
type Report = {
  passed: boolean; matches: number; samples: number; max_error: number; tolerance: number
  per_rotor_max: number[]; step: number; checkpoint: string; input_size: number
  actor_bytes: number; model_sha256: string; mean_inference_us: number
  sitl: { status: 'passed' | 'failed' | 'unavailable' | 'skipped'; message: string; samples: number; max_error: number | null }
}
const kinds = { development: 'PX4 推理开发包', actor: '仅 Actor 参数与输入输出说明', resume: '完整续训包', config: '实验配置与机型场景' }
const states = { passed: '通过', failed: '未通过', unavailable: '未配置', skipped: '未执行' }

function download(data: Blob, filename: string) {
  const url = URL.createObjectURL(data)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 60000)
}

function Verification({ report }: { report: Report }) {
  const { sitl } = report
  return <section aria-live="polite">
    <strong>{t('本机 C++ 对照')} · {t(states[report.passed ? 'passed' : 'failed'])}</strong>
    <p>{t('实际检查点')} <code>{report.checkpoint}</code> · {report.step.toLocaleString()} {t('步')} · {report.input_size} {t('维')}</p>
    <dl>
      <div><dt>{t('样本通过率')}</dt><dd>{report.matches} / {report.samples} · {(report.matches * 100 / report.samples).toFixed(2)}%</dd></div>
      <div><dt>{t('最大绝对误差 / 容限')}</dt><dd>{report.max_error.toExponential(3)} / {report.tolerance.toExponential()}</dd></div>
      <div><dt>{t('Actor 参数大小')}</dt><dd>{(report.actor_bytes / 1024).toFixed(2)} KiB</dd></div>
      <div><dt>{t('平均单次推理')}</dt><dd>{report.mean_inference_us.toFixed(2)} µs</dd></div>
    </dl>
    <p>{t('四路最大误差')} · {report.per_rotor_max.map(e => e.toExponential(2)).join(' / ')}</p>
    <strong>PX4 SITL · {t(states[sitl.status])}</strong>
    <p>{t(sitl.message)} {sitl.samples > 0 && <>{sitl.samples} {t('组')} · {t('最大误差')} {sitl.max_error?.toExponential(3)}</>}</p>
    <p>SHA-256 <code>{report.model_sha256}</code></p>
    <button type="button" className="action-button" onClick={() => download(
      new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
      'NeuroFlight-verify-' + report.checkpoint + '.json')}>{t('保存对照报告')}</button>
  </section>
}

export function ModelExport({ runId, checkpoints }: { runId: string; checkpoints: Checkpoint[] }) {
  const [open, setOpen] = useState(false)
  const [kind, setKind] = useState<keyof typeof kinds>('development')
  const [selected, setSelected] = useState('')
  const [report, setReport] = useState<Report | null>(null)
  const [pending, setPending] = useState(false)
  const [message, setMessage] = useState('')
  const valid = open ? checkpoints.filter(c => c.valid !== false && !c.error) : []
  const current = selected || checkpointId(valid[0]?.path ?? '')
  const exists = valid.some(c => checkpointId(c.path) === current)

  async function submit(verify: boolean) {
    if (pending) return
    const path = verify ? '/api/models/verify' : '/api/models/export'
    const token = sessionToken(path)
    const checkpoint = verify || kind !== 'config' ? current : null
    if (checkpoint) setSelected(checkpoint) // Do not silently follow later checkpoints.
    setPending(true)
    setMessage('')
    setReport(null)
    try {
      const response = await fetch(path, {
        method: 'POST', redirect: 'error', cache: 'no-store', signal: AbortSignal.timeout(200_000),
        headers: { 'Content-Type': 'application/json', ...(token ? { 'X-NeuroFlight-Session': token } : {}) },
        body: JSON.stringify({ run_id: runId, checkpoint_id: checkpoint, ...(verify ? {} : { kind }) }),
      })
      if (!response.ok) {
        const body = await response.json().catch(() => null)
        throw new Error(body?.detail ?? 'HTTP ' + response.status)
      }
      if (verify) setReport(await response.json())
      else {
        download(await response.blob(), ['NeuroFlight', runId, kind, checkpoint].filter(Boolean).join('-') + '.zip')
        setMessage('已生成导出包，请选择保存位置。')
      }
    } catch (error) {
      setMessage(errorText(error))
    } finally { setPending(false) }
  }

  return <details className="training-advanced model-export" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>{t('导出模型与配置 · PX4 推理验证')}</summary>
    {open && <div className="typed-form">
      <div className="form-columns">
        <label>{t('导出内容')}<select value={kind} disabled={pending} onChange={event => {
          setKind(event.currentTarget.value as keyof typeof kinds)
          setMessage('')
        }}>{Object.entries(kinds).map(([key, label]) => <option key={key} value={key}>{t(label)}</option>)}</select></label>
        <label>{t('选择检查点')}<select value={current} disabled={pending || !valid.length} onChange={event => {
          setSelected(event.currentTarget.value)
          setReport(null)
          setMessage('')
        }}>
          {!exists && <option value={current}>{t('暂无可用检查点')}</option>}
          {valid.map(c => <option key={c.path} value={checkpointId(c.path)}>{c.step.toLocaleString()} {t('步')} · {checkpointId(c.path)}</option>)}
        </select></label>
      </div>
      <p>{kind === 'config' || kind === 'resume'
        ? t('配置及续训包可能包含自定义代码，请在分享前检查。')
        : t('关闭探索，仅供隔离仿真。验证会重新生成真实观测，先在本机对照，再由已配置的 PX4 SITL 回放。')}</p>
      <div className="config-actions">
        <button type="button" className="action-button primary" disabled={pending || (kind !== 'config' && !exists)}
          onClick={() => void submit(false)}>{t('导出 ZIP')}</button>
        <button type="button" className="action-button" disabled={pending || !exists}
          onClick={() => void submit(true)}>{t('核对四路输出')}</button>
      </div>
      {(pending || message) && <p role="status">{pending ? t('正在校验并生成，请稍候…') : t(message)}</p>}
      {report && <Verification report={report} />}
    </div>}
  </details>
}
