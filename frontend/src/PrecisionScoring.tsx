import { t, tr } from './i18n.ts'
import { precisionFieldKeys, precisionFields, precisionKeys, precisionTerms, precisionThresholdLabel, scoreValue } from './trainingScoring.ts'
import type { RecentRewards, TermValues } from './trainingScoring.ts'
import { successFields, type Precision, type SuccessV2 } from './trainingTaskV2.ts'

const points = (value: number) => value.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

export function PrecisionSnapshot({ profile, success, recent }: {
  profile: Precision; success: SuccessV2; recent: RecentRewards
}) {
  const largest = recent && Math.max(...Object.values(recent.terms).map(Math.abs))
  return <section className="precision-snapshot">
    <header><h4>{t("五项精度代价")}</h4><span>{t("每个正常控制步计入")}</span></header>
    {recent && <div className="precision-totals">
      <span>{t("近")} {recent.count} {t("回合平均回报")} <b>{points(recent.reward)}</b></span>
      <span>{t("精度扣分")} <b className="precision-loss">{points(recent.total)}</b></span>
      <span>{t("早到加分")} <b>{points(recent.early)}</b></span>
      <span>{t("悬停加分")} <b>{points(recent.hover)}</b></span>
    </div>}
    <table aria-label={t("冻结精度参数与实际回报贡献")}>
      <thead><tr><th>{t("精度项")}</th><th>{precisionThresholdLabel}</th>{precisionFieldKeys.map(field => <th key={field}>{precisionFields[field]}</th>)}<th>{t("平均扣分")}</th></tr></thead>
      <tbody>{precisionKeys.map(key => {
        const term = precisionTerms[key]
        return <tr key={key}>
          <th scope="row">{tr(term.label)}</th>
          <td data-label={precisionThresholdLabel}>{scoreValue(success[term.limit], successFields[term.limit].unit)}</td>
          {precisionFieldKeys.map(field => <td key={field} data-label={precisionFields[field]}>{scoreValue(profile[field][key], '')}</td>)}
          <td className="precision-loss" data-label="平均扣分">{recent ? <>
            <span className="precision-bar"><i style={{ width: (largest ? Math.abs(recent.terms[key]) / largest * 100 : 0) + '%' }} /></span>
            {points(recent.terms[key])}
          </> : '—'}</td>
        </tr>
      })}</tbody>
    </table>
    <p>{tr(recent ? '平均扣分取自已结束训练回合，单位为分/回合。' : '暂无完整的回合扣分记录。')}{t("代价先参与指数计算，不能直接当作扣分。相同误差下，倍数越小，惩罚越强。")}</p>
  </section>
}

export function SuccessInput({ field, defaults, precision, onChange }: {
  field: Exclude<keyof SuccessV2, 'hold_s'>
  defaults: SuccessV2
  precision?: boolean
  onChange?: (value: number) => void
}) {
  const spec = successFields[field]
  return <input name={`success-${field}`} type="number" min={precision ? Number.MIN_VALUE : 0}
    aria-label={`${spec.label}（${spec.unit}）`} step="any" required defaultValue={defaults[field]}
    max={field === 'tilt_deg' ? 75 : field === 'yaw_error_deg' ? 180 : undefined}
    onChange={event => onChange?.(event.currentTarget.valueAsNumber)} />
}

export function PrecisionEditor({ profile, success, update, onPositionChange, atLimit }: {
  profile: Precision; success: SuccessV2; update: (next: Precision) => void
  onPositionChange: (value: number) => void; atLimit?: TermValues
}) {
  return <div className="precision-editor">
    <div className="precision-columns" aria-hidden="true">
      <span>{t("指标 / 单位")}</span><span>{precisionThresholdLabel}</span>
      {precisionFieldKeys.map(field => <span key={field}>{precisionFields[field]}</span>)}
      <span>{t("阈值处代价")}</span>
    </div>
    {precisionKeys.map(key => {
      const term = precisionTerms[key]
      const spec = successFields[term.limit]
      return <div className="precision-input-row" key={key} role="group" aria-label={tr(term.label)}>
        <strong title={tr(spec.label)}>{tr(term.label)} <small>{tr(spec.unit)}</small></strong>
        <label><span>{precisionThresholdLabel}</span>
          <SuccessInput field={term.limit} defaults={success} precision
            onChange={term.limit === 'position_m' ? onPositionChange : undefined} />
        </label>
        {precisionFieldKeys.map(field => <label key={field}>
          <span>{precisionFields[field]}</span>
          <input type="number" name={field+'-'+key} required min={field === 'cost_caps' ? 0 : Number.MIN_VALUE}
            max={1000000} step="any" aria-label={term.label + precisionFields[field]} defaultValue={profile[field][key]}
            onChange={event => update({ ...profile, [field]: { ...profile[field], [key]: event.currentTarget.valueAsNumber } })} />
        </label>)}
        <output aria-label={tr(term.label + '阈值处代价')}><span>{t("阈值处代价")} </span>
          {atLimit ? Number(atLimit[key].toPrecision(5)) : '—'}
        </output>
      </div>
    })}
    <p>{t("阈值处代价按单项误差等于达标阈值计算。灵敏度倍数越小，相同误差的代价越大。代价上限设为 0 只关闭该项惩罚，仍需达标。")}</p>
  </div>
}

export function BonusMode({ profile, update }: { profile: Precision; update: (next: Precision) => void }) {
  return <div className="bonus-mode">
    <label>{t("早到分与悬停分结算")}
      <select name="bonus_mode" value={profile.bonus_mode ?? 'strict'} onChange={e =>
        update({ ...profile, bonus_mode: e.currentTarget.value as Precision['bonus_mode'] })}>
        <option value="strict">{t("严格成功后结算")}</option>
        <option value="segments">{t("跑满后按达标片段结算")}</option>
      </select>
    </label>
    <p className="continuation-note">{tr(profile.bonus_mode === 'segments'
      ? '跑满后按首次稳定时间发早到分，累计所有满足保持时长的片段。末段失稳仍算任务失败。'
      : '仅在任务成功后加分。早到分看首次稳定时间，悬停分只看末段。')}{t("提前终止不加分。")}</p>
  </div>
}
