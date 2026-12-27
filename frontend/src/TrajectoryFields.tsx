import { t, tr } from './i18n.ts'
import { useRef } from 'react'
import { courseStages } from './trainingTaskV2.ts'
import { gateLabels, gateNames, trackingFields, trackingTerms, routeName, shapeNames, yawNames, type Trajectory } from './trajectory.ts'

export function TrajectoryFields({ route, hz, change }: {
  route: Trajectory; hz?: number; change: (route: Trajectory) => void
}) {
  const { variant: mode, stages: legs, settle_steps: settle } = route
  const g = route.guidance
  const original = useRef(g)
  if (route.motion) {
    const settings = route.motion
    const scales = [['position_scale_m','位置（m）'],['angular_scale_rad_s','转动（rad/s）'],['yaw_scale_deg','航向（°）']] as const
    const weights = route.tracking_rewards
    const gates = weights ? gateNames : gateNames.filter(key=>['rmse_m','peak_m','waypoint_m'].includes(key))
    return <fieldset className="route-fields">
      <legend>{t("随机路径与动态航向 · 23 维")}</legend>
      <p>{settings.yaw_modes.map(m => yawNames[m]).join(' · ')} {t("· 无补偿")}</p>
      <p className="continuation-note">{tr(settings.hold_anchor ? '静止指令使用冻结的悬停策略。' : '全新训练不启用悬停保护。')}{t("各模式占比至少")} {settings.mode_min_fraction*100}{t("%，成功率至少")} {settings.mode_success_floor*100}%。</p>
      {legs.map((leg,i)=><div key={i} className="route-leg">
        <strong>{tr(courseStages[i])} · {tr(routeName(leg.shape))}</strong>
        <output>{leg.span_m * leg.repeats} m · {leg.segment_steps * leg.repeats} {t("步")}</output>
        {leg.shape === 'weave-v1' ? <>
          <p className="continuation-note">{t("曲率上限")} {leg.curvature_max_m_inv} {t("m⁻¹ · 转向间距")} {leg.turn_span_m} {t("m · 升降基准波长")} {leg.height_wavelength_m} m</p>
          <label>{tr(courseStages[i])} {t("高度振幅（m）")}<input name={'route-height-'+i} type="number" required min={0} step="any"
            defaultValue={leg.height_amplitude_m} onChange={e=>change({...route,stages:legs.map((l,j)=>
              i===j ? {...l,height_amplitude_m:e.target.valueAsNumber} : l)})} /></label>
        </> : <p>{t("弯曲幅度")} {leg.bend} {t("· 频率")} {leg.waves}</p>}
      </div>)}
      {legs.some(leg=>leg.shape==='weave-v1') && <p className="continuation-note">{t("每回合随机左右换向。振幅是相对本回合起点的最大高度偏移，设为 0 可做等高对照。")}</p>}
      <h4>{t("途中精度代价尺度")}</h4><div className="form-columns">
        {weights && <p className="continuation-note">{t("位置、航向代价尺度随下方两项 RMSE 门槛同步调整。")}</p>}
        {scales.filter(([key])=>!weights || key==='angular_scale_rad_s').map(([key,label])=><label key={key}>{tr(label)}<input name={'route-'+key} type="number" required min={0.000001} step="any"
          defaultValue={settings[key]} onChange={e=>change({...route,motion:{...settings,[key]:e.target.valueAsNumber}})} /></label>)}
      </div><h4>{tr(weights ? '途中六项验收 · 必须全部通过' : '途中通过条件')}</h4><div className="form-columns">
        {gates.map(key=><label key={key}>{tr(gateLabels[key])}（{key.endsWith('deg') ? '°' : 'm'}）<input name={'route-'+key} type="number" required min={0.000001} max={key.endsWith('deg') ? 180 : 10} step="any"
          defaultValue={route[key]} onChange={e=>change({...route,[key]:e.target.valueAsNumber})} /></label>)}
      </div>
      {weights && <><h4>{t("途中奖励与扣分")}</h4>
        <p className="continuation-note">{t("移动段逐步计算联合加分、长尾和峰值扣分。航点按时结算一次，容差内加分，超过容差扣分。填 0 可关闭对应奖惩，验收门槛仍有效。")}</p>
        {weights.yaw_mse != null && <p className="continuation-note">{t("均方扣分系数表示该项误差等于 RMSE 门槛时每步扣多少分。两项独立累计，超出门槛后继续加重，具体上限见评分预览。")}</p>}
        <div className="form-columns">
          {trackingFields(weights).map(key=><label key={key}>{trackingTerms[key]}{tr(key.endsWith('_mse') ? '系数' : '上限（分）')}<input name={'tracking-'+key} type="number" min={0} max={1} required step="any"
            defaultValue={weights[key]} onChange={e=>change({...route,tracking_rewards:{...weights,[key]:e.target.valueAsNumber}})} /></label>)}
        </div></>}
    </fieldset>
  }
  const editLeg = (index: number, update: Partial<Trajectory['stages'][number]>) =>
    change({ ...route, stages: legs.map((leg, i) => i === index ? { ...leg, ...update } : leg) })
  return <fieldset className="route-fields">
    <legend>{t("连续轨迹 · 三阶段航线")}</legend>
    <div className="form-columns">
      <label>{t("观测与速度代价")}<select name="route-mode" value={mode}
        onChange={e => change({ ...route, variant: e.target.value as typeof mode })}>
        <option value="velocity">{t("22 维 · 跟踪参考速度")}</option>
        <option value="position">{t("19 维 · 位置对照")}</option>
      </select></label>
      <label>{t("起点准备步数")}<input name="route-settle_steps" type="number" min={0} step={1}
        required defaultValue={settle} onChange={e => change({ ...route, settle_steps: e.target.valueAsNumber })} /></label>
    </div>
    {g && <div className="route-compensation">
      <label className="inline-check"><input type="checkbox" name="route-compensate" checked={g.enabled}
        onChange={e=>change({...route, guidance:{...(original.current ?? g),enabled:e.currentTarget.checked}})} />{t("速度补偿")}</label>
      <p className="continuation-note">{t("只移动策略引导点。评分、途经点和终点判定始终使用同时刻的原航线。预填值来自悬停基线校准，适用性需按模型复测。")}</p>
      {g.enabled && <div className="form-columns">
        <label>{t("前向补偿（s）")}<input type="number" step="any" min={0} max={3} required={g.enabled}
          name="route-forward_s" defaultValue={g.forward_s}
          onChange={e=>change({...route, guidance:{...g,forward_s:e.currentTarget.valueAsNumber}})} /></label>
        <label>{t("侧向补偿（s，正值向左）")}<input type="number" step="any" min={-3} max={3} required={g.enabled}
          name="route-lateral_s" defaultValue={g.lateral_s}
          onChange={e=>change({...route, guidance:{...g,lateral_s:e.currentTarget.valueAsNumber}})} /></label>
        <label>{t("引导偏移上限（m）")}<input type="number" step="any" min={0.000001} max={3} required={g.enabled}
          name="route-max_offset_m" defaultValue={g.max_offset_m}
          onChange={e=>change({...route, guidance:{...g,max_offset_m:e.currentTarget.valueAsNumber}})} /></label>
      </div>}
    </div>}
    {legs.some(leg => leg.shape === 'circle') && <label>{t("圆形航线放置")}
      <select name="route-placement" value={route.circle_placement ?? 'nearest'}
        onChange={e => change({...route, circle_placement: e.target.value as Trajectory['circle_placement']})}>
        <option value="centered">{t("优先居中，留出跟踪余量")}</option>
        <option value="nearest">{t("最小平移，靠近采样起点")}</option>
      </select>
    </label>}
    <p className="continuation-note">{t("准备后连续飞行，段间不重置。直线每段交替方向，曲线每圈算一段。剩余回合时间用于终点悬停。")}</p>
    {legs.map((leg, i) => <div key={i} className="route-leg">
      <strong>{t("阶段")} {tr(courseStages[i])}</strong>
      <output>{tr(hz && Number.isFinite(settle + leg.segment_steps * leg.repeats)
        ? '第 ' + (settle + leg.segment_steps * leg.repeats) + ' 步到终点 · ' +
          Number(((settle + leg.segment_steps * leg.repeats) / hz).toFixed(2)) + ' s' : '—')}</output>
      <div className="form-columns">
        <label>{t("路线")}<select name={'route-shape-' + i} value={leg.shape} onChange={e => editLeg(i, { shape: e.target.value as typeof leg.shape })}>
          {Object.entries(shapeNames).map(([key, name]) => <option key={key} value={key}>{tr(name)}</option>)}
        </select></label>
        <label>{t("跨度（m）")}<input name={'route-span-' + i} type="number" step="any" min={0.1} max={5} defaultValue={leg.span_m} onChange={e => editLeg(i, { span_m: e.target.valueAsNumber })} required /></label>
        <label>{t("每段步数")}<input name={'route-steps-' + i} type="number" step={1} min={4} defaultValue={leg.segment_steps}
          onChange={e => editLeg(i, { segment_steps: e.target.valueAsNumber })} required /></label>
        <label>{t("段数")}<input name={'route-repeat-' + i} type="number" step={1} min={1} max={1000} defaultValue={leg.repeats}
          onChange={e => editLeg(i, { repeats: e.target.valueAsNumber })} required /></label>
      </div>
    </div>)}
    <div className="form-columns">
      <label>{t("途中 RMSE 上限（m）")}<input name="route-rmse_m" type="number" step="any" min={0.000001} required defaultValue={route.rmse_m} onChange={e => change({ ...route, rmse_m: e.target.valueAsNumber })} /></label>
      <label>{t("途中峰值上限（m）")}<input name="route-peak_m" type="number" step="any" min={0.000001} required defaultValue={route.peak_m} onChange={e => change({ ...route, peak_m: e.target.valueAsNumber })} /></label>
      <label>{t("途经点容差（m）")}<input name="route-waypoint_m" type="number" step="any" min={0.000001} required defaultValue={route.waypoint_m} onChange={e => change({ ...route, waypoint_m: e.target.valueAsNumber })} /></label>
      {mode === 'velocity' && <label>{t("移动段速度误差权重")}<input name="route-velocity_weight" type="number" step="any" min={0} max={100} required defaultValue={route.velocity_weight} onChange={e => change({ ...route, velocity_weight: e.target.valueAsNumber })} /></label>}
    </div>
    <p className="continuation-note">{t("按时通过所有途经点，途中 RMSE 和峰值均合格，跑满且终点连续达标，才计综合成功。每段途经点容差最多为跨度的 40%。")}</p>
    <p className="continuation-note">{tr(mode === 'velocity' ? '保留原 19 维并追加参考速度。移动时按速度跟踪误差计算速度代价和精度项。' : '对照组沿用 19 维输入与实际速度代价。')}{t("位置代价始终按同步参考点计算。")}</p>
  </fieldset>
}
