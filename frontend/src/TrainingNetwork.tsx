import { t, tr } from './i18n.ts'
import { useState } from 'react'
import { sessionToken, useApi } from './api.ts'
import { networkSizes, type Network, type TaskPreset } from './trainingPresets.ts'
import './trainingNetwork.css'

export function HookSelector({ inherited = false }: {inherited?: boolean}) {
  const endpoint = '/api/desktop/training-hooks'
  const hooks = useApi<{ id: string; name: string }[]>(sessionToken(endpoint) ? endpoint : null)
  const [selected, setSelected] = useState('')
  if (!sessionToken(endpoint)) return null
  return <fieldset className="task-basics">
    <legend>{t("自定义奖励和指标")}</legend>
    <label>{t("训练扩展")}<select value={selected} name="hook_id" onChange={e => setSelected(e.target.value)}>
      <option value="">{tr(inherited ? '继承来源代码快照' : '使用内置奖励和指标')}</option>
      {hooks.value?.map(hook => <option key={hook.id} value={hook.id}>{hook.name}</option>)}
    </select></label>
    <p className="continuation-note">{t("从开发工作区的 hooks 目录选择。自定义奖励替换单步训练分数，验收与课程标准保持不变。")}
      <button type="button" className="run-link" onClick={() => { setSelected(''); hooks.reload() }}>{t("刷新扩展")}</button>
    </p>
    {hooks.error && <p className="form-feedback warning">{tr(hooks.error)}</p>}
    {selected && <label className="inline-check" key={selected}><input type="checkbox" required />
      {t("我信任此项目。启动时将执行选中目录的 Python 代码，恢复时使用同一份冻结快照。")}</label>}
  </fieldset>
}

type Props = {
  preset: TaskPreset; network: Network; inputs: number; update: (value: Network) => void
  limits: { layers: number[]; width: number[] }
}

export function TrainingNetwork({ preset, network, inputs, update, limits }: Props) {
  const { net_arch: widths, hyperparameters: hyper } = network
  const { actor, critic } = networkSizes(preset, network, inputs)
  function widthsTo(net_arch: number[]) {
    update({ net_arch, hyperparameters: hyper })
  }
  function field(name: keyof typeof hyper, label: string, min: number, max: number, step: number | 'any' = 1) {
    return <label>{tr(label)}<input type="number" name={name} required min={min} max={max} step={step}
      value={Number.isFinite(hyper[name]) ? hyper[name] : ''}
      onChange={e => update({ net_arch: widths, hyperparameters: { ...hyper, [name]: e.target.valueAsNumber } })} /></label>
  }
  return <>
    <p>{t("新实验使用随机权重。要接着训练已有模型，请在训练中心选择「使用已有参数继续训练」。")}</p>
    <fieldset className="task-basics">
      <legend>{t("隐藏层与神经元")}</legend>
      <div className="network-chain">
        <span>{t("输入")} <b>{inputs}</b></span>
        {widths.map((width, index) => <span key={index}>→ <b>{Number.isInteger(width) ? width : '—'}</b></span>)}
        <span>{t("→ 输出")} <b>4</b></span>
      </div>
      <p>{t("可训练参数 · Actor")} {Number.isFinite(actor) ? actor.toLocaleString() : '—'} · Critic {Number.isFinite(critic) ? critic.toLocaleString() : '—'}</p>
      <div className="form-columns">
        {widths.map((width, index) => <label key={index}>{t("隐藏层")} {index + 1}
          <input name={'width-' + index} type="number" required min={limits.width[0]} max={limits.width[1]} step={1}
            value={Number.isFinite(width) ? width : ''}
            onChange={e => widthsTo(widths.map((current, i) => index === i ? e.target.valueAsNumber : current))} />
        </label>)}
      </div>
      <div className="job-actions">
        <button type="button" className="action-button" disabled={widths.length >= limits.layers[1]}
          onClick={() => widthsTo([...widths, widths[widths.length - 1]])}>{t("添加隐藏层")}</button>
        <button type="button" className="action-button" disabled={widths.length <= limits.layers[0]}
          onClick={() => widthsTo(widths.slice(0, -1))}>{t("移除末层")}</button>
        <button type="button" className="run-link" onClick={() => update(preset)}>{t("恢复本版本默认值")}</button>
      </div>
    </fieldset>
    <fieldset className="task-basics">
      <legend>{t("PPO 学习参数")}</legend>
      <div className="form-columns">
        {tr(field('learning_rate', '学习率', 1e-9, 1, 'any'))}
        {tr(field('n_steps', '每轮采样步数（n_steps）', 2, 65536))}
        {tr(field('batch_size', '批大小（Batch Size）', 2, 4096))}
        {tr(field('n_epochs', '每轮更新次数（Epochs）', 1, 64))}
      </div>
      <p className="continuation-note">{t("批大小须整除每轮采样步数。总训练步数和检查点间隔须为每轮采样步数的整数倍。")}</p>
    </fieldset>
    <HookSelector />
  </>
}
