import { t, tr } from './i18n.ts'
import { useState } from 'react'
import { errorText, get, post, postText } from './api.ts'
import type {
  Catalog, Config, ConfigKind, PreviewSession, RevisionRef,
  RotorConfig, SavedConfig, SceneConfig, VehicleConfig,
} from './configuration.ts'
import { revisionOption } from './configuration.ts'
import type { Vec3 } from './telemetry.ts'

type ConfigEditorProps = {
  session: PreviewSession | null
  vehicle: VehicleConfig | null
  scene: SceneConfig | null
  vehicleCatalog: Catalog<VehicleConfig> | null
  sceneCatalog: Catalog<SceneConfig> | null
  busy: boolean
  setVehicle: (config: VehicleConfig | null) => void
  setScene: (config: SceneConfig | null) => void
  apply: () => Promise<void>
  reloadCatalog: (kind: ConfigKind) => void
}

function Numeric({ value, onChange, step = 'any' }: { value: number; onChange: (value: number) => void; step?: number | 'any' }) {
  return <input type="number" value={Number.isNaN(value) ? '' : value} step={step} onChange={(event) => onChange(event.target.valueAsNumber)} />
}

function Vector({ labels, value, onChange }: { labels: string[]; value: Vec3; onChange: (value: Vec3) => void }) {
  return <div className="vector-fields">{labels.map((label, index) => (
    <label key={label}>{tr(label)}<Numeric value={value[index]} onChange={(entry) => {
      const updated: Vec3 = [...value]
      updated[index] = entry
      onChange(updated)
    }} /></label>
  ))}</div>
}

function VehicleFields({ value, change }: { value: VehicleConfig; change: (value: VehicleConfig) => void }) {
  const [rotor, setRotor] = useState(0)
  const selected = value.rotors[rotor]
  function edit(fields: Partial<VehicleConfig>) {
    change({ ...value, source: modifiedSource(value.source), ...fields })
  }
  function updateRotor(field: Partial<RotorConfig>) {
    const rotors: VehicleConfig['rotors'] = [...value.rotors]
    rotors[rotor] = { ...selected, ...field }
    edit({ rotors })
  }
  return (
    <div className="typed-form config-fields">
      <label>{t("机型名称")}<input type="text" value={value.name} onChange={(event) => edit({ name: event.target.value })} /></label>
      <label>{t("来源")}<input type="text" value={value.source} onChange={(event) => change({ ...value, source: event.target.value })} /></label>
      <label>{t("整机质量（kg）")}<Numeric value={value.mass_kg} onChange={(mass_kg) => edit({ mass_kg })} /></label>
      <fieldset><legend>{t("重心坐标（m）")}</legend><Vector labels={['X', 'Y', 'Z']} value={value.center_of_mass_m} onChange={(center_of_mass_m) => edit({ center_of_mass_m })} /></fieldset>
      <details className="training-advanced">
        <summary>{t("旋翼参数")}</summary>
        <label>{t("旋翼编号")}<select value={rotor} onChange={(event) => setRotor(Number(event.target.value))}>
          {value.rotors.map((item, index) => <option key={index} value={index}>{index} · {tr(item.name)}</option>)}
        </select></label>
        <div className="form-columns">
          <label>{t("转速上限（rad/s）")}<Numeric value={selected.max_speed_rad_s} onChange={(max_speed_rad_s) => updateRotor({ max_speed_rad_s })} /></label>
          <label>{t("旋转方向")}<select value={selected.spin} onChange={(event) => updateRotor({ spin: event.target.value as RotorConfig['spin'] })}><option value="cw">{t("顺时针")}</option><option value="ccw">{t("逆时针")}</option></select></label>
          <label>{t("加速时间（s）")}<Numeric value={selected.time_constant_up_s} onChange={(time_constant_up_s) => updateRotor({ time_constant_up_s })} /></label>
          <label>{t("减速时间（s）")}<Numeric value={selected.time_constant_down_s} onChange={(time_constant_down_s) => updateRotor({ time_constant_down_s })} /></label>
        </div>
        <fieldset><legend>{t("安装坐标（m）")}</legend><Vector labels={['X', 'Y', 'Z']} value={selected.position_m} onChange={(position_m) => updateRotor({ position_m })} /></fieldset>
      </details>
    </div>
  )
}

function SceneFields({ value, change }: { value: SceneConfig; change: (value: SceneConfig) => void }) {
  function edit(fields: Partial<SceneConfig>) {
    change({ ...value, source: modifiedSource(value.source), ...fields })
  }
  return (
    <div className="typed-form config-fields">
      <label>{t("场景名称")}<input type="text" value={value.name} onChange={(event) => edit({ name: event.target.value })} /></label>
      <label>{t("来源")}<input type="text" value={value.source} onChange={(event) => change({ ...value, source: event.target.value })} /></label>
      <label>{t("重力（m/s²）")}<Numeric value={value.gravity_m_s2} onChange={(gravity_m_s2) => edit({ gravity_m_s2 })} /></label>
      <fieldset><legend>{t("初始位置（m）")}</legend><Vector labels={['X', 'Y', 'Z']} value={value.initial_position_m} onChange={(initial_position_m) => edit({ initial_position_m })} /></fieldset>
      <fieldset><legend>{t("初始姿态（rad）")}</legend><Vector labels={['横滚', '俯仰', '偏航']} value={value.initial_rpy_rad} onChange={(initial_rpy_rad) => edit({ initial_rpy_rad })} /></fieldset>
    </div>
  )
}

function modifiedSource(source: string): string {
  return source.startsWith('builtin:') ? `derived:${source}` : source
}

function sameValue(left: Config | null | undefined, right: Config | null | undefined) {
  if (left === right) return true
  if (left == null || right == null) return false
  const keysInOrder = (_key: string, value: unknown) => {
    if (value === null || Array.isArray(value) || typeof value !== 'object') return value
    return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)))
  }
  return JSON.stringify(left, keysInOrder) === JSON.stringify(right, keysInOrder)
}

export function ConfigEditor(props: ConfigEditorProps) {
  const [unsaved, setUnsaved] = useState({ vehicle: false, scene: false })
  const [kind, selectKind] = useState<ConfigKind>('vehicle')
  const [yaml, setYaml] = useState('')
  const [yamlFileName, setYamlFileName] = useState('')
  const [selected, setSelected] = useState<{ vehicle: RevisionRef | null; scene: RevisionRef | null }>({ vehicle: null, scene: null })
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState<{ type: 'neutral' | 'error'; text: string } | null>(null)
  const draft = kind === 'vehicle' ? props.vehicle : props.scene
  const catalog = kind === 'vehicle' ? props.vehicleCatalog : props.sceneCatalog
  const active = kind === 'vehicle' ? props.session?.vehicle : props.session?.scene
  const changed = !sameValue(props.vehicle, props.session?.vehicle) || !sameValue(props.scene, props.session?.scene)
  const disabled = props.busy || busy

  function setDraft(config: Config) {
    if (config.type === 'vehicle') props.setVehicle(config)
    else props.setScene(config)
  }

  function setRevision(value: RevisionRef | null) {
    setSelected((previous) => ({ ...previous, [kind]: value }))
  }

  async function perform(task: () => Promise<void>) {
    setBusy(true)
    setFeedback(null)
    try {
      await task()
    } catch (failure) {
      setFeedback({ type: 'error', text: errorText(failure) })
    } finally {
      setBusy(false)
    }
  }

  function switchKind(value: ConfigKind) {
    selectKind(value)
    setYaml('')
    setYamlFileName('')
    setFeedback(null)
  }

  function readYamlFile(file: File) {
    void perform(async () => {
      if (file.size > 32 * 1024) throw new Error('YAML 文件不得超过 32 KiB。')
      setYaml(await file.text())
      setYamlFileName(file.name)
    })
  }

  function loadOption(value: string) {
    if (!value) return
    if (value.startsWith('builtin:')) {
      const config = catalog?.builtins[value.slice(8)]
      if (config) {
        setDraft(config)
        setRevision(null)
        setFeedback(null)
      }
      return
    }
    void perform(async () => {
      const [id, revision] = JSON.parse(value) as [string, number]
      const file = await get<SavedConfig>(`/api/config/${kind}/${encodeURIComponent(id)}/${revision}`)
      setDraft(file.config)
      setRevision({ id: file.id, revision: file.revision })
      setFeedback({ type: 'neutral', text: `已载入修订 ${file.revision}，等待应用。` })
    })
  }

  function save(newEntry: boolean) {
    if (!draft) return
    void perform(async () => {
      const saved = await post<SavedConfig>(`/api/config/${kind}/save`, {
        config: draft,
        ...(newEntry || !selected[kind] ? {} : { id: selected[kind]?.id }),
      })
      setDraft(saved.config)
      setUnsaved(last => ({ ...last, [kind]: false }))
      setRevision({ id: saved.id, revision: saved.revision })
      props.reloadCatalog(kind)
      setFeedback({ type: 'neutral', text: `已保存修订 ${saved.revision}。` })
    })
  }

  function importYaml() {
    void perform(async () => {
      const parsed = await post<{ config: Config }>(`/api/config/${kind}/validate`, { yaml })
      setDraft(parsed.config)
      setUnsaved(last => ({ ...last, [kind]: true }))
      setRevision(null)
      setFeedback({ type: 'neutral', text: 'YAML 已通过校验并载入草稿。' })
    })
  }

  function exportYaml() {
    if (!draft) return
    void perform(async () => {
      const content = await postText(`/api/config/${kind}/export`, { config: draft })
      setYaml(content)
      setYamlFileName('')
      const blob = URL.createObjectURL(new Blob([content], { type: 'application/yaml;charset=utf-8' }))
      const link = document.createElement('a')
      link.href = blob
      link.download = `${kind === 'vehicle' ? '机型' : '场景'}.yaml`
      link.click()
      setTimeout(() => URL.revokeObjectURL(blob), 0)
    })
  }

  return (
    <section data-unsaved={unsaved.vehicle || unsaved.scene} onInput={() => setUnsaved(last => ({ ...last, [kind]: true }))} className="operation-panel config-editor" aria-label={t("仿真配置")}>
      <div className="operation-header"><h2>{t("仿真配置")}</h2><span className="config-state">{tr(changed ? '草稿待应用' : '配置已应用')}</span></div>
      <div className="operation-tabs" role="group" aria-label={t("配置类型")}>
        <button type="button" aria-pressed={kind === 'vehicle'} disabled={disabled} onClick={() => switchKind('vehicle')}>{t("机型")}</button>
        <button type="button" aria-pressed={kind === 'scene'} disabled={disabled} onClick={() => switchKind('scene')}>{t("场景")}</button>
      </div>
      {props.session?.policy && <p className="continuation-note">{t("模型使用实验的冻结配置。应用草稿将切换到配平仿真，不会更改模型或训练任务。")}</p>}
      <div className="active-config">{t("当前应用")} <strong>{active?.name ?? '—'}</strong></div>
      {catalog && <label className="catalog-select">{t("载入预设或修订")}
        <select disabled={disabled} value={selected[kind] ? revisionOption(selected[kind]!) : ''} onChange={(event) => loadOption(event.target.value)}>
          <option value="">{t("选择配置…")}</option>
          <optgroup label={t("内置预设")}>{Object.entries(catalog.builtins).map(([id, config]) => <option key={id} value={`builtin:${id}`}>{tr(config.name)}</option>)}</optgroup>
          {catalog.revisions.length > 0 && <optgroup label={t("已保存的修订")}>{catalog.revisions.map((item) => <option key={revisionOption(item)} value={revisionOption(item)}>{tr(item.name)} {t("· 修订")} {item.revision}</option>)}</optgroup>}
        </select>
      </label>}
      {draft ? (
        <fieldset className="editor-fields" disabled={disabled}>
          {draft.type === 'vehicle' ? <VehicleFields value={draft} change={props.setVehicle} /> : <SceneFields value={draft} change={props.setScene} />}
        </fieldset>
      ) : <div className="section-empty">{t("正在读取配置…")}</div>}
      <div className="config-actions">
        <button className="action-button primary" type="button" disabled={disabled || !changed || !props.vehicle || !props.scene} onClick={() => void perform(async () => {
          await props.apply()
          setFeedback({ type: 'neutral', text: '已应用机型和场景配置。' })
        })}>{tr(props.session?.status === 'stopped' || props.session?.status === 'failed' ? '应用并启动' : '应用并重置')}</button>
        <button className="action-button" type="button" disabled={disabled || !draft} onClick={() => save(false)}>{tr(selected[kind] ? '保存新修订' : '保存配置')}</button>
        {selected[kind] && <button className="action-button" type="button" disabled={disabled || !draft} onClick={() => save(true)}>{t("另存为新配置")}</button>}
        <button className="action-button quiet" type="button" disabled={disabled || !changed || !active} onClick={() => {
          if (kind === 'vehicle') props.setVehicle(null)
          else props.setScene(null)
          setRevision(null)
          setFeedback(null)
        }}>{t("恢复当前配置")}</button>
      </div>
      <details className="training-advanced yaml-editor">
        <summary>{t("YAML 导入与导出")}</summary>
        <label>{t("YAML 内容")}<textarea rows={7} value={yaml} disabled={disabled} onChange={(event) => setYaml(event.target.value)} /></label>
        <div className="yaml-file-picker">
          <label>
            <input className="visually-hidden" type="file" aria-describedby="yaml-file-status" disabled={disabled} accept=".yaml,.yml" onChange={(event) => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (file) readYamlFile(file)
            }} />
            <span className="action-button">{t("选择 YAML 文件")}</span>
          </label>
          <span id="yaml-file-status" aria-live="polite">{tr(yamlFileName || '未选择文件')}</span>
        </div>
        <div className="config-actions">
          <button className="action-button" type="button" disabled={disabled || yaml.trim() === ''} onClick={importYaml}>{t("校验并导入")}</button>
          <button className="action-button" type="button" disabled={disabled || !draft} onClick={exportYaml}>{t("导出草稿")}</button>
        </div>
      </details>
      {feedback && <p className={`form-feedback ${feedback.type}`} role={feedback.type === 'error' ? 'alert' : 'status'}>{tr(feedback.text)}</p>}
    </section>
  )
}
