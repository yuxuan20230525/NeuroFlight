import { t, tr } from './i18n.ts'
import { useLayoutEffect } from 'react'
import { cleanName, stepZoom } from './preferences.ts'
import { useEffect, useState, type ReactNode } from 'react'
import { errorText } from './api.ts'
import {
  choiceFields, defaults, destinations, getPreferences, numberFields, shortcutError, shortcutFor,
  shortcutNames, useAppearance, validNumber, type Preferences, type Shortcut,
} from './preferences.ts'
import { desktopAction, type DesktopInfo, type Action } from './settingsStore.ts'

type Props = {
  info: DesktopInfo | null
  save: (changes: Partial<Preferences>) => Promise<void>
}

type Row = [label: string, description: string, control: ReactNode]
type Section = [name: string, rows: Row[]]

export function Settings({ info, save }: Props) {
  const [draft, setDraft] = useState<Preferences>(() => ({ ...getPreferences() }))
  const [section, setSection] = useState('通用')
  const [query, setQuery] = useState('')
  const [update, setUpdate] = useState('')
  const [feedback, setFeedback] = useState<{ message: string, error: boolean } | null>(null)
  const [busy, setBusy] = useState(false)
  const desktop = info?.desktop === true
  const dirty = JSON.stringify(draft) !== JSON.stringify(getPreferences())
  const invalidTraining = (Object.keys(numberFields) as (keyof typeof numberFields)[]).some(key => !validNumber(key, draft[key]))
  const problem = (!cleanName(draft.nickname) && getPreferences().nickname ? '请填写昵称。' : '') || shortcutError(draft.shortcuts) || (invalidTraining ? '请检查训练默认值，保存间隔须为 256 的正整数倍。' : '')

  useLayoutEffect(() => { useAppearance(draft) }, [draft])
  useEffect(() => {
    const zoom = (event: Event) => setDraft(value => ({...value, zoom: stepZoom(value.zoom, (event as CustomEvent).detail)}))
    window.addEventListener('nf-zoom', zoom)
    return () => {
      window.removeEventListener('nf-zoom', zoom)
      useAppearance(getPreferences())
    }
  }, [])
  function exportSettings() {
    const data = JSON.stringify({ version: 1, preferences: getPreferences() }, null, 2)
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([data], {type:'application/json'}))
    a.download = 'NeuroFlight-settings.json'
    a.click()
    setTimeout(()=> URL.revokeObjectURL(a.href), 30000)
  }

  function change<K extends keyof Preferences>(key: K, value: Preferences[K]) {
    setFeedback(null)
    setDraft(current => ({ ...current, [key]: value }))
  }

  async function perform(action: Action | 'save') {
    if (busy) return
    if (action === 'install-update' && !window.confirm('安装 ' + update + '？请先保存工作，训练进行期间会延后安装。')) return
    setBusy(true)
    setFeedback(null)
    try {
      if (action === 'save') {
        await save({...draft,nickname:cleanName(draft.nickname)})
        setDraft({...getPreferences()})
        setFeedback({ message: desktop ? '设置已保存。' : '已保存到此浏览器。', error: false })
      } else {
        const result = await desktopAction(action)
        if (action === 'check-update') setUpdate(result.update ?? '')
        setFeedback({ message: result.message, error: false })
      }
    } catch (err) {
      setFeedback({ message: errorText(err), error: true })
    } finally {
      setBusy(false)
    }
  }

  function button(action: Action, label: string, disabled = false) {
    return <button type="button" className="action-button" disabled={!desktop || busy || disabled}
      title={tr(desktop ? undefined : '此功能在桌面版可用')} onClick={() => void perform(action)}>{t(label)}</button>
  }

  type Flag = { [K in keyof Preferences]: Preferences[K] extends boolean ? K : never }[keyof Preferences]
  function toggle(key: Flag, name: string, description: string, needsDesktop = false): Row {
    return [name, description, <input type="checkbox" role="switch" aria-label={t(name)} checked={draft[key]}
      disabled={needsDesktop && !desktop} onChange={e => change(key, e.target.checked)} />]
  }

  function select<K extends keyof typeof choiceFields>(key: K, name: string, description: string,
    labels: Record<string, string> = {}, needsDesktop = false): Row {
    const options = choiceFields[key] as readonly (string | number)[]
    return [name, description, <select aria-label={t(name)} value={draft[key]} disabled={needsDesktop && !desktop}
      onChange={e => change(key, options[e.target.selectedIndex] as Preferences[K])}>
      {options.map(value => <option key={value} value={value}>{tr(labels[value] ? t(labels[value]) : value)}</option>)}
    </select>]
  }

  function numeric(key: keyof typeof numberFields, name: string, description: string): Row {
    const field = numberFields[key]
    return [name, description, <input type="number" aria-label={t(name)} aria-invalid={!validNumber(key, draft[key])}
      required {...field} value={Number.isNaN(draft[key]) ? '' : draft[key]} onChange={e => change(key, e.target.valueAsNumber)} />]
  }

  const repository = info?.repository
  const shortcutRows = (Object.keys(shortcutNames) as Shortcut[]).map((key): Row => [
    shortcutNames[key], '', <input type="text" readOnly value={draft.shortcuts[key]} aria-label={t(shortcutNames[key]) + t('快捷键')}
      onKeyDown={e => {
        if (e.key === 'Tab' || e.key === 'Escape') return
        e.preventDefault()
        const keyCombo = shortcutFor(e)
        if (keyCombo) change('shortcuts', { ...draft.shortcuts, [key]: keyCombo })
      }} />,
  ])
  const sections: Section[] = [
    ['通用', [
      ['本机昵称', '用于启动时的问候。', <input type="text" aria-label={t('本机昵称')} value={draft.nickname} maxLength={32} onChange={e => change('nickname',e.target.value)}/>],
      select('language', '界面语言', '仅切换界面文字，实验数据和源代码保持原文。', {'zh-CN':'简体中文',en:'English',system:'跟随系统'}),
      toggle('welcome','启动问候','启动时显示本机昵称，点击「进入工作台」或按回车继续。'),
      ...(draft.welcome ? [toggle('autoEnterOptIn','自动进入工作台','默认等待手动进入。开启后，问候显示约两秒就会自动关闭。')] : []),
      toggle('particles','粒子光效','欢迎页和各工作页面的蓝色粒子持续移动并响应鼠标。低功耗或减少动态效果时关闭。'),
      select('startup', '启动页面', '打开软件时优先显示的页面。', { ...destinations, last: '上次访问的页面' }),
      toggle('compact', '收起侧栏', '仅显示工作台导航图标。'),
      toggle('rememberWindow', '记住窗口大小', '下次启动时恢复窗口尺寸。', true),
      toggle('autostart', '登录后启动', '登录系统后自动打开软件，训练仍需手动启动。', true),
      ['关闭窗口', '退出工作台并释放专属仿真，后台训练继续运行。', null],
    ]],
    ['外观与字体', [
      select('theme', '主题', '立即预览，保存后生效。', { light: '浅色', dark: '深色', system: '跟随系统' }),
      select('accent', '强调色', '用于选中项、按钮和关键数据。', { violet: '紫色', indigo: '靛色', blue: '蓝色', rose: '玫红' }),
      select('fontFamily','界面字体','字体不可用时使用系统替代字体。',{default:'默认字体',system:'系统字体',sans:'思源黑体',serif:'思源宋体',mono:'等宽字体',kai:'楷体'}),
      select('fontSize', '正文字号', '单位为像素。'),
      select('editorFontSize','代码字号','编辑器和终端的字体大小。'),
      select('zoom', '界面缩放', 'Ctrl + / −、Ctrl 加滚轮缩放，Ctrl 0 恢复 100%。', Object.fromEntries(choiceFields.zoom.map(n => [n, n + '%']))),
    ]],
    ['仿真', [
      select('profile', '默认机型', '下次启动桌面配平预览时使用。模型推理采用实验机型。', { x500: 'X500', generic: '通用四旋翼' }, true),
      select('camera', '初始视角', '进入三维仿真时的相机视角。', { perspective: '透视', top: '俯视', follow: '跟随' }),
      select('quality', '渲染画质', '低功耗模式关闭阴影和抗锯齿。', { standard: '标准', economy: '低功耗', high: '高清' }),
      select('frameRate', '渲染帧率上限', '仅调整绘制频率，物理仿真和训练频率保持不变。', { 30: '30 FPS', 60: '60 FPS', 0: '跟随屏幕' }),
      toggle('worldAxes', '世界坐标轴', '显示世界坐标原点和方向。'),
      toggle('bodyAxes', '机体坐标轴', '跟随机体显示姿态方向。'),
      toggle('guidance', '目标与轨迹', '显示参考航线、实际轨迹和目标。'),
      toggle('oldestFirst', '训练时间从早到晚', '关闭后优先显示最新训练的模型。'),
    ]],
    ['训练', [
      ['默认算法', '新建训练可在向导中修改以下初始值。历史实验和恢复训练沿用冻结配置。', <strong>PPO</strong>],
      numeric('seed', '随机种子', '范围 0 至 4,294,967,295。'),
      numeric('cpuThreads', 'CPU 线程', '单任务使用 1 至 4 个逻辑处理器。'),
      numeric('checkpointInterval', '检查点保存间隔', '单位为训练步，取 256 的正整数倍。'),
      ['训练模板', '在新建训练向导中选择任务，或从已有实验派生。SAC 待完善。', <a href="#training">{t("训练中心")}</a>],
    ]],
    ['通知', [
      toggle('notifyCompleted', '训练完成', '提醒查看结果和最终检查点。', true),
      toggle('notifyPaused', '训练暂停', '训练进程安全暂停后通知。', true),
      toggle('notifyFailed', '训练异常', '提醒排查意外中断或失败。', true),
      toggle('notifyStorage', '磁盘空间不足', '实验盘剩余空间不足时提醒。', true),
    ]],
    ['快捷键', [
      ['编辑快捷键', '点选输入框，再按 Ctrl 或 Alt 与字母、数字或逗号的组合。编辑表单和打开对话框时暂停快捷键。',
        <button className="action-button" type="button" onClick={() => change('shortcuts', defaults.shortcuts)}>{t("恢复快捷键")}</button>],
      ...shortcutRows,
    ]],
    ['数据与存储', [
      ['导出软件设置','导出已保存的偏好与本机昵称。',<button className="action-button" type="button" onClick={exportSettings}>{t('导出设置')}</button>],
      ['实验数据目录', info?.data_dir || '由本机服务管理。', button('open-data', '打开目录')],
      ['磁盘可用空间', '实验、模型和检查点均保存在实验数据目录。', <strong>{info && Number.isFinite(info.free_bytes) ? (info.free_bytes / 2 ** 30).toFixed(1) + ' GiB' : '—'}</strong>],
      ['历史实验', '检查运行记录、模型与回收站。', <a href="#experiments">{t("实验管理")}</a>],
    ]],
    ['诊断', [
      ['运行日志', info?.log_dir || '桌面版提供本机运行日志。', button('open-logs', '查看日志')],
      select('logDays', '日志保留天数', '只影响软件日志，实验数据和检查点不受影响。', {}, true),
      ['诊断包', '将诊断信息保存到本机，分享前请检查内容。', button('diagnostics', '导出诊断包')],
    ]],
    ['软件更新', [
      ['当前版本', '通过 GitHub Releases 检查稳定版。', <strong>{tr(info?.version ?? '网页版')}</strong>],
      toggle('autoUpdate', '自动检查更新', '每天检查一次。安装前需确认。', true),
      ['可用更新', update || '手动检查最新版本。', <div className="settings-actions">{tr(button('check-update', '检查更新'))}{tr(update && button('install-update', '安装更新', dirty))}</div>],
    ]],
    ['关于', [
      ['NeuroFlight', '四旋翼仿真与强化学习研究工作站', <strong>{tr(info?.version ?? '网页版')}</strong>],
      ['仿真环境', '仅限本地隔离仿真，不连接真实飞行器。', <strong>PyBullet DIRECT</strong>],
      ['开源项目', repository || 'Apache-2.0', repository ? button('open-repository', 'GitHub') : null],
      ['开发者接口', '查看仓库中的 docs/developers.md，运行 examples/custom_policy.py 体验自定义策略。', <code>neuroflight.sdk</code>],
    ]],
  ]

  const term = query.trim().toLowerCase()
  const results = sections.map(([name, rows]): Section => [name, term
    ? rows.filter(([label, description]) => (t(name) + t(label) + t(description) + name + label + description).toLowerCase().includes(term))
    : section === name ? rows : []]).filter(([, rows]) => rows.length)

  return <main className="workbench settings-page" data-unsaved={dirty}>
    <div className="page-heading"><h1>{t("设置")}</h1><span className="settings-hint">{tr(desktop ? '此设备' : '此浏览器 · 桌面专属选项不可用')}</span></div>
    <div className="settings-layout">
      <nav className="settings-nav" aria-label={t("设置分类")}>
        <input type="search" aria-label={t("搜索设置")} placeholder={t("搜索设置…")} value={query} onChange={e => setQuery(e.target.value)} />
        {sections.map(([name]) => <button type="button" key={name} aria-current={!term && section === name ? 'page' : undefined}
          onClick={() => { setSection(name); setQuery(''); setFeedback(null); window.scrollTo(0, 0) }}>{t(name)}</button>)}
      </nav>
      <div className="settings-main">
        {!results.length && <p role="status" className="settings-hint">{t("没有匹配的设置。请更换关键词。")}</p>}
        {results.map(([name, rows]) => <section key={name}>
          <h2>{t(name)}</h2>
          <fieldset disabled={busy}>
            {rows.map(([label, description, control]) => <div className="settings-row" key={label}>
              <div><div className="setting-title">{t(label)}</div>{description && <p>{t(description)}</p>}</div>
              {control}
            </div>)}
          </fieldset>
        </section>)}
        <footer className="settings-footer">
          {(problem || feedback) && <p className={'form-feedback ' + (problem || feedback?.error ? 'error' : 'neutral')}
            role={problem || feedback?.error ? 'alert' : 'status'}>{t(problem || feedback?.message || '')}</p>}
          <div className="settings-actions">
            <button className="action-button quiet" type="button" disabled={busy} onClick={() => {
              if (window.confirm(t('将所有软件偏好恢复为默认值？保存后生效，历史实验保持不变。'))) {
                setDraft({ ...defaults, nickname: draft.nickname }); setFeedback(null)
              }
            }}>{t("恢复默认设置")}</button>
            <span className="controls-space" />
            <button className="action-button" type="button" disabled={!dirty || busy} onClick={() => {
              setDraft({ ...getPreferences() }); setFeedback(null)
            }}>{t("撤销更改")}</button>
            <button className="action-button primary" type="button" disabled={!dirty || busy || !!problem} onClick={() => void perform('save')}>{tr(busy ? '处理中…' : '保存设置')}</button>
          </div>
        </footer>
      </div>
    </div>
  </main>
}
