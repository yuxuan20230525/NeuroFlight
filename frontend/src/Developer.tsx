import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { errorText, get, post, sessionToken, useApi } from './api.ts'
import { base, candidateName, type ConsoleTab, type EditorTab, type Project } from './developerTools.ts'
import { t } from './i18n.ts'
import './developer.css'

const Editor = lazy(() => import('./DeveloperEditor.tsx').then(m => ({default: m.DeveloperEditor})))
const Terminal = lazy(() => import('./DeveloperTerminal.tsx'))
type Item = { name: string; directory: boolean }
type Prompt = 'project' | 'file' | 'folder'
type TreeProps = {
  project: string; dir: string; selected: string; version: number;
  select: (path: string) => void; open: (path: string) => void
}

function Tree(props: TreeProps) {
  const { project, dir, selected, version, select, open } = props
  const [expanded, setExpanded] = useState<string[]>([])
  const items = useApi<Item[]>(base + '/tree?' + new URLSearchParams({project, path:dir, revision:String(version)}))
  return <div className="dev-files">
    {items.error && <p role="alert">{items.error}</p>}
    {items.value?.length === 0 && <small>{t('空目录')}</small>}
    {items.value?.map(item => {
      const path = dir ? dir + '/' + item.name : item.name
      const visible = expanded.includes(path)
      return <div key={path}>
        <button type="button" title={path} aria-current={selected === path ? 'true' : undefined}
          aria-expanded={item.directory ? visible : undefined} onClick={() => {
            select(path)
            if (!item.directory) open(path)
            else setExpanded(prev => visible ? prev.filter(p => p !== path) : [...prev, path])
          }}>
          <span aria-hidden="true">{item.directory ? visible ? '▾' : '▸' : '·'}</span>
          {item.name}
        </button>
        {item.directory && visible && <Tree {...props} dir={path} />}
      </div>
    })}
  </div>
}

function NameDialog({ type, submit, cancel }: {
  type: Prompt; submit: (value: string) => Promise<void>; cancel: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => { dialog.current?.showModal() }, [])
  const title = type === 'project' ? t('新建示例项目') : type === 'folder' ? t('新建文件夹') : t('新建文件')
  return <dialog className="dev-dialog" ref={dialog} onCancel={event => {
    event.preventDefault()
    if (!busy) cancel()
  }}>
    <form onSubmit={event => {
      event.preventDefault()
      if (busy) return
      const value = String(new FormData(event.currentTarget).get('path') ?? '').trim()
      if (!value) return
      setBusy(true)
      submit(value).catch(e => { setError(errorText(e)); setBusy(false) })
    }}>
      <h2>{title}</h2>
      <label>{type === 'project' ? t('项目名称') : t('相对于项目根目录的路径')}
        <input autoFocus required name="path" maxLength={type === 'project' ? 80 : 4096}
          placeholder={type === 'project' ? 'MyFlight' : type === 'folder' ? 'hooks/test' : 'hooks/position/metrics.py'} />
      </label>
      <p>{type === 'project' ? t('在实验盘的 developer/projects 下创建独立项目。') : t('父目录须已存在，不覆盖同名文件。')}</p>
      {error && <p role="alert">{error}</p>}
      <div className="settings-actions">
        <button className="action-button" type="button" disabled={busy} onClick={cancel}>{t('取消')}</button>
        <button className="action-button primary" disabled={busy}>{t('创建')}</button>
      </div>
    </form>
  </dialog>
}

export function Developer() {
  const desktop = !!sessionToken(base)
  const workspace = useApi<Project>(desktop ? base : null)
  const project = workspace.value?.project
  const [tabs, setTabs] = useState<EditorTab[]>([])
  const [path, setPath] = useState('')
  const [highlight, select] = useState('')
  const [focus, setFocus] = useState<{line:number}>()
  const [search, setSearch] = useState(0)
  const [version, refresh] = useState(0)
  const [python, setPython] = useState('bundled')
  const [prompt, setPrompt] = useState<Prompt>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [panes, setPanes] = useState<Project['layout']>({tree:true, height:226})
  const restored = useRef(false)
  const [consoles, setConsoles] = useState<ConsoleTab[]>([])
  const [finished, setFinished] = useState<number[]>([])
  const [chosen, choose] = useState(0)
  const [visible, setVisible] = useState(false)
  const root = useRef<HTMLElement>(null)
  const serial = useRef(0)
  const drag = useRef<{height:number; top:number} | undefined>(undefined)
  const current = tabs.find(tab => tab.path === path)
  const dirty = tabs.some(tab => tab.saved !== tab.content)
  const running = consoles.some(tab => !finished.includes(tab.id))
  const active = consoles.find(tab => tab.id === chosen)
  const canRun = current && current.path.endsWith('.py') && !busy

  useEffect(() => {
    if (!workspace.value) return
    if (!restored.current) {
      restored.current = true
      setPanes(workspace.value.layout)
    }
  }, [workspace.value])

  useEffect(() => {
    if (!restored.current) return
    const timeout = window.setTimeout(() => {
      void post(base + '/layout', panes).catch(e => setError(errorText(e)))
    }, 240)
    return () => clearTimeout(timeout)
  }, [panes])

  async function action(callback: () => Promise<void>) {
    if (busy) return
    setBusy(true)
    setError('')
    try { await callback() } catch (e) { setError(errorText(e)) }
    finally { setBusy(false) }
  }

  function activate(name: string, line?: number) {
    setPath(name)
    select(name)
    setFocus(line ? {line} : undefined)
  }

  async function read(name: string, line?: number, key = project) {
    if (!key) return
    if (key !== project || !tabs.some(tab => tab.path === name)) {
      const value = await get<{content:string; hash:string}>(base + '/file?' + new URLSearchParams({project:key, path:name}))
      setTabs(prev => [...prev, {path:name, ...value, saved:value.content}])
    }
    activate(name, line)
  }

  async function switchProject(name?: string) {
    const next = await post<Project>(base + '/project', {name})
    if (next.project === project) return
    setTabs([])
    setConsoles([])
    setFinished([])
    setVisible(false)
    setPython('bundled')
    activate('')
    workspace.update(next)
    if (name) await read('example.py', undefined, next.project)
  }

  function changeProject(create: boolean) {
    if ((dirty || running) && !window.confirm(t('切换项目将丢弃未保存的修改并关闭本页终端。继续吗？'))) return
    if (create) setPrompt('project')
    else void action(() => switchProject())
  }

  async function create(name: string) {
    if (prompt === 'project') await switchProject(name)
    else {
      await post(base + '/file', {project, path:name, directory:prompt === 'folder'})
      refresh(v => v + 1)
      if (prompt === 'file') await read(name)
    }
    setPrompt(undefined)
  }

  function close(tab: EditorTab) {
    if (tab.saved !== tab.content && !window.confirm(t('放弃未保存的修改？') + '\n' + tab.path)) return
    const others = tabs.filter(item => item.path !== tab.path)
    setTabs(others)
    if (tab === current) activate(others.at(-1)?.path ?? '')
  }

  async function save(tab: EditorTab) {
    if (tab.content === tab.saved) return tab.hash
    const {hash} = await post<{hash:string}>(base + '/file', {
      project, path:tab.path, content:tab.content, expected:tab.hash,
    })
    setTabs(prev => prev.map(item => item.path === tab.path ? {...item, hash, saved:tab.content} : item))
    return hash
  }

  function launch(run: boolean) {
    if (!project || busy || (run && !canRun)) return
    if (consoles.length >= 8) { setError(t('请先关闭一个终端，最多保留 8 个。')); return }
    void action(async () => {
      const script = run && current ? {script:current.path, hash:await save(current)} : {}
      const id = ++serial.current
      setConsoles(prev => [...prev, {id, python, project, ...script}])
      choose(id)
      setVisible(true)
    })
  }

  function terminate(id: number) {
    const remaining = consoles.filter(tab => tab.id !== id)
    setConsoles(remaining)
    setFinished(prev => prev.filter(n => n !== id))
    if (chosen === id) choose(remaining.at(-1)?.id ?? 0)
    if (!remaining.length) setVisible(false)
  }

  useEffect(() => {
    function key(event: KeyboardEvent) {
      if (!project || busy || event.repeat || !root.current?.getClientRects().length || document.querySelector('dialog[open]')) return
      if (event.ctrlKey && event.code === 'Backquote') {
        event.preventDefault()
        if (consoles.length) setVisible(v => !v)
        else launch(false)
      }
      if (event.target instanceof HTMLElement && event.target.closest('.xterm') && event.code !== 'F5') return
      if (event.ctrlKey && event.code === 'KeyS' && current) {
        event.preventDefault()
        void action(async () => { await save(current) })
      }
      if (event.code === 'F5' && !event.ctrlKey) {
        event.preventDefault()
        if (event.shiftKey && active?.script) terminate(active.id)
        else if (!event.shiftKey && canRun) launch(true)
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  if (!desktop) return <main className="workbench developer-workspace">
    <h1>{t('开发工作区')}</h1>
    <p>{t('请在 NeuroFlight 桌面版中打开项目。网页版不提供本机文件访问和系统终端。')}</p>
  </main>

  return <main ref={root} className="workbench developer-workspace" data-unsaved={dirty}>
    <div className="page-heading">
      <h1>{t('开发工作区')}</h1>
      <div className="settings-actions">
        <button className="action-button" disabled={busy || !workspace.value} onClick={() => changeProject(false)}>{t('打开项目')}</button>
        <button className="action-button primary" disabled={busy || !workspace.value} onClick={() => changeProject(true)}>{t('新建示例项目')}</button>
      </div>
    </div>
    {workspace.error && <div role="alert">{workspace.error}<button onClick={workspace.reload}>{t('重试')}</button></div>}
    {error && <p className="form-feedback warning" role="alert">{t(error)} <button onClick={() => setError('')}>{t('关闭')}</button></p>}
    {!project && workspace.value && <section className="dev-intro">
      <div aria-hidden="true">{'</>'}</div>
      <h2>{t('在这里编写和测试飞行代码')}</h2>
      <p>{t('打开本地项目，或创建包含仿真、策略、奖励和指标示例的 Python 项目。')}</p>
      <p>{t('脚本和终端以你的本机用户权限运行。请只运行可信代码。')}</p>
    </section>}
    {project && workspace.value && <>
      <div className="dev-project">
        <div className="dev-project-info">
          <button className="dev-tool" aria-expanded={panes.tree} onClick={() => setPanes({...panes, tree:!panes.tree})}>{t('项目文件')}</button>
          <span title={workspace.value.path}>{workspace.value.path}</span>
          <select title={workspace.value.interpreters[python]} aria-label={t('Python 解释器')} value={python} onChange={e => setPython(e.target.value)}>
            {Object.keys(workspace.value.interpreters).map(k => <option key={k} value={k}>{k === 'bundled' ? t('内置 Python') : k}</option>)}
          </select>
        </div>
        <div className="dev-tools">
          <button className="dev-tool" disabled={!current || busy} title="Ctrl+S"
            onClick={() => current && void action(async () => { await save(current) })}>{t('保存')}</button>
          <button className="dev-tool" disabled={!current} onClick={() => setSearch(s => s + 1)}>{t('查找与替换')}</button>
          <button className="dev-tool dev-run" disabled={!canRun} title="F5" onClick={() => launch(true)}>▷ {t('保存并运行')}</button>
          <button className="dev-tool" disabled={!active?.script || finished.includes(chosen)} title="Shift+F5"
            onClick={() => terminate(chosen)}>{t('停止脚本')}</button>
          <button className="dev-tool" title="Ctrl + 反引号" onClick={() => consoles.length ? setVisible(!visible) : launch(false)}>
            {visible ? t('收起终端') : t('终端')}</button>
          <button className="dev-tool" onClick={() => launch(false)}>+ {t('新终端')}</button>
        </div>
        <div className="dev-layout" data-tree={panes.tree}>
          {panes.tree && <aside className="dev-tree">
            <div className="dev-tools">
              <button className="dev-tool" onClick={() => setPrompt('file')}>+ {t('文件')}</button>
              <button className="dev-tool" onClick={() => setPrompt('folder')}>+ {t('文件夹')}</button>
              <button className="dev-tool" title={t('刷新项目')} aria-label={t('刷新项目')} onClick={() => {
                refresh(v => v + 1); workspace.reload()
              }}>↻</button>
            </div>
            <Tree project={project} dir="" selected={highlight} version={version} select={select} open={name => void action(() => read(name))} />
          </aside>}
          <div className="dev-document">
            {tabs.length > 0 && <div className="dev-tabs">{tabs.map(tab =>
              <div key={tab.path} data-on={path === tab.path}>
                <button aria-pressed={path === tab.path} title={tab.path} onClick={() => activate(tab.path)}>
                  {tab.content !== tab.saved && <b aria-label={t('未保存')}>● </b>}{candidateName(tab.path)}</button>
                <button disabled={busy} aria-label={t('关闭文件') + ' ' + tab.path} onClick={() => close(tab)}>×</button>
              </div>)}</div>}
            {tabs.length === 0 ? <div className="dev-empty">
              <h3>{t('选择文件开始编辑')}</h3>
              <p>{t('保存并运行当前 Python 文件')} <kbd>F5</kbd></p>
              <p>{t('将奖励和指标保存至 hooks/名称/hook.py 后，可在训练中心选择。')}</p>
              <a href="#training/new">{t('打开训练中心')}</a>
            </div> : <Suspense fallback={<p>{t('正在加载编辑器…')}</p>}>{tabs.map(tab =>
              <Editor key={tab.path} tab={tab} current={tab.path === path} locate={tab.path === path ? focus : undefined} search={search}
                change={content => setTabs(prev => prev.map(item => item.path === tab.path ? {...item, content} : item))} />
            )}</Suspense>}
          </div>
        </div>
        {consoles.length > 0 && <section className="dev-terminal" hidden={!visible} style={{height:panes.height}}>
          <div className="dev-grip" role="separator" tabIndex={0} aria-label={t('调整终端高度')}
            aria-valuenow={panes.height} aria-valuemin={140} aria-valuemax={620}
            onPointerDown={e => {
              e.currentTarget.setPointerCapture(e.pointerId)
              drag.current = {height:panes.height, top:e.clientY}
            }}
            onPointerMove={e => {
              if (!drag.current) return
              const ratio = root.current ? root.current.getBoundingClientRect().height / root.current.offsetHeight : 1
              const change = (drag.current.top - e.clientY) / (ratio || 1)
              const height = drag.current.height + change
              setPanes(p => ({...p, height:Math.round(Math.max(140, Math.min(620, height)))}))
            }}
            onLostPointerCapture={() => { drag.current = undefined }}
            onKeyDown={e => {
              if (!['ArrowUp', 'ArrowDown'].includes(e.key)) return
              e.preventDefault()
              setPanes(p => ({...p, height:Math.max(140, Math.min(620, p.height + (e.key === 'ArrowUp' ? 20 : -20)))}))
            }} />
          <div className="dev-tabs">{consoles.map(tab =>
            <div key={tab.id} data-on={tab.id === chosen}>
              <button aria-pressed={tab.id === chosen} onClick={() => choose(tab.id)}>{finished.includes(tab.id) ? '○ ' : '● '}
                {tab.script ? candidateName(tab.script) : 'Bash'} · {tab.id}</button>
              <button aria-label={t('关闭终端并结束进程')} title={t('关闭终端并结束进程')} onClick={() => terminate(tab.id)}>×</button>
            </div>)}</div>
          <Suspense fallback={<p>{t('正在加载终端…')}</p>}>{consoles.map(tab =>
            <Terminal key={tab.id} tab={tab} current={visible && tab.id === chosen} path={workspace.value!.path}
              jump={(name, line) => void action(() => read(name, line))}
              done={() => setFinished(prev => [...prev, tab.id])} />
          )}</Suspense>
        </section>}
        <footer className="dev-status">
          <span>{current ? (current.content === current.saved ? t('已保存') : t('未保存')) + ' · ' + current.path : t('本机项目')}</span>
          <span>{t('终端与脚本使用当前用户权限，仅运行可信代码。')}</span>
        </footer>
      </div>
    </>}
    {prompt && <NameDialog type={prompt} submit={create} cancel={() => setPrompt(undefined)} />}
  </main>
}
