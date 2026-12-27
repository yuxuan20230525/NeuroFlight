import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { cleanName, getPreferences } from './preferences.ts'
import { savePreferences } from './settingsStore.ts'
import { t } from './i18n.ts'
import { scheduleEntry } from './welcomeTiming.ts'
import './welcome.css'

export function Welcome({ done }: {done:()=>void}) {
  const [name,setName]=useState(getPreferences().nickname)
  const [greeting,setGreeting]=useState(Boolean(name))
  const [busy,setBusy]=useState(false)
  const [failed,setFailed]=useState(false)
  const dialog=useRef<HTMLDialogElement>(null)
  const autoEnter = greeting && getPreferences().autoEnter
  const enter = useCallback(() => {
    const el = dialog.current
    if (!el?.open) return
    el.close()
    done()
  }, [done])

  useLayoutEffect(() => {
    const el = dialog.current!
    el.showModal()
    return () => el.close()
  }, [])

  useEffect(() => {
    if (!greeting) return
    const cancel = autoEnter ? scheduleEntry(enter) : undefined
    function skip(event: KeyboardEvent) {
      if (!event.isComposing && !event.repeat && (event.key === 'Enter' || event.key === 'Escape')) {
        event.preventDefault()
        enter()
      }
    }
    window.addEventListener('keydown', skip)
    return () => {
      cancel?.()
      window.removeEventListener('keydown', skip)
    }
  }, [greeting, autoEnter, enter])

  return <dialog className="welcome" ref={dialog} data-auto-enter={autoEnter} aria-label="NeuroFlight" onCancel={e=>e.preventDefault()}
    onClick={greeting ? enter : undefined}>
    <div className="welcome-inner">
      <div className="welcome-brand"><svg viewBox="0 0 36 36" width="36" aria-hidden="true"><path d="M4 23 18 15l14 8M8 28l10-5 10 5M18 4v15m-6-9 6-6 6 6" stroke="currentColor" strokeWidth="3" strokeLinecap="round" fill="none"/></svg>NeuroFlight</div>
      {greeting ? <><h1>{t('你好，')}{name}</h1><button type="button">{t('进入工作台')}　↗</button></> :
        <form onSubmit={async e=>{
          e.preventDefault()
          if (busy || !cleanName(name)) return
          setBusy(true)
          try {await savePreferences({nickname:cleanName(name)});setName(cleanName(name));setGreeting(true)}
          catch {setFailed(true)} finally {setBusy(false)}
        }}>
          <h1>{t('欢迎使用 NeuroFlight')}</h1>
          <label htmlFor="nickname">{t('请告诉我如何称呼你。')}</label>
          <div><input id="nickname" maxLength={32} autoComplete="nickname" autoFocus value={name} onChange={e=>setName(e.target.value)} placeholder={t('你的名字')}/>
            <button disabled={busy || !cleanName(name)}>{t('继续')}　→</button></div>
          <small>{t('名称只保存在本机，可在设置中修改。')}</small>
          {failed && <p role="alert">{t('暂时无法保存名称。')} <button type="button" onClick={enter}>{t('跳过')}</button></p>}
        </form>}
    </div>
  </dialog>
}
