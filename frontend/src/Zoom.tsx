import { useEffect, useSyncExternalStore } from 'react'
import { appearance, choiceFields, resizeViewport, stepZoom, subscribeDisplay, type ZoomStep } from './preferences.ts'
import { savePreferences } from './settingsStore.ts'
import { t } from './i18n.ts'

export function Zoom({ draft, onError }: { draft: boolean; onError: (error: string) => void }) {
  const { zoom } = useSyncExternalStore(subscribeDisplay, appearance)
  function change(delta: ZoomStep) {
    if (draft) window.dispatchEvent(new CustomEvent('nf-zoom', {detail:delta}))
    else void savePreferences({zoom:stepZoom(appearance().zoom, delta)}).catch(err=>onError(String(err)))
  }
  useEffect(() => {
    let lastWheel = -Infinity
    function key(e: KeyboardEvent) {
      if (!(e.ctrlKey || e.metaKey) || e.altKey || e.isComposing) return
      const delta = ['+', '='].includes(e.key) ? 1 : e.key === '-' ? -1 : e.key === '0' ? 0 : null
      if (delta === null) return
      e.preventDefault()
      change(delta)
    }
    function wheel(e: WheelEvent) {
      if (!e.ctrlKey || !e.deltaY) return
      e.preventDefault()
      if (e.timeStamp - lastWheel < 100) return
      lastWheel = e.timeStamp
      change(e.deltaY < 0 ? 1 : -1)
    }
    window.addEventListener('resize', resizeViewport)
    window.addEventListener('keydown', key, true)
    window.addEventListener('wheel', wheel, {passive:false,capture:true})
    return () => {
      window.removeEventListener('resize', resizeViewport)
      window.removeEventListener('keydown', key, true)
      window.removeEventListener('wheel', wheel, true)
    }
  }, [draft, onError])
  return <div className="zoom-bar" role="group" aria-label={t('页面缩放')}>
    <button type="button" title={t('缩小')+'  Ctrl −'} disabled={zoom===choiceFields.zoom[0]} onClick={()=>change(-1)}>−</button>
    <button type="button" title={t('恢复 100%')+'  Ctrl 0'} onClick={()=>change(0)}>{zoom}%</button>
    <button type="button" title={t('放大')+'  Ctrl +'} disabled={zoom===choiceFields.zoom.at(-1)} onClick={()=>change(1)}>+</button>
  </div>
}
