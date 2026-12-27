import { t } from './i18n.ts'
import { createRoot } from 'react-dom/client'
import { App } from './App.tsx'
import { initializeSettings } from './settingsStore.ts'
import './style.css'
import './workstation.css'
import './desktop.css'

const root = createRoot(document.getElementById('root')!)
root.render(<div className="boot-note">{t("正在连接 NeuroFlight…")}</div>)
initializeSettings().then(({ info, warning }) => root.render(<App info={info} warning={warning} />))
  .catch(() => root.render(<div className="boot-note">{t("无法读取设置。")}<button onClick={() => location.reload()}>{t("重试")}</button></div>))
