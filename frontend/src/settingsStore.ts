import { errorText, get, post } from './api.ts'
import {
  applyPreferences, browserPreferences, getPreferences, normalizePreferences, type Preferences,
} from './preferences.ts'

export type DesktopInfo = {
  version: string
  data_dir: string
  free_bytes: number
  log_dir: string
  desktop: boolean
  preferences: Record<string, unknown>
  repository: string | null
}

export type Action = 'open-data' | 'open-logs' | 'diagnostics' | 'check-update' | 'install-update' | 'open-repository'

export function desktopAction(action: Action) {
  return post<{ message: string; update?: string }>('/api/desktop/action', { action })
}

// A plain web session never submits preferences to the desktop API.
let desktop = false
export async function initializeSettings() {
  let info: DesktopInfo | null = null
  let warning = ''
  try {
    info = await get<DesktopInfo>('/api/desktop/info', AbortSignal.timeout(5000))
  } catch (err) {
    if ((err as { status?: number }).status !== 404)
      warning = '无法获取桌面偏好，暂用浏览器设置。' + errorText(err)
  }
  desktop = info?.desktop === true
  applyPreferences(desktop ? normalizePreferences(info?.preferences) : browserPreferences())
  return { info, warning }
}

let writes = Promise.resolve()
export function savePreferences(changes: Partial<Preferences>) {
  // Apply patches in order so a navigation click cannot revert a concurrent edit.
  const next = writes.then(async () => {
    const value = normalizePreferences({ ...getPreferences(), ...changes })
    if (desktop) await post('/api/desktop/preferences', value)
    applyPreferences(value, !desktop)
    return value
  })
  writes = next.then(() => {}, () => {})
  return next
}
