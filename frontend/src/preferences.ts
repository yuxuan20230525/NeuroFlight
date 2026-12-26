// Preferences are user-interface defaults only. No experiment reads this store on resume.
export const destinations = {
  overview: '工作台', simulation: '三维仿真', training: '训练中心', experiments: '实验管理',
  evaluation: '模型评估', configuration: '参数配置',
} as const

export type Destination = keyof typeof destinations
export const shortcutNames = { settings: '打开设置', sidebar: '展开或收起导航', ...destinations }
export type Shortcut = keyof typeof shortcutNames
export const defaultShortcuts: Record<Shortcut, string> = {
  settings: 'Ctrl+,', sidebar: 'Ctrl+B', overview: 'Alt+1', simulation: 'Alt+2',
  training: 'Alt+3', experiments: 'Alt+4', evaluation: 'Alt+5', configuration: 'Alt+6',
}

export const choiceFields = {
  theme: ['light', 'dark', 'system'],
  accent: ['violet', 'indigo', 'blue', 'rose'],
  startup: [...Object.keys(destinations) as Destination[], 'last'],
  lastPage: Object.keys(destinations) as Destination[],
  profile: ['x500', 'generic'],
  camera: ['perspective', 'top', 'follow'],
  quality: ['standard', 'economy', 'high'],
  frameRate: [30, 60, 0],
  zoom: [90, 100, 110, 125, 150],
  fontSize: [13, 14, 16, 18],
  logDays: [7, 14, 30, 90],
} as const

export const numberFields = {
  seed: { min: 0, max: 4294967295, step: 1 },
  cpuThreads: { min: 1, max: 4, step: 1 },
  checkpointInterval: { min: 256, max: 2147483392, step: 256 },
}

const flags = {
  compact: false, oldestFirst: false, rememberWindow: true, autostart: false,
  notifyCompleted: true, notifyPaused: true, notifyFailed: true, notifyStorage: true,
  worldAxes: true, bodyAxes: true, guidance: true, autoUpdate: true,
}

export type Preferences = typeof flags
  & { [Key in keyof typeof choiceFields]: typeof choiceFields[Key][number] }
  & Record<keyof typeof numberFields, number>
  & { shortcuts: Record<Shortcut, string> }

export const defaults: Preferences = {
  ...flags, theme: 'light', accent: 'violet', startup: 'overview', lastPage: 'overview',
  profile: 'x500', camera: 'perspective', quality: 'standard', frameRate: 60,
  zoom: 100, fontSize: 14, logDays: 14, shortcuts: defaultShortcuts,
  seed: 42, cpuThreads: 2, checkpointInterval: 4096,
}

export function validNumber(field: keyof typeof numberFields, value: number) {
  const { min, max, step } = numberFields[field]
  return Number.isInteger(value) && value >= min && value <= max && value % step === 0
}

export function shortcutFor(event: Pick<KeyboardEvent, 'ctrlKey' | 'altKey' | 'shiftKey' | 'code'>) {
  if (!(event.ctrlKey || event.altKey)) return ''
  const key = event.code.replace(/^(Digit|Key)/, '').replace(/^Comma$/, ',')
  if (!/^[A-Z0-9,]$/.test(key)) return ''
  return (event.ctrlKey ? 'Ctrl+' : '') + (event.altKey ? 'Alt+' : '') + (event.shiftKey ? 'Shift+' : '') + key
}

export function shortcutError(shortcuts: Preferences['shortcuts']) {
  const seen = new Map<string, string>()
  for (const key of Object.keys(shortcutNames) as Shortcut[]) {
    const command = shortcuts[key]
    if (typeof command !== 'string' || !/^(Ctrl\+(Alt\+)?|Alt\+)(Shift\+)?[A-Z0-9,]$/.test(command))
      return '按住 Ctrl 或 Alt，再按字母、数字或逗号。'
    if (['Ctrl+W', 'Ctrl+Q', 'Ctrl+R', 'Ctrl+L', 'Ctrl+Shift+R'].includes(command))
      return command + ' 是窗口保留键。'
    const conflict = seen.get(command)
    if (conflict) return command + ' 同时分配给了「' + conflict + '」和「' + shortcutNames[key] + '」。'
    seen.set(command, shortcutNames[key])
  }
  return ''
}

export function normalizePreferences(data: unknown): Preferences {
  const result = { ...defaults, shortcuts: { ...defaultShortcuts } }
  if (!data || typeof data !== 'object') return result
  const record = data as Record<string, unknown>
  for (const key of Object.keys(flags) as (keyof typeof flags)[]) {
    if (typeof record[key] === 'boolean') result[key] = record[key]
  }
  for (const [key, options] of Object.entries(choiceFields)) {
    if ((options as readonly unknown[]).includes(record[key])) Object.assign(result, { [key]: record[key] })
  }
  for (const key of Object.keys(numberFields) as (keyof typeof numberFields)[]) {
    if (typeof record[key] === 'number' && validNumber(key, record[key])) result[key] = record[key]
  }
  if (record.shortcuts && typeof record.shortcuts === 'object') {
    const candidate = { ...defaultShortcuts }
    for (const key of Object.keys(candidate) as Shortcut[]) {
      const value = (record.shortcuts as Record<string, unknown>)[key]
      if (typeof value === 'string') candidate[key] = value
    }
    if (!shortcutError(candidate)) result.shortcuts = candidate
  }
  return result
}

export function startPage(hash: string, settings: Preferences): Destination | 'settings' {
  const page = hash.slice(1)
  if (page === 'settings' || Object.hasOwn(destinations, page)) return page as Destination | 'settings'
  return settings.startup === 'last' ? settings.lastPage : settings.startup
}

const key = 'neuroflight.preferences.v1'
export function browserPreferences() {
  try {
    const cached = localStorage.getItem(key)
    if (cached) return normalizePreferences(JSON.parse(cached))
    return normalizePreferences({
      compact: localStorage.getItem('neuroflight-nav-compact') === 'true',
      oldestFirst: localStorage.getItem('neuroflight-sim-oldest') === 'true',
    })
  } catch {
    return normalizePreferences(null)
  }
}

let saved = defaults
export function getPreferences(): Readonly<Preferences> { return saved }

export function useAppearance({ theme, accent, zoom, fontSize }: Preferences) {
  const root = document.documentElement
  root.dataset.theme = theme === 'system' ? (window.matchMedia('(prefers-color-scheme:dark)').matches ? 'dark' : 'light') : theme
  root.dataset.accent = accent
  root.style.setProperty('--app-zoom', String(zoom / 100))
  root.style.setProperty('--text-size', fontSize + 'px')
}
export function applyPreferences(next: Preferences, saveInBrowser = false) {
  if (saveInBrowser) localStorage.setItem(key, JSON.stringify(next))
  saved = next
  useAppearance(next)
}
