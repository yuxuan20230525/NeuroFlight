import { selectLanguage } from './i18n.ts'
// Preferences are user-interface defaults only. No experiment reads this store on resume.
export const destinations = {
  overview: '工作台', simulation: '三维仿真', training: '训练中心', experiments: '实验管理',
  evaluation: '模型评估', developer: '开发工作区', configuration: '参数配置',
} as const

export type Destination = keyof typeof destinations
export const shortcutNames = { settings: '打开设置', sidebar: '展开或收起导航', ...destinations }
export type Shortcut = keyof typeof shortcutNames
export const defaultShortcuts: Record<Shortcut, string> = {
  settings: 'Ctrl+,', sidebar: 'Ctrl+B', overview: 'Alt+1', simulation: 'Alt+2',
  training: 'Alt+3', experiments: 'Alt+4', evaluation: 'Alt+5', configuration: 'Alt+6', developer: 'Alt+7',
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
  zoom: [50, 67, 75, 80, 90, 100, 110, 125, 150, 175, 200],
  language: ['zh-CN', 'en', 'system'],
  fontFamily: ['default', 'system', 'sans', 'serif', 'mono', 'kai'],
  fontSize: [12,13,14,15,16,17,18,19,20,21,22,23,24],
  editorFontSize: [12,13,14,15,16,17,18,19,20,21,22,23,24],
  logDays: [7, 14, 30, 90],
} as const

export const numberFields = {
  seed: { min: 0, max: 4294967295, step: 1 },
  cpuThreads: { min: 1, max: 4, step: 1 },
  checkpointInterval: { min: 256, max: 2147483392, step: 256 },
}

const flags = {
  // v1.1.2 persisted autoEnter=true even without user input. Only an explicit opt-in starts a timer.
  welcome: true, autoEnterOptIn: false, particles: true, compact: false, oldestFirst: false, rememberWindow: true, autostart: false,
  notifyCompleted: true, notifyPaused: true, notifyFailed: true, notifyStorage: true,
  worldAxes: true, bodyAxes: true, guidance: true, autoUpdate: true,
}

export type Preferences = typeof flags
  & { [Key in keyof typeof choiceFields]: typeof choiceFields[Key][number] }
  & Record<keyof typeof numberFields, number>
  & { nickname: string; shortcuts: Record<Shortcut, string> }

export const defaults: Preferences = {
  ...flags, theme: 'light', accent: 'violet', startup: 'overview', lastPage: 'overview',
  profile: 'x500', camera: 'perspective', quality: 'standard', frameRate: 60,
  nickname: '', language: 'zh-CN', fontFamily: 'default', zoom: 100, fontSize: 14, editorFontSize: 14, logDays: 14, shortcuts: defaultShortcuts,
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
    if (['Ctrl+0', 'Ctrl+W', 'Ctrl+Q', 'Ctrl+R', 'Ctrl+L', 'Ctrl+Shift+R'].includes(command))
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
  if (typeof record.nickname === 'string') result.nickname = cleanName(record.nickname)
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

export function cleanName(name: string) {
  return Array.from(name.replace(/[\u0000-\u001f\u007f]/g, '').trim()).slice(0, 32).join('')
}
const fonts = {
  default: 'Inter, "Noto Sans SC", "Noto Sans CJK SC", system-ui, sans-serif',
  system: 'system-ui, sans-serif',
  sans: '"Noto Sans CJK SC", "WenQuanYi Micro Hei", sans-serif',
  serif: '"Noto Serif CJK SC", "AR PL UMing CN", serif',
  kai: '"AR PL UKai CN", KaiTi, "Noto Serif CJK SC", serif',
  mono: '"DejaVu Sans Mono", "Noto Sans Mono CJK SC", monospace',
}
export type ZoomStep = -1 | 0 | 1
export function stepZoom(value: Preferences['zoom'], delta: ZoomStep) {
  const z = choiceFields.zoom
  return delta === 0 ? 100 : z[Math.max(0, Math.min(z.length - 1, z.indexOf(value) + delta))]
}
let display = defaults
const listeners = new Set<() => void>()
export const appearance = () => display
export function subscribeDisplay(listener: () => void) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
export function resizeViewport() {
  // Native viewport is measured once, before scaling the body (never the root).
  const scale = display.zoom / 100
  const height = window.innerHeight / scale
  document.documentElement.style.setProperty('--app-vh', height / 100 + 'px')
  document.documentElement.toggleAttribute('data-short-viewport', height < 460)
}
export function useAppearance(next: Preferences) {
  const root = document.documentElement
  root.lang = selectLanguage(next.language, navigator.language)
  document.title = root.lang === 'en' ? 'NeuroFlight · Flight research' : 'NeuroFlight · 飞行研究工作站'
  root.dataset.theme = next.theme === 'system' ? (window.matchMedia('(prefers-color-scheme:dark)').matches ? 'dark' : 'light') : next.theme
  root.dataset.accent = next.accent
  root.style.setProperty('--app-zoom', String(next.zoom / 100))
  root.style.setProperty('--text-size', next.fontSize + 'px')
  root.style.setProperty('--editor-font-size', next.editorFontSize + 'px')
  root.style.setProperty('--ui-font', fonts[next.fontFamily])
  display = next
  resizeViewport()
  listeners.forEach(listener => listener())
}
export function applyPreferences(next: Preferences, saveInBrowser = false) {
  if (saveInBrowser) localStorage.setItem(key, JSON.stringify(next))
  saved = next
  useAppearance(next)
}
