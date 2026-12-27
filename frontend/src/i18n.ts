import { modelEnglish } from './modelEnglish.ts'
import { simulationEnglish } from './simulationEnglish.ts'
import { taskEnglish } from './taskEnglish.ts'
import { trainingEnglish } from './trainingEnglish.ts'
import { settingsEnglish } from './settingsEnglish.ts'
import { developerEnglish } from './developerEnglish.ts'

const english: Record<string, string> = {
  ...simulationEnglish, ...trainingEnglish, ...taskEnglish, ...settingsEnglish, ...developerEnglish, ...modelEnglish,
}
let locale = 'zh-CN'
export function selectLanguage(language: string, system = 'zh-CN') {
  locale = language === 'system' ? (/^zh\b/i.test(system) ? 'zh-CN' : 'en') : language
  return locale
}
// Translation is a view operation only. Identifiers, user data and wire values are never rewritten.
export function t(value: string): string {
  if (locale !== 'en' || !value) return value
  const key = value.trim().replace(/\s+/g, ' ')
  if (Object.hasOwn(english, key)) return value.replace(value.trim(), () => english[key])
  return value.replace(/^第 (\d+) 回合$/, 'Episode $1').replace(/^速度档 (\d+)/, 'Speed level $1')
    .replace(/^(\d+) 维/, '$1 inputs').replace(/^(\d+) 步$/, '$1 steps')
}
export function tr<T>(value: T): T {
  return typeof value === 'string' ? t(value) as T : value
}
