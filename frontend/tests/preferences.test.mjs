import assert from 'node:assert/strict'
import test from 'node:test'
import { normalizePreferences, defaults, startPage, shortcutFor, shortcutError } from '../src/preferences.ts'
test('缺失及无效偏好不覆盖训练默认值', () => {
  const result = normalizePreferences({theme: 'dark',cpuThreads: 9,seed: -1,checkpointInterval: 7,profile: 'x500'})
  assert.equal(result.theme, 'dark')
  assert.equal(result.cpuThreads, defaults.cpuThreads)
  assert.equal(result.seed, defaults.seed)
  assert.equal(result.checkpointInterval, defaults.checkpointInterval)
  assert.deepEqual(normalizePreferences(null), defaults)
})
test('入口优先显示指定页面，支持上次访问与设置页', () => {
  const saved = normalizePreferences({startup:'last',lastPage:'training'})
  assert.equal(startPage('',saved), 'training')
  assert.equal(startPage('#settings',saved), 'settings')
  assert.equal(startPage('#configuration',saved), 'configuration')
  assert.equal(startPage('#constructor',saved), 'training')
})
test('快捷键兼容逗号，冲突与保留键有明确提示', () => {
  assert.equal(shortcutFor({ctrlKey:true,code:'Comma'}),'Ctrl+,')
  assert.equal(shortcutError(defaults.shortcuts), '')
  assert.ok(shortcutError({...defaults.shortcuts,training:'Alt+2'}))
  assert.ok(shortcutError({...defaults.shortcuts,training:'Ctrl+Q'}))
})
