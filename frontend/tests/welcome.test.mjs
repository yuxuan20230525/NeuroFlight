import assert from 'node:assert/strict'
import test from 'node:test'
import { normalizePreferences } from '../src/preferences.ts'
import { scheduleEntry } from '../src/welcomeTiming.ts'

test('首次启动及旧版写入的自动进入偏好均默认等待用户确认', () => {
  for (const saved of [null, {}, { autoEnter: true }, { autoEnter: false }]) {
    const prefs = normalizePreferences({ nickname: 'QA', ...saved })
    assert.equal(prefs.welcome, true)
    assert.equal(prefs.autoEnterOptIn, false)
    assert.equal('autoEnter' in prefs, false)
  }
  assert.equal(normalizePreferences(null).autoEnterOptIn, false)
  assert.equal(normalizePreferences({ welcome: false }).welcome, false)
})

test('只有显式开启自动进入后才保存此偏好，关闭后恢复手动进入', () => {
  const enabled = normalizePreferences({ nickname: 'QA', autoEnterOptIn: true })
  assert.equal(normalizePreferences(JSON.parse(JSON.stringify(enabled))).autoEnterOptIn, true)
  assert.equal(normalizePreferences({ ...enabled, autoEnterOptIn: false }).autoEnterOptIn, false)
})

function launch(t) {
  const win = new EventTarget(), doc = new EventTarget()
  globalThis.window = win
  globalThis.document = doc
  t.after(() => { delete globalThis.window; delete globalThis.document })
  t.mock.timers.enable({ apis: ['setTimeout'] })
  let now = 200, entries = 0
  t.mock.method(performance, 'now', () => now)
  const cancel = scheduleEntry(() => entries++)
  return { win, doc, cancel, count: () => entries, advance: ms => { now += ms } }
}

test('开启自动进入后问候按时结束，手动跳过后不再次触发', t => {
  const first = launch(t)
  t.mock.timers.tick(1500)
  assert.equal(first.count(), 0)
  first.cancel()
  t.mock.timers.tick(2000)
  first.win.dispatchEvent(new Event('focus'))
  assert.equal(first.count(), 0)
  let entries = 0
  scheduleEntry(() => entries++)
  t.mock.timers.tick(2300)
  assert.equal(entries, 1)
})

test('窗口恢复时补检查已过期的问候，不因提前聚焦而跳过或重置倒计时', t => {
  const page = launch(t)
  page.advance(1600)
  page.win.dispatchEvent(new Event('focus'))
  assert.equal(page.count(), 0)
  page.advance(600)
  page.doc.dispatchEvent(new Event('visibilitychange'))
  assert.equal(page.count(), 1)
  page.win.dispatchEvent(new Event('pageshow'))
  t.mock.timers.tick(3000)
  assert.equal(page.count(), 1)
})
