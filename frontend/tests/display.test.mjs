import assert from 'node:assert/strict'
import test from 'node:test'
import { choiceFields, cleanName, stepZoom, normalizePreferences, defaults, shortcutError } from '../src/preferences.ts'
import { t, selectLanguage } from '../src/i18n.ts'

test('zoom steps are bounded, resettable and keep old preferences', () => {
  for(const z of choiceFields.zoom) assert.equal(stepZoom(z,0),100)
  assert.equal(stepZoom(50,-1),50)
  assert.equal(stepZoom(200,1),200)
  assert.equal(stepZoom(150,-1),125)
  assert.equal(normalizePreferences({zoom:150}).zoom,150)
  assert.equal(normalizePreferences({zoom:0}).zoom,100)
  assert.ok(shortcutError({...defaults.shortcuts,settings:'Ctrl+0'}))
})
test('interface, editor and profile values normalize independently',()=>{
  const p=normalizePreferences({nickname:'  Ada  ',fontSize:22,editorFontSize:13,language:'en',fontFamily:'serif'})
  assert.deepEqual([p.nickname,p.fontSize,p.editorFontSize,p.language,p.fontFamily],['Ada',22,13,'en','serif'])
  assert.equal(cleanName('  \u0000\n'), '')
  assert.equal(cleanName('名'.repeat(40)).length,32)
})
test('language switches preserve task IDs and unknown text',()=>{
  assert.equal(selectLanguage('system','zh-CN'),'zh-CN')
  assert.equal(t('训练中心'),'训练中心')
  assert.equal(selectLanguage('system','en-US'),'en')
  assert.equal(t('训练中心'),'Training')
  assert.equal(t('保存设置'),'Save settings')
  assert.equal(t('V7.1'),'V7.1')
  assert.equal(t('实验专用名称007'),'实验专用名称007')
})
