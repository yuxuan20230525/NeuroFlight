import { test } from 'node:test'
import assert from 'node:assert/strict'
import { modelOptions, activeOptions, modelLabel, testSeed } from '../src/previewOptions.ts'

const flight = {number: 12, run_id: 'run12', created_at: 1798252703, display_name: '测试飞行', kind: 'trajectory',
  presets:{ A:[], C:[{id:'race-fixed'}]}, best:{step:128}, latest:{step:256}}
const hover = { ...flight, number:1, kind:'hover', dimensions:19, latest:null, presets:{C:[]}}
const previous = { run_id:'run9', stage:'C', fixed_seed:0, selection:'latest', preset:'race-fixed',
  trajectory:{version:'unified-actor-v1'} }

test('编号和创建时间按北京时间显示，模型选优限于本实验', () => {
  assert.match(modelLabel(flight), /^#012.*2026\/12\/26 10:38.*测试飞行/)
  assert.match(modelLabel(hover), /^#001.*最佳悬停模型/)
  assert.equal(modelOptions(flight,'C').selection, 'best')
  assert.equal(modelOptions({...flight,best:null},'C').selection, 'latest')
  assert.equal(modelOptions(hover,'C').source, 'best')
  assert.equal(modelOptions(hover,'C').run_id, undefined)
})

test('切换模型时保留共同支持的场景、种子，不传入不兼容的试验任务', () => {
  const next = modelOptions(flight,'C',previous)
  assert.equal(next.seed, 0)
  assert.equal(next.preset,'race-fixed')
  assert.equal(next.run_id,'run12')
  assert.equal(modelOptions(flight,'A',previous).preset,undefined)
  assert.equal(modelOptions(hover,'C',previous).preset,undefined)
  const frozen = activeOptions(previous)
  assert.equal(frozen.reuse_model, true)
  assert.equal(frozen.route, undefined)
  assert.equal(frozen.seed,0)
  const legacy = activeOptions({...previous,preset:null,trajectory:{version:'trajectory-v1'},baseline:true,max_episode_steps:900})
  assert.equal(legacy.run_id,undefined)
  assert.equal(legacy.route.max_episode_steps,900)
})

test('冻结使用当前回合或显式给定的合法 uint32 种子', () => {
  assert.equal(testSeed('',0),0)
  assert.equal(testSeed('0',23),0)
  assert.equal(testSeed('4294967295'),4294967295)
  for(const bad of ['', '1.5','-1','4294967296','NaN']) assert.throws(()=>testSeed(bad))
})
