import assert from 'node:assert/strict'
import { test } from 'node:test'
import { chartAxes } from '../src/chartAxes.ts'

test('回报轴按含千位分隔符的实际刻度宽度留白，兼容负值和字体变化', () => {
  for (const advance of [6.02, 8.5]) {
    const measure = text => text.length * advance
    const axes = chartAxes(300, 6743.85, 7182.86, measure)
    assert.equal(axes.ticks.at(-1).text, '7,182.86')
    const signed = chartAxes(300, -12500.15, 7515, measure)
    assert.ok(signed.left > axes.left)
    for (const chart of [axes, signed]) {
      for (const { text } of chart.ticks) {
        assert.ok(chart.labelX - measure(text) >= 8)
        assert.ok(chart.labelWidth >= measure(text))
      }
    }
  }
})

test('毫米级误差纵轴刻度各不相同，极窄图表横纵刻度互不越界', () => {
  const axes = chartAxes(64, 0.001, 0.0014, text => text.length * 7)
  assert.equal(new Set(axes.ticks.map(t => t.text)).size, 5)
  assert.ok(axes.labelWidth > 0 && axes.labelX - axes.labelWidth > 0)
  assert.ok(axes.xLabelWidth > 0 && axes.left + 2 * axes.xLabelWidth < axes.right)
})
