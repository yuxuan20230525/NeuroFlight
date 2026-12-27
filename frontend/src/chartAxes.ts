// Measure the final localized labels in the same CSS pixels and font as the canvas.
export function chartAxes(width: number, minY: number, maxY: number, measure: (text: string) => number) {
  const interval = (maxY - minY) / 4
  const digits = Math.max(2, Math.ceil(-Math.log10(interval)))
  const format = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: Math.min(12, digits) })
  const ticks = Array.from({ length: 5 }, (_, row) => {
    const value = row === 4 ? maxY : minY + interval * row
    return { value, text: digits > 12 ? value.toExponential(3) : format.format(value) }
  })
  const inset = 8, gap = 6, right = width - 12
  const widest = Math.ceil(Math.max(...ticks.map(tick => measure(tick.text))))
  // On exceptionally small canvases keep space for the graph and both X labels.
  const left = Math.min(inset + widest + gap, Math.floor(width / 2))
  return {
    ticks, left, right, labelX: left - gap, labelWidth: left - gap - inset,
    xLabelWidth: (right - left - gap) / 2,
  }
}

// Round only once, after CSS zoom and device scaling, including fractional pixels.
export function chartResolution(bounds: { width: number; height: number }, dpr: number) {
  return { width: Math.round(bounds.width * dpr), height: Math.round(bounds.height * dpr) }
}
