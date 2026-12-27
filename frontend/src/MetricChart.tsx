import { t, tr } from './i18n.ts'
import { useLayoutEffect, useRef, useState } from 'react'
import { subscribeDisplay } from './preferences.ts'
import { chartAxes, chartResolution } from './chartAxes.ts'

export type Point = { x: number; y: number; segment: string }

export type ChartMarker = { x: number; label: string; segment?: string }

export function MetricChart({ series, label, color, xDomain, yDomain, reference, dots,
  markers = [], unit }: {
  series: Point[]; label: string; color?: string; xDomain?: [number, number]; yDomain?: [number, number]
  reference?: number; dots?: boolean; markers?: ChartMarker[]; unit?: string
}) {
  const chart = useRef<HTMLCanvasElement>(null)
  const [hover, setHover] = useState<Point | null>(null)
  const plot = useRef<{ left: number; right: number; minX: number; maxX: number } | null>(null)
  useLayoutEffect(() => {
    const canvas = chart.current
    if (canvas === null || series.length === 0) return
    function paint() {
      if (canvas === null) return
      const width = canvas.clientWidth
      const height = canvas.clientHeight
      if (width < 64 || height < 64) return
      // Layout uses unzoomed CSS units. The displayed content box includes app zoom.
      const pixels = chartResolution(canvas.getBoundingClientRect(), window.devicePixelRatio || 1)
      if (!pixels.width || !pixels.height) return
      if (canvas.width !== pixels.width) canvas.width = pixels.width
      if (canvas.height !== pixels.height) canvas.height = pixels.height
      const context = canvas.getContext('2d')
      if (!context) return
      context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0)
      context.clearRect(0, 0, width, height)
      let minX = Number.POSITIVE_INFINITY, maxX = Number.NEGATIVE_INFINITY
      let minY = Number.POSITIVE_INFINITY, maxY = Number.NEGATIVE_INFINITY
      for (const point of series) {
        minX = Math.min(minX, point.x)
        maxX = Math.max(maxX, point.x)
        minY = Math.min(minY, point.y)
        maxY = Math.max(maxY, point.y)
      }
      if (xDomain) [minX, maxX] = xDomain
      if (yDomain) [minY, maxY] = yDomain
      if (reference !== undefined) {
        minY = Math.min(minY, reference)
        maxY = Math.max(maxY, reference)
      }
      if (maxX === minX) maxX += 1
      if (maxY === minY) {
        const margin = Math.max(Math.abs(maxY) * 0.1, 1)
        minY -= margin
        maxY += margin
      }
      const fontSize = Math.max(12, Math.round(parseFloat(getComputedStyle(document.documentElement).fontSize) * .85))
      context.font = fontSize + 'px monospace'
      const axes = chartAxes(width, minY, maxY, text => context.measureText(text).width)
      const graph = { left: axes.left, right: axes.right, top: fontSize / 2 + 5, bottom: height - fontSize * 1.5 - 6 }
      plot.current = { left: graph.left, right: graph.right, minX, maxX }
      const theme = getComputedStyle(canvas)
      const accent = color ?? theme.getPropertyValue('--accent').trim()
      const px = (x: number) => graph.left + (graph.right - graph.left) * (x - minX) / (maxX - minX)
      const py = (y: number) => graph.bottom - (graph.bottom - graph.top) * (y - minY) / (maxY - minY)
      context.textBaseline = 'middle'
      context.textAlign = 'right'
      context.fillStyle = theme.getPropertyValue('--muted').trim()
      context.strokeStyle = theme.getPropertyValue('--line').trim()
      context.lineWidth = 1
      for (const { value, text } of axes.ticks) {
        context.beginPath()
        context.moveTo(graph.left, py(value))
        context.lineTo(graph.right, py(value))
        context.stroke()
        context.fillText(text, axes.labelX, py(value), axes.labelWidth)
      }
      context.textAlign = 'left'
      context.fillText(minX.toLocaleString('zh-CN', { maximumFractionDigits: 1 }), graph.left, height - fontSize / 2 - 3, axes.xLabelWidth)
      context.textAlign = 'right'
      context.fillText(maxX.toLocaleString('zh-CN', { maximumFractionDigits: 1 }), graph.right, height - fontSize / 2 - 3, axes.xLabelWidth)
      if (reference !== undefined) {
        context.save()
        context.strokeStyle = '#94620a'
        context.setLineDash([5, 4])
        context.beginPath()
        context.moveTo(graph.left, py(reference))
        context.lineTo(graph.right, py(reference))
        context.stroke()
        context.restore()
      }
      context.save()
      context.beginPath()
      context.rect(graph.left, graph.top, graph.right - graph.left, graph.bottom - graph.top)
      context.clip()
      for (const mark of markers) {
        if (mark.x < minX || mark.x > maxX) continue
        context.strokeStyle = accent
        context.globalAlpha = .45
        context.setLineDash([3, 3])
        context.beginPath()
        context.moveTo(px(mark.x), graph.top)
        context.lineTo(px(mark.x), graph.bottom)
        context.stroke()
      }
      context.setLineDash([])
      context.globalAlpha = 1
      context.strokeStyle = accent
      context.fillStyle = accent
      context.lineWidth = 1.75
      context.lineJoin = 'round'
      context.lineCap = 'round'
      if (!dots) {
        let segment: string | null = null
        for (const point of series) {
          const x = px(point.x), y = py(point.y)
          if (point.segment !== segment) {
            if (segment !== null) context.stroke()
            context.beginPath()
            context.moveTo(x, y)
            segment = point.segment
          } else {
            context.lineTo(x, y)
          }
        }
        context.stroke()
      }
      for (const point of dots ? series : series.slice(-1)) {
        context.beginPath()
        context.arc(px(point.x), py(point.y), 3, 0, 2 * Math.PI)
        context.fill()
      }
      context.restore()
    }
    const observer = new ResizeObserver(paint)
    observer.observe(canvas)
    paint()
    const unsubscribe = subscribeDisplay(paint)
    // Changing monitors may change DPR without changing the logical size.
    let resolution = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
    function onResolutionChange() {
      resolution.removeEventListener('change', onResolutionChange)
      resolution = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
      resolution.addEventListener('change', onResolutionChange)
      paint()
    }
    resolution.addEventListener('change', onResolutionChange)
    return () => {
      resolution.removeEventListener('change', onResolutionChange)
      unsubscribe()
      observer.disconnect()
    }
  }, [series, color, xDomain, yDomain, reference, dots, markers])

  const currentCourse = hover && markers.filter(mark => mark.x <= hover.x && mark.label.includes('阶段')).at(-1)
  return series.length > 0
    ? <div className="chart-plot">
      <canvas className="metric-chart" ref={chart} role="img" aria-label={tr(label)}
        onPointerLeave={() => setHover(null)}
        onPointerMove={event => {
          if (!plot.current) return
          const { left, right, minX, maxX } = plot.current
          const bounds = event.currentTarget.getBoundingClientRect()
          const at = (event.clientX - bounds.left) * event.currentTarget.clientWidth / bounds.width
          const x = minX + (maxX - minX) * (at - left) / (right - left)
          setHover(series.reduce((closest, point) => Math.abs(point.x - x) < Math.abs(closest.x - x) ? point : closest))
        }} />
      {hover && <output className="chart-hover">
        {hover.x.toLocaleString('zh-CN', {maximumFractionDigits: 1})}
        {' · '}{hover.y.toLocaleString('zh-CN', {maximumFractionDigits: 4})} {tr(unit)}
        {currentCourse && ' · ' + currentCourse.label}
      </output>}
    </div>
    : <div className="empty-chart">{t("暂无")}{tr(label)}{t("记录")}</div>
}
