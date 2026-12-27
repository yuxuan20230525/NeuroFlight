import { useEffect, useRef, useState } from 'react'
import { Terminal } from '@xterm/xterm'
import { FitAddon } from '@xterm/addon-fit'
import '@xterm/xterm/css/xterm.css'
import { sessionToken } from './api.ts'
import { base, inputFrames, scriptError, type ConsoleTab } from './developerTools.ts'
import { t } from './i18n.ts'

type Props = {
  tab: ConsoleTab; path: string; current: boolean; jump: (path: string, line: number) => void
  done: () => void
}
export default function DeveloperTerminal({ tab, path, current, jump, done }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const terminal = useRef<Terminal | null>(null)
  const finish = useRef(done)
  finish.current = done
  const [issue, setIssue] = useState<ReturnType<typeof scriptError>>()
  useEffect(() => {
    const node = host.current!
    const colors = () => document.documentElement.dataset.theme === 'dark'
      ? {background:'#17171d', foreground:'#f6f3ff', cursor:'#bda7ff', selectionBackground:'#543395'}
      : {background:'#ffffff', foreground:'#17141d', cursor:'#602ad3', selectionBackground:'#e0d1ff',
          magenta:'#7525cd', green:'#166534', yellow:'#915900', cyan:'#046078'}
    const font = () => parseFloat(getComputedStyle(node).getPropertyValue('--editor-font-size')) || 14
    const tty = new Terminal({
      theme: colors(), cursorBlink: true, fontFamily: 'DejaVu Sans Mono, monospace', fontSize: font(),
      scrollback: 3000, linkHandler: {activate: () => {}}, allowProposedApi: false,
    })
    terminal.current = tty
    const fit = new FitAddon()
    tty.loadAddon(fit)
    tty.open(node)
    fit.fit()
    tty.focus()
    const url = new URL(base + '/terminal', location.origin)
    url.protocol = 'ws:'
    const socket = new WebSocket(url, ['nf-v1', sessionToken(base)!])
    socket.binaryType = 'arraybuffer'
    let alive = true, ended = false, trace = ''
    const decoder = new TextDecoder()
    function close(label: string) {
      if (alive && !ended) {
        ended = true
        tty.options.disableStdin = true
        tty.writeln('\r\n[' + label + ']')
        if (tab.script) setIssue(scriptError(trace, path))
        finish.current()
      }
    }
    socket.onopen = () => {
      if (!alive) { socket.close(); return }
      const { project, python, script, hash } = tab
      socket.send(JSON.stringify({project, python, script, hash, cols: tty.cols, rows: tty.rows}))
    }
    socket.onmessage = e => {
      if (!alive) return
      if (typeof e.data === 'string') {
        const result = JSON.parse(e.data)
        close(t('进程退出') + ' · ' + (result.exit ?? '—'))
        return
      }
      const data = new Uint8Array(e.data)
      if (tab.script) trace = (trace + decoder.decode(data, {stream: true})).slice(-8192)
      tty.write(data)
    }
    socket.onclose = () => close(t('终端已断开，请检查项目、脚本与会话'))
    tty.onData(text => {
      if (socket.readyState === WebSocket.OPEN)
        for (const packet of inputFrames(text)) socket.send(packet)
    })
    tty.onResize(({rows, cols}) => {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({rows, cols}))
    })
    tty.attachCustomKeyEventHandler(event => {
      if (event.ctrlKey && event.shiftKey && event.code === 'KeyC' && tty.hasSelection()) {
        if (event.type === 'keydown') {
          if (navigator.clipboard) void navigator.clipboard.writeText(tty.getSelection()).catch(() => document.execCommand('copy'))
          else document.execCommand('copy')
        }
        return false
      }
      if (event.ctrlKey && event.shiftKey && event.code === 'KeyV') return false
      return true
    })
    function resize() {
      if (node.clientWidth > 0 && node.clientHeight > 0) fit.fit()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(node)
    const themeChange = new MutationObserver(() => {
      tty.options.theme = colors()
      tty.options.fontSize = font()
      resize()
    })
    themeChange.observe(document.documentElement, {attributes: true, attributeFilter:['data-theme','style']})
    return () => {
      alive = false
      observer.disconnect()
      themeChange.disconnect()
      socket.close()
      tty.dispose()
      terminal.current = null
    }
  }, [tab, path])
  useEffect(() => { if (current) terminal.current?.focus() }, [current])
  return <div className="dev-console-body" hidden={!current}>
    {issue && <button className="dev-trace" onClick={() => jump(issue.path, issue.line)}>
      {t('定位错误')} · {issue.path} · {issue.line}</button>}
    <div ref={host} className="dev-console-view" />
  </div>
}
