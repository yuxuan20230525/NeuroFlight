import { useEffect, useRef } from 'react'
import { basicSetup } from 'codemirror'
import { EditorView } from '@codemirror/view'
import { Compartment, EditorState } from '@codemirror/state'
import { python } from '@codemirror/lang-python'
import { json } from '@codemirror/lang-json'
import { cpp } from '@codemirror/lang-cpp'
import { yaml } from '@codemirror/lang-yaml'
import { openSearchPanel } from '@codemirror/search'
import { oneDark } from '@codemirror/theme-one-dark'
import { lineBreaks, type EditorTab } from './developerTools.ts'
import { t } from './i18n.ts'

function language(path: string) {
  const ext = path.split('.').at(-1)?.toLowerCase()
  if (ext === 'py') return python()
  if (ext === 'json') return json()
  if (ext === 'yaml' || ext === 'yml') return yaml()
  if (ext && ['c','cpp','cc','cxx','h','hpp'].includes(ext)) return cpp()
  return []
}

type Props = {
  tab: EditorTab; current: boolean; locate?: {line: number}; change: (text: string) => void; search: number
}

export function DeveloperEditor({ tab, current, locate, change, search }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const editor = useRef<EditorView | null>(null)
  const onChange = useRef(change)
  onChange.current = change
  const lastSearch = useRef(search)
  useEffect(() => {
    const theme = new Compartment()
    const colors = () => document.documentElement.dataset.theme === 'dark' ? oneDark : []
    const view = new EditorView({
      parent: host.current!,
      doc: tab.content,
      extensions: [
        basicSetup, language(tab.path), theme.of(colors()),
        EditorState.lineSeparator.of(lineBreaks(tab.content)),
        EditorView.contentAttributes.of({ 'aria-label': tab.path, spellcheck: 'false' }),
        EditorView.updateListener.of(update => {
          if (update.docChanged) onChange.current(update.state.sliceDoc())
        }),
        EditorState.phrases.of({
          'Find': t('查找'), 'next': t('下一个'), 'previous': t('上一个'), 'all': t('全部'),
          'match case': t('区分大小写'), 'regexp': t('正则表达式'), 'by word': t('全词'),
          'replace': t('替换'), 'replace all': t('全部替换'), 'Replace': t('替换'),
        }),
      ],
    })
    editor.current = view
    const observer = new MutationObserver(() => view.dispatch({effects: theme.reconfigure(colors())}))
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    return () => { observer.disconnect(); view.destroy(); editor.current = null }
  }, [tab.path])
  useEffect(() => {
    if (current && editor.current) {
      const view = editor.current
      view.requestMeasure()
      if (locate) {
        const anchor = view.state.doc.line(Math.min(Math.max(locate.line, 1), view.state.doc.lines)).from
        view.dispatch({selection: { anchor }, scrollIntoView: true})
      }
      view.focus()
    }
  }, [current, locate])
  useEffect(() => {
    if (current && lastSearch.current !== search && editor.current) openSearchPanel(editor.current)
    lastSearch.current = search
  }, [current, search])
  return <div className="dev-code" hidden={!current} ref={host} />
}
