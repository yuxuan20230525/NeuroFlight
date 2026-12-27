export type EditorTab = { path: string; hash: string; content: string; saved: string }
export type Project = { project: string | null; path: string; interpreters: Record<string,string>; layout: { tree:boolean; height:number } }
export type ConsoleTab = {
  id: number; project: string; python: string; script?: string; hash?: string
}
export const base = '/api/desktop/developer'

export function scriptError(output: string, root: string) {
  const traces = [...output.matchAll(/File "([^"\r\n]+)", line (\d+)/g)].reverse()
  const nested = traces.find(m => m[1].startsWith(root + '/') && !m[1].includes('/../'))
  return nested && {path: nested[1].slice(root.length + 1), line: Number(nested[2])}
}

export function candidateName(path: string) {
  return path.split('/').at(-1) ?? path
}

export function lineBreaks(content: string) {
  return content.includes('\r\n') ? '\r\n' : '\n'
}

// Keep pasted Unicode text on code point boundaries and below the 4 KiB WS frame cap.
export function *inputFrames(text: string) {
  let chunk = ''
  for (const point of text) {
    chunk += point
    if (chunk.length >= 512) {
      yield JSON.stringify({input: chunk})
      chunk = ''
    }
  }
  if (chunk) yield JSON.stringify({input: chunk})
}
