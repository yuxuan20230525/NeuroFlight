import { useEffect, useState } from 'react'

class RequestError extends Error {
  readonly status: number

  constructor(detail: string, status: number) {
    super(detail)
    this.status = status
  }
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : '无法读取本机服务。'
}

export function sessionToken(path: string): string | undefined {
  if (typeof window === 'undefined' || new URL(path, window.location.href).origin !== window.location.origin) return
  return (window as Window & { __NF_TOKEN__?: string }).__NF_TOKEN__
}

async function request<T>(path: string, options: RequestInit, decode: (response: Response) => Promise<T>): Promise<T> {
  const token = sessionToken(path)
  const headers = new Headers(options.headers)
  if (token) headers.set('X-NeuroFlight-Session', token)
  const writing = options.method !== undefined && options.method !== 'GET'
  const timeout = new AbortController()
  // Keep the deadline active until the response body finishes. Only useApi polls, and only for GET.
  const signal = options.signal ? AbortSignal.any([timeout.signal, options.signal]) : timeout.signal
  const timer = setTimeout(() => timeout.abort(), writing ? 60_000 : 15_000)
  try {
    const response = await fetch(path, { ...options, headers, signal, redirect: 'error' })
    if (!response.ok) {
      const data = await response.json().catch(() => null)
      if (signal.aborted) throw signal.reason
      throw new RequestError(typeof data?.detail === 'string' ? data.detail : `操作失败（HTTP ${response.status}）。`, response.status)
    }
    return await decode(response)
  } catch (error) {
    if (options.signal?.aborted || error instanceof RequestError) throw error
    const detail = timeout.signal.aborted ? '本机工作站响应超时。' :
      error instanceof SyntaxError ? '本机工作站返回了无效数据。' : '无法连接本机工作站。'
    throw new Error(detail + (writing ? '请先刷新并核对操作结果，避免重复提交。' : '请检查后台服务。'))
  } finally {
    clearTimeout(timer)
  }
}

export async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  return request(path, { signal, cache: 'no-store' }, response => response.json())
}

function jsonBody(body: unknown, method = 'POST'): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

export async function post<T>(path: string, body: unknown = {}, signal?: AbortSignal): Promise<T> {
  return request(path, { ...jsonBody(body), signal }, response => response.json())
}

export async function patch<T>(path: string, body: unknown): Promise<T> {
  return request(path, jsonBody(body, 'PATCH'), response => response.json())
}

export async function remove(path: string): Promise<void> {
  await request(path, jsonBody({}, 'DELETE'), async response => { await response.text() })
}

export async function postText(path: string, body: unknown): Promise<string> {
  return request(path, jsonBody(body), response => response.text())
}

export function useApi<T>(url: string | null, interval?: number) {
  const [result, setResult] = useState<{ value: T | null; failure: unknown; url: string | null }>({
    url: null, value: null, failure: null,
  })
  const [revision, refresh] = useState(0)
  useEffect(() => {
    if (!url) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    const run = async () => {
      try {
        const value = await get<T>(url, controller.signal)
        if (!controller.signal.aborted) setResult({ url, value, failure: null })
      } catch (failure) {
        if (!controller.signal.aborted) setResult((state) => ({
          url, value: state.url === url ? state.value : null, failure,
        }))
      } finally {
        if (interval !== undefined && !controller.signal.aborted) timer = setTimeout(run, interval)
      }
    }
    void run()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [url, interval, revision])

  const failure = result.url === url ? result.failure : null
  return {
    value: result.url === url ? result.value : null,
    error: failure === null ? null : message(failure) + (result.value !== null ? '当前显示上次读取的数据。' : ''),
    errorStatus: failure instanceof RequestError ? failure.status : null,
    update: (value: T) => setResult({ url, value, failure: null }),
    reload: () => refresh((value) => value + 1),
  }
}

export function errorText(error: unknown): string {
  return message(error)
}
