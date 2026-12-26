import { useEffect, useRef, useState } from 'react'
import { sessionToken } from './api.ts'
import { decodeSnapshot, isNewSnapshot, streamStatus } from './telemetry.ts'
import type { Snapshot, StreamStatus } from './telemetry.ts'

export function usePreview(enabled = true, session?: string | null) {
  const latest = useRef<Snapshot | null>(null)
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null)
  const [status, setStatus] = useState<StreamStatus>('connecting')

  useEffect(() => {
    if (session && latest.current?.session_id !== session) {
      latest.current = null
      setSnapshot(null)
    }
    if (!enabled) {
      latest.current = null
      setSnapshot(null)
      setStatus('offline')
      return
    }
    let socket: WebSocket | undefined
    let reconnect: ReturnType<typeof setTimeout> | undefined
    let firstSampleDeadline: ReturnType<typeof setTimeout> | undefined
    let connected = false
    let disposed = false
    let receivedAt = 0
    let attempts = 0

    function refreshStatus() {
      setStatus(streamStatus(connected, latest.current !== null, performance.now() - receivedAt))
    }

    function connect() {
      if (disposed) return
      const url = new URL('/api/preview/stream', window.location.href)
      const token = sessionToken(url.href)
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
      const connection = token ? new WebSocket(url, ['nf-v1', token]) : new WebSocket(url)
      let cursor: Snapshot | null = null
      socket = connection
      // A paused preview only sends a single sample. Bound the handshake, not the pause.
      firstSampleDeadline = setTimeout(() => connection.close(), 12_000)
      if (latest.current === null) setStatus('connecting')

      connection.onopen = () => {
        if (disposed || socket !== connection) return
        // A reconnect has to receive a fresh snapshot before displaying a live status.
        receivedAt = Number.NEGATIVE_INFINITY
        connected = true
        refreshStatus()
      }

      connection.onmessage = (event) => {
        if (disposed || socket !== connection) return
        const sample = decodeSnapshot(event.data)
        if (sample === null || (session && sample.session_id !== session) || (cursor !== null && cursor.session_id !== sample.session_id) ||
            !isNewSnapshot(cursor, sample)) return
        if (!cursor) clearTimeout(firstSampleDeadline)
        cursor = sample
        latest.current = sample
        setSnapshot(sample)
        receivedAt = performance.now()
        connected = true
        attempts = 0
        refreshStatus()
        if (connection.readyState === WebSocket.OPEN) connection.send(JSON.stringify({ ack: sample.sequence }))
      }

      connection.onerror = () => connection.close()
      connection.onclose = () => {
        if (disposed || socket !== connection) return
        clearTimeout(firstSampleDeadline)
        connected = false
        refreshStatus()
        const delay = 500 * 2 ** Math.min(attempts, 3)
        attempts += 1
        reconnect = setTimeout(connect, delay)
      }
    }

    connect()
    const freshnessCheck = setInterval(() => {
      if (latest.current !== null) refreshStatus()
    }, 200)

    return () => {
      disposed = true
      clearTimeout(firstSampleDeadline)
      clearTimeout(reconnect)
      clearInterval(freshnessCheck)
      if (socket) {
        socket.onclose = null
        socket.onerror = null
        socket.onmessage = null
        socket.onopen = null
        socket.close()
      }
    }
  }, [enabled, session])

  return { latest, snapshot, status }
}
