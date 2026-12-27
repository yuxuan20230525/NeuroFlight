// Web views may suspend timeouts while minimized. Keep the original deadline on return.
export function scheduleEntry(enter: () => void) {
  const duration = 2100
  const deadline = performance.now() + duration
  function checkDeadline() {
    if (performance.now() >= deadline) finish()
  }
  function cancel() {
    clearTimeout(timer)
    document.removeEventListener('visibilitychange', checkDeadline)
    window.removeEventListener('pageshow', checkDeadline)
    window.removeEventListener('focus', checkDeadline)
  }
  function finish() {
    cancel()
    enter()
  }
  const timer = setTimeout(finish, duration)
  document.addEventListener('visibilitychange', checkDeadline)
  window.addEventListener('pageshow', checkDeadline)
  window.addEventListener('focus', checkDeadline)
  return cancel
}
