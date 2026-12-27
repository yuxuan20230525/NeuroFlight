import test from 'node:test'
import assert from 'node:assert/strict'
import { candidateName, inputFrames, lineBreaks, scriptError } from '../src/developerTools.ts'

test('extract the most recent traceback frame inside the active project', () => {
  const output = '  File "/tmp/demo/run.py", line 2\n  File "/tmp/demo/例子/a.py", line 8\n  File "/tmp/demo2/other.py", line 10\n'
  assert.deepEqual(scriptError(output,'/tmp/demo'), {path:'例子/a.py',line:8})
  assert.equal(scriptError(output,'/etc'), undefined)
  assert.equal(candidateName('例子/a.py'), 'a.py')
  assert.equal(lineBreaks('a\r\nb'), '\r\n')
})

test('terminal paste keeps non-ASCII code points and sends bounded JSON frames', () => {
  const text = 'a'.repeat(511) + '🛸' + '\x03\t\0"\n'.repeat(3000)
  const packets = [...inputFrames(text)]
  for (const packet of packets) assert.ok(Buffer.byteLength(packet) < 4096)
  assert.ok(JSON.parse(packets[0]).input.endsWith('🛸'))
  assert.equal(packets.map(s => JSON.parse(s).input).join(''), text)
})
