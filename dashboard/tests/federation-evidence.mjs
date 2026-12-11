import test from 'node:test'
import assert from 'node:assert/strict'
import {processedExamples,weightedDelta} from '../src/federation-evidence.ts'

test('keeps a real zero, rejects missing values, and distinguishes transport-only jobs',()=>{
  assert.equal(processedExamples('dpo','completed',1,{a:0},'a').label,'0')
  assert.equal(processedExamples('dpo','completed',1,{a:1},'a').label,'1')
  assert.equal(processedExamples('sft','failed',null,null,'a').label,'Unavailable')
  assert.match(processedExamples('sft','completed',1,{},'a').reason,/does not report/)
  assert.equal(processedExamples('simulation','completed',2,null,'a').label,'Not applicable')
})

test('normalizes weights and adds the aggregated delta',()=>{
  assert.deepEqual(weightedDelta(10,[1,2],[8,12]),{delta:1.6,updated:11.6})
  assert.equal(weightedDelta(10,[1],[0]),null)
})
