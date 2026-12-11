import assert from 'node:assert/strict'
import test from 'node:test'
import {responseDiff,summarizeResponses} from '../src/response-diff.ts'

test('diff preserves exact text on both sides and marks edits',()=>{
  for(const [a,b] of [['One idea.\n\nReuse it.','Two ideas.\n\nReuse it.'],['','🙂'],['Text','Text']]){
    const [left,right]=responseDiff(a,b)
    assert.equal(left.map(row=>row.text).join(''),a)
    assert.equal(right.map(row=>row.text).join(''),b)
    assert.equal([...left,...right].some(row=>row.changed),a!==b)
  }
})

test('comparison counts respond to actual text and absent pairs',()=>{
  const prompts=[{id:'one'}]
  const responses=['m2-sft','m7-sft','m7-dpo-fp32','m7-dpo-adaptive'].map(checkpoint_id=>({checkpoint_id,prompt_id:'one',response:'a'}))
  assert.equal(summarizeResponses(prompts,responses).agreement.equal,1)
  responses.at(-1).response='different'
  const summary=summarizeResponses(prompts,responses)
  assert.equal(summary.dpoAdaptive.changed,1)
  assert.equal(summary.agreement.equal,0)
  assert.equal(summarizeResponses(prompts,responses.slice(0,3)).agreement,null)
})
