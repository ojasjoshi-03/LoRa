import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const url=process.env.FEDALIGN_TEST_URL??'http://127.0.0.1:8765'
const browser=await chromium.launch({executablePath:process.env.FEDALIGN_CHROME??'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true})
const dir=new URL('../screenshots/m7-5/',import.meta.url)
await mkdir(dir,{recursive:true})
try {
  const original=await (await fetch(url+'/api/overview')).json()
  const page=await browser.newPage({viewport:{width:1366,height:768}})
  const errors=[]
  page.on('pageerror',error=>errors.push(error.message))
  page.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text())})
  page.on('response',res=>{if(res.status()>=400)errors.push(res.url()+' '+res.status())})
  const named=(role,name)=>page.getByRole(role,{name,exact:true})
  async function photo(file){
    await page.evaluate(()=>{document.activeElement?.blur();window.scrollTo(0,0)})
    await page.screenshot({path:fileURLToPath(new URL(file,dir)),fullPage:true,animations:'disabled'})
  }
  await page.goto(url+'/#experiments')
  await named('button','Actual-model execution').click()
  await named('combobox','Execution profile').selectOption('sft-fp32')
  const realPreflight=page.waitForResponse(r=>r.url().endsWith('/api/execution/preflight')&&r.request().method()==='POST')
  await named('button','Run preflight').click()
  const real=await (await realPreflight).json()
  assert.ok(real.configuration_valid && !real.ready && real.blocking_reasons.length)
  assert.ok(await named('button','Launch experiment').isDisabled())
  await photo('03-actual-model-preflight.png')
  console.log('Actual-model preflight blocked without a launch:',real.blocking_reasons)

  await named('button','Lightweight execution').click()
  await named('combobox','Execution profile').selectOption('synthetic-fp32')
  await page.getByLabel('rounds',{exact:true}).fill('4')
  await named('button','Run preflight').click()
  const launchCancelled=page.waitForResponse(r=>r.url().endsWith('/api/execution/jobs')&&r.request().method()==='POST')
  await named('button','Launch experiment').click()
  const first=await (await launchCancelled).json()
  const stop=page.waitForResponse(r=>r.url().endsWith('/cancel')&&r.request().method()==='POST')
  await named('button','Cancel job').click()
  assert.equal((await stop).status(),200)
  await page.getByLabel('Current job controls').getByText('cancelled',{exact:true}).waitFor({timeout:20000})
  console.log('Browser cancellation confirmed:',first.id)
  await page.getByLabel('rounds',{exact:true}).fill('2')
  await named('button','Run preflight').click()
  const launchCompleted=page.waitForResponse(r=>r.url().endsWith('/api/execution/jobs')&&r.request().method()==='POST')
  await named('button','Launch experiment').click()
  const second=await (await launchCompleted).json()
  assert.notEqual(first.id,second.id)
  await named('link','Open registered evidence').waitFor({timeout:90000})
  const stream=await (await fetch(url+'/api/execution/jobs/'+second.id+'/telemetry')).json()
  assert.equal(stream.events.length,2)
  assert.ok(stream.events.every(e=>e.event_type==='round_completed'&&e.recorded_optimizer_steps===0&&e.metrics.validation_loss===null))
  assert.ok(stream.events.every(e=>e.metrics.transmitted_uplink_bytes>0))
  await photo('01-experiment-completed.png')
  await named('link','Open registered evidence').click()
  await page.getByRole('heading',{name:'Evidence Vault',level:1}).waitFor()
  await page.getByLabel('Search runs').fill(second.id)
  assert.equal(await page.getByRole('row').count(),2)
  await photo('02-registered-synthetic-evidence.png')
  const evidence=await (await fetch(url+'/api/overview')).json()
  assert.equal(evidence.completed,original.completed)
  assert.equal(evidence.steps,original.steps)
  assert.deepEqual(evidence.comparison,original.comparison)
  assert.equal(evidence.runs.find(r=>r.id===second.id)?.source,'synthetic_simulation')
  assert.ok(!evidence.runs.some(r=>r.id===first.id))
  assert.deepEqual(errors,[])
  console.log('Completed synthetic job and registered evidence:',second.id,stream.events.map(e=>({
    round:e.round,clients:e.clients_completed,steps:e.recorded_optimizer_steps,bytes:e.metrics.transmitted_uplink_bytes,
  })))
}finally{await browser.close()}
