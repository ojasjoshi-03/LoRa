import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir, readFile, readdir } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const url = process.env.FEDALIGN_TEST_URL ?? 'http://127.0.0.1:8765'
const browser = await chromium.launch({
  executablePath: process.env.FEDALIGN_CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless:true,
})
const screenshots = new URL('../screenshots/m7-3b/',import.meta.url)
await mkdir(screenshots,{recursive:true})
try {
  const request=await fetch(url+'/api/overview')
  assert.equal(request.status,200)
  const actual=await request.json()
  assert.ok(actual.comparison && actual.runs.length)
  const rejected = await fetch(url+'/api/experiments/'+encodeURIComponent(actual.runs[0].id)+'/artifacts/private.env')
  assert.equal(rejected.status,404)
  const startup=await browser.newPage()
  let startupRequests=0
  await startup.route('**/api/overview',route=>{
    startupRequests+=1
    return startupRequests===1?route.abort('connectionrefused'):route.continue()
  })
  await startup.goto(url)
  await startup.getByRole('heading',{name:'Command Center',exact:true,level:1}).waitFor()
  assert.equal(startupRequests,2)
  await startup.close()
  const page=await browser.newPage({viewport:{width:1366,height:768},acceptDownloads:true})
  const errors=[]
  const external=[]
  page.on('pageerror',error=>errors.push(error.message))
  page.on('console',message=>{if(message.type()==='error') errors.push(message.text())})
  page.on('requestfailed',request=>{
    const attachment=(request.url().includes('/artifacts/')||request.url().endsWith('/download')) && request.failure()?.errorText==='net::ERR_ABORTED'
    const path=new URL(request.url()).pathname
    const navigationAbort=['/api/inference','/api/objectives'].includes(path) && request.failure()?.errorText==='net::ERR_ABORTED'
    if(!attachment&&!navigationAbort) errors.push(request.url()+' '+request.failure()?.errorText)
  })
  page.on('response',response=>{if(response.status()>=400) errors.push(response.url()+' '+response.status())})
  page.on('request',request=>{if(!request.url().startsWith(url)) external.push(request.url())})
  await page.route('**/*',route=>new URL(route.request().url()).origin===new URL(url).origin?route.continue():route.abort())
  async function visit(hash, heading){
    await page.goto(url+'/#'+hash)
    await page.getByRole('heading',{name:heading,exact:true,level:1}).waitFor()
  }
  async function photo(name){
    if(process.env.FEDALIGN_SKIP_SCREENSHOTS==='1')return
    await page.evaluate(()=>{document.activeElement?.blur();window.scrollTo(0,0)})
    await page.screenshot({path:fileURLToPath(new URL(name,screenshots)),animations:'disabled',fullPage:true})
  }
  await visit('command','Command Center')
  await page.evaluate(()=>document.fonts.ready)
  await page.getByText('Secure aggregation',{exact:true}).waitFor()
  assert.match(await page.getByTestId('reduction').innerText(),new RegExp(actual.comparison.reduction.toFixed(2)))
  await photo('01-command-dark-1366.png')
  await page.getByRole('button',{name:'Switch to light theme'}).click()
  await page.reload()
  await page.getByRole('heading',{name:'Command Center',level:1}).waitFor()
  assert.equal(await page.locator('html').getAttribute('data-theme'),'light')
  await photo('02-command-light-1366.png')
  await page.getByRole('button',{name:'Switch to dark theme'}).click()
  await page.setViewportSize({width:1920,height:1080})
  await page.getByRole('button',{name:'Research mode'}).click()
  await page.reload()
  await page.getByRole('heading',{name:'Command Center',level:1}).waitFor()
  assert.equal(await page.getByRole('button',{name:'Presentation mode'}).getAttribute('aria-pressed'),'true')
  assert.equal(await page.getByRole('heading',{name:'Experiment portfolio'}).count(),0)
  await photo('03-command-presentation-1920.png')
  await page.getByRole('link',{name:/Next · Federation Explorer/}).click()
  await page.getByRole('heading',{name:'Federation Explorer',level:1}).waitFor()
  await page.keyboard.press('Alt+ArrowLeft')
  await page.getByRole('heading',{name:'Command Center',level:1}).waitFor()
  await page.getByRole('button',{name:'Presentation mode'}).click()
  await page.setViewportSize({width:1366,height:768})
  const routes=[['federation','Federation Explorer'],['alignment','Alignment Laboratory'],['compression','Compression Laboratory'],
    ['privacy','Privacy Laboratory'],['experiments','Experiment Studio'],['evidence','Evidence Vault']]
  for(const [hash,label] of routes){
    await page.getByRole('navigation').getByRole('link',{name:label}).click()
    await page.getByRole('heading',{name:label,exact:true,level:1}).waitFor()
    assert.equal(new URL(page.url()).hash,'#'+hash)
    if(hash==='federation'){
      await page.getByRole('button',{name:'Zoom in'}).click()
      await page.getByText('120%',{exact:true}).waitFor()
      await page.getByRole('button',{name:'Reset view'}).click()
      await page.getByTestId('client-node').first().click()
      await page.locator('.graph-inspector').getByText('Normalized weight',{exact:true}).waitFor()
      await photo('04-federation-1366.png')
    }
    if(hash==='alignment'){
      await page.getByRole('heading',{name:'Low-rank adapter'}).waitFor()
      await page.getByRole('button',{name:/Low-rank output matrix/}).click()
      await page.getByText(/^Tensor schema · /).click()
      await page.getByLabel('Filter tensors').fill('v_proj')
      await photo('06-alignment-lora.png')
      for(const mode of ['SFT','DPO']){
        await page.getByRole('button',{name:mode,exact:true}).click()
        await page.getByRole('group',{name:'Recorded loss points by round'}).getByRole('button').last().click()
        await photo('06-alignment-'+mode.toLowerCase()+'.png')
      }
    }
    if(hash==='compression'){
      const matrix=page.getByLabel('Synthetic tensors')
      await matrix.fill('1, 2')
      await page.getByRole('button',{name:'Compute',exact:true}).click()
      await page.getByRole('alert').getByText('Enter two to six tensor rows.').waitFor()
      await page.getByRole('button',{name:'Reset',exact:true}).click()
      await page.getByRole('button',{name:'Compute',exact:true}).click()
      await page.getByText('Verified adaptive codec',{exact:true}).waitFor({timeout:45000})
      await page.getByText('Adaptive serialized bytes',{exact:true}).waitFor()
      await photo('07-compression-sandbox.png')
    }
    if(hash==='privacy'){
      await page.getByText('Controlled privacy fixture',{exact:true}).waitFor()
      for(const [mode,label] of [['Clipping','Clipped norm'],['Gaussian noise','Sample deviation'],
        ['Weighted masking','Cancellation error'],['Conditional accounting','Conditional epsilon']]){
        await page.getByRole('button',{name:mode,exact:true}).click()
        await page.getByRole('button',{name:mode==='Gaussian noise'?'Sample noise':'Compute',exact:true}).click()
        await page.getByText(label,{exact:true}).waitFor()
      }
      await photo('08-privacy-workbench.png')
    }
    if(hash==='experiments'){
      await page.getByRole('button',{name:'Inspect host'}).click()
      await page.getByText('Logical CPUs',{exact:true}).waitFor()
      await page.getByRole('button',{name:'Next event'}).click()
      await page.getByRole('button',{name:/round completed/}).getAttribute('aria-pressed').then(v=>assert.equal(v,'true'))
      await page.getByRole('button',{name:'Previous event'}).click()
      await page.getByLabel('Playback speed').selectOption('4')
      await page.getByRole('button',{name:'Play',exact:true}).click()
      await page.getByRole('button',{name:/round completed/,pressed:true}).waitFor()
      await photo('09-experiment-replay.png')
      await page.getByRole('button',{name:'Actual-model execution'}).click()
      await page.getByRole('heading',{name:'Actual-model profiles'}).waitFor()
      await page.getByRole('combobox',{name:'Execution profile'}).selectOption('sft-fp32')
      const preflight=page.waitForResponse(response=>response.url().endsWith('/api/execution/preflight'))
      await page.getByRole('button',{name:'Run preflight'}).click()
      const blocked=await (await preflight).json()
      assert.equal(blocked.ready,false)
      assert.ok(blocked.blocking_reasons.length)
      assert.ok(await page.getByRole('button',{name:'Launch experiment'}).isDisabled())
    }
    if(hash==='evidence'){
      await page.getByLabel('Status',{exact:true}).selectOption('failed')
      await page.getByText('Recorded failure',{exact:false}).waitFor()
      await page.getByLabel('Status',{exact:true}).selectOption('')
      await photo('05-evidence-vault-1366.png')
    }
  }
  const download = page.waitForEvent('download')
  await page.getByRole('link',{name:'Download events',exact:true}).click()
  assert.ok((await download).suggestedFilename().endsWith('-events.json'))
  const comparisons=await (await fetch(url+'/api/inference')).json()
  const longer=comparisons.studies.find(study=>study.id==='m8-checkpoints-96')
  await page.goto(url+'/#alignment/playground')
  await page.getByRole('heading',{name:'Alignment Playground',exact:true}).waitFor()
  const recordedResponse=page.getByTestId('recorded-response')
  await recordedResponse.first().waitFor()
  assert.equal(await page.getByRole('combobox',{name:'Comparison'}).inputValue(),longer.id)
  await page.getByRole('button',{name:'Unit conversion',exact:true}).click()
  await page.getByText(/correct answer is 0.75 litres/).waitFor()
  await page.getByRole('button',{name:'FP32 vs adaptive',exact:true}).click()
  await page.getByText('Exact match',{exact:true}).waitFor()
  for(const id of ['m8-checkpoints','m8-checkpoints-96']){
    await page.getByRole('combobox',{name:'Comparison'}).selectOption(id)
    await page.getByText('Generation provenance',{exact:true}).click()
    const incoming=page.waitForEvent('download')
    await page.getByRole('link',{name:'Download approved export'}).click()
    const file=await incoming
    assert.equal(createHash('sha256').update(await readFile(await file.path())).digest('hex'),
      comparisons.studies.find(study=>study.id===id).artifact_sha256)
  }
  await visit('federation/scenario','Federation Explorer')
  await page.getByLabel('Institution stages').getByRole('button',{name:'Compare responses',exact:true}).click()
  await page.getByRole('link',{name:'Compare model responses',exact:true}).click()
  await recordedResponse.first().waitFor()
  await page.getByRole('button',{name:'Collapse navigation'}).click()
  await page.reload()
  assert.ok(await page.locator('.shell.collapsed').count())
  await page.getByRole('button',{name:'Expand navigation'}).click()
  await page.setViewportSize({width:390,height:844})
  await page.getByRole('button',{name:'Open navigation'}).click()
  await page.getByRole('navigation').getByRole('link',{name:'Command Center'}).click()
  await page.getByRole('heading',{name:'Command Center',level:1}).waitFor()
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  assert.deepEqual(errors,[])
  assert.deepEqual(external,[])
  console.log('Browser actual: API, all seven routes, screenshots, source downloads, persistence, responsive layout and offline assets passed.')
  await page.close()

  const isolated=await browser.newPage({viewport:{width:1366,height:768}})
  const changed=structuredClone(actual)
  changed.comparison={...changed.comparison,fp32_bytes:8000,adaptive_bytes:2000,ratio:4,reduction:75}
  changed.steps=13
  changed.completed=4
  const run=changed.runs.find(item=>item.status==='completed')
  const extra=structuredClone(run)
  extra.id='isolated-synthetic';extra.source='synthetic_simulation'
  changed.runs.push(extra)
  run.config.expected_roster=['delta','echo','foxtrot']
  run.config.aggregation_weights={delta:4,echo:7,foxtrot:9}
  run.config.assigned_examples={delta:4,echo:7,foxtrot:9}
  run.events.at(-1).metrics.validation_loss=0.8125
  run.events.at(-1).held_out.reward_margin=null
  run.steps=7
  let failure=false
  let response=changed
  await isolated.route('**/api/overview',r=>failure?r.fulfill({status:503}):r.fulfill({json:response}))
  await isolated.goto(url)
  assert.equal((await isolated.getByTestId('reduction').innerText()).replace(/\s/g,''),'75%')
  assert.equal(await isolated.getByTestId('ratio').innerText(),'4×')
  assert.equal(await isolated.getByTestId('bar-adaptive').evaluate(el=>el.style.width),'25%')
  await isolated.locator('.run-overview strong').filter({hasText:/^13$/}).waitFor()
  await isolated.locator('.run-overview strong').filter({hasText:/^4$/}).waitFor()
  await isolated.goto(url+'/#federation/'+encodeURIComponent(run.id))
  await isolated.getByTestId('client-node').filter({hasText:'foxtrot'}).waitFor()
  assert.equal(await isolated.getByTestId('client-node').count(),3)
  await isolated.getByText('9',{exact:true}).last().waitFor()
  await isolated.goto(url+'/#alignment')
  await isolated.getByRole('button',{name:run.config.training_method.toUpperCase(),exact:true}).click()
  await isolated.getByRole('cell',{name:'0.8125',exact:true}).waitFor()
  await isolated.getByRole('group',{name:'Recorded loss points by round'}).getByRole('button',{name:/loss 0\.8125/}).waitFor()
  await isolated.getByText('Unavailable',{exact:true}).first().waitFor()
  await isolated.goto(url+'/#evidence/'+encodeURIComponent(run.id))
  await isolated.getByText('7 validated optimizer steps',{exact:true}).waitFor()
  await isolated.getByRole('row').filter({hasText:'isolated-synthetic'}).getByRole('cell',{name:'Synthetic simulation',exact:true}).waitFor()
  const changedInference=structuredClone(comparisons)
  const inferenceStudy=changedInference.studies.find(study=>study.id==='m8-checkpoints-96')
  const answer=inferenceStudy.responses.find(item=>item.prompt_id==='notebook-reuse'&&item.checkpoint_id==='m7-dpo-adaptive')
  answer.response=inferenceStudy.responses.find(item=>item.prompt_id==='notebook-reuse'&&item.checkpoint_id==='m2-sft').response
  answer.generated_token_count=45
  await isolated.route('**/api/inference',route=>route.fulfill({json:changedInference}))
  await isolated.goto(url+'/#alignment/playground')
  await isolated.getByText('Exact match',{exact:true}).waitFor()
  await isolated.getByText('45 tokens · limit 96',{exact:true}).waitFor()
  assert.equal(await isolated.getByTestId('dpo-changed').innerText(),'2/3')
  assert.equal(await isolated.getByTestId('dpo-agreement').innerText(),'2/3')
  assert.equal(await isolated.getByText(/brings in paper mache/).count(),0)
  response={...changed,comparison:null,runs:[],completed:0,steps:0,fixture:null}
  await isolated.goto(url+'/#command');await isolated.reload()
  await isolated.getByText('Comparable DPO transport measurements are unavailable.').waitFor()
  assert.equal(await isolated.getByTestId('reduction').count(),0)
  failure=true
  await isolated.reload()
  await isolated.getByRole('alert').getByRole('heading',{name:'Evidence API unavailable'}).waitFor()
  assert.equal(await isolated.getByTestId('reduction').count(),0)
  console.log('Browser mutations: payload ratio, bars, KPIs, topology, loss, steps, nulls, discovery, sources and API outage passed.')
  const sourceFiles=(await readdir(new URL('../src/',import.meta.url))).filter(name=>/\.tsx?$/.test(name))
  for(const name of sourceFiles){
    const source=await readFile(new URL('../src/'+name,import.meta.url),'utf-8')
    assert.doesNotMatch(source,/9033728|1993782|77\.929|0\.698554|0\.700669|1126400|sft-fp32--recovery-|Jupiter|Wind turbines|Math\.random/)
  }
  console.log('Production source audit: known experimental literals and random research data absent.')
} finally {await browser.close()}
