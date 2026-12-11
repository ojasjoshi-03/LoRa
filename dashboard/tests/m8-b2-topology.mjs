import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {chromium} from 'playwright-core'

const url='http://127.0.0.1:8765'
const evidence=await (await fetch(url+'/api/overview')).json()
const original=evidence.runs.find(run=>run.id===evidence.comparison.adaptive_run)
const browser=await chromium.launch({executablePath:process.env.FEDALIGN_CHROME??'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true})
try{
  const page=await browser.newPage({viewport:{width:1366,height:768}})
  await page.goto(url+'/#federation/'+encodeURIComponent(original.id))
  await page.getByRole('button',{name:'Zoom in',exact:true}).waitFor()
  await page.locator('.architecture').screenshot({path:fileURLToPath(new URL('../screenshots/m8-b2/02-federation-visible-controls.png',import.meta.url)),animations:'disabled'})
  const altered=structuredClone(evidence)
  const run=altered.runs.find(item=>item.id===original.id)
  run.config.expected_roster.push('isolated-client')
  run.config.assigned_examples['isolated-client']=9
  run.config.aggregation_weights['isolated-client']=4
  run.events.at(-1).processed_examples_by_client['isolated-client']=null
  await page.route('**/api/overview',route=>route.fulfill({json:altered}))
  await page.reload()
  const node=page.getByTestId('client-node').filter({hasText:'isolated-client'})
  await node.waitFor()
  assert.equal(await page.getByTestId('client-node').count(),run.config.expected_roster.length)
  await node.click()
  const row=page.locator('.allocation').getByRole('row').filter({hasText:'isolated-client'})
  await row.getByText('Unavailable',{exact:false}).waitFor()
  await row.getByText(/source event does not report/).waitFor()
  console.log('Chrome isolated topology mutation passed: an extra client appeared and its unreported processed count remained unavailable.')
}finally{await browser.close()}
