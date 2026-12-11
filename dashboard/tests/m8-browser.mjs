import assert from 'node:assert/strict'
import {mkdir,readFile} from 'node:fs/promises'
import {fileURLToPath} from 'node:url'
import {chromium} from 'playwright-core'

const url='http://127.0.0.1:8765'
const browser=await chromium.launch({executablePath:process.env.FEDALIGN_CHROME??'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true})
const directory=new URL('../screenshots/m8-a/',import.meta.url)
await mkdir(directory,{recursive:true})
try {
  const page=await browser.newPage({viewport:{width:1366,height:768}})
  const errors=[]
  page.on('pageerror',error=>errors.push(error.message))
  page.on('console',message=>{if(message.type()==='error')errors.push(message.text())})
  page.on('response',response=>{if(response.status()>=400)errors.push(response.url())})
  async function show(hash,heading){
    await page.goto(url+'/#'+hash)
    await page.getByRole('heading',{level:1,name:heading,exact:true}).waitFor()
  }
  async function photo(name){
    await page.evaluate(()=>window.scrollTo(0,0))
    await page.screenshot({path:fileURLToPath(new URL(name,directory)),fullPage:true})
  }
  await show('command','Command Center')
  await page.getByText('Secure aggregation',{exact:true}).waitFor()
  await page.getByText('Secure aggregation',{exact:true}).click()
  await page.getByText(/Cryptographic key agreement/).waitFor()
  await photo('03-synopsis-objectives.png')
  await page.getByRole('link',{name:'Compare model responses'}).click()
  await page.getByRole('heading',{name:'Alignment Playground'}).waitFor()
  const data=await (await fetch(url+'/api/inference')).json()
  const study=data.studies.find(row=>row.id==='m6a-fp32')
  assert.ok(study&&!data.live_available)
  await page.getByRole('combobox',{name:'Comparison'}).selectOption(study.id)
  const responses=page.getByTestId('recorded-response')
  assert.equal(await responses.first().textContent(),study.responses[0].response)
  await page.getByRole('button',{name:'Prompt 2',exact:true}).click()
  assert.equal(await responses.first().textContent(),study.responses[1].response)
  await page.getByText('These two recorded responses match exactly.').waitFor()
  await photo('01-alignment-playground.png')
  await show('federation','Federation Explorer')
  await page.getByRole('button',{name:'Institution collaboration scenario'}).click()
  await page.getByText('Conceptual scenario',{exact:true}).waitFor()
  await page.getByText('Logical slot client_0',{exact:true}).waitFor()
  await photo('02-institution-scenario.png')
  for(const [hash,label] of [['alignment','Alignment Laboratory'],['compression','Compression Laboratory'],['privacy','Privacy Laboratory'],['experiments','Experiment Studio'],['evidence','Evidence Vault']]){
    await show(hash,label)
  }
  assert.deepEqual(errors,[])
  const ui=await readFile(new URL('../src/playground.tsx',import.meta.url),'utf-8')
  assert.doesNotMatch(ui,/Jupiter|Wind turbines|Math\.random/)
  console.log('Recorded response API, prompt switching, identical output, objective limitation, scenario, seven routes and no console errors passed.')
}finally{await browser.close()}
