import { useCallback, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { AlertCircle, ChevronLeft, ChevronRight, CircleHelp, GitFork, Menu, MonitorUp, Moon, Sun } from 'lucide-react'
import '@fontsource/inter/latin-400.css'
import '@fontsource/inter/latin-500.css'
import '@fontsource/inter/latin-600.css'
import '@fontsource/inter/latin-700.css'
import { brand, navigation } from './branding'
import { Empty, sourceLabels } from './components'
import type { Overview } from './contracts'
import { CommandCenter, CompressionLab, Federation, PrivacyLab } from './sections'
import { Alignment } from './alignment'
import { Studio, Vault } from './workflows'
import './style.css'

const sections = {command:CommandCenter, federation:Federation, alignment:Alignment, compression:CompressionLab,
  privacy:PrivacyLab, experiments:Studio, evidence:Vault}
function route(){
  const [section,id] = window.location.hash.slice(1).split('/')
  try {return {section:navigation.some(item=>item.id===section)?section as keyof typeof sections:'command' as const,id:id?decodeURIComponent(id):undefined}}
  catch {return {section:'command' as const,id:undefined}}
}
function pref(key:string, fallback:string){return localStorage.getItem('fedalign.'+key)??fallback}
function App(){
  const [page,setPage]=useState(route)
  const [theme,setTheme]=useState(()=>pref('theme','dark'))
  const [mode,setMode]=useState(()=>pref('mode','research'))
  const [collapsed,setCollapsed]=useState(()=>pref('sidebar','expanded')==='collapsed')
  const [menu,setMenu]=useState(false)
  const [data,setData]=useState<Overview|null>(null)
  const [error,setError]=useState(false)
  const [revision,reload]=useState(0)
  const [selectedId,setSelected]=useState<string>()
  const refreshEvidence=useCallback(()=>{
    fetch('/api/overview').then(response=>{if(!response.ok)throw Error();return response.json() as Promise<Overview>})
      .then(setData).catch(()=>setError(true))
  },[])
  useEffect(()=>{
    function change(){setPage(route());setMenu(false);window.scrollTo(0,0)}
    window.addEventListener('hashchange',change)
    return ()=>window.removeEventListener('hashchange',change)
  },[])
  useEffect(()=>{
    document.documentElement.dataset.theme=theme
    localStorage.setItem('fedalign.theme',theme)
    localStorage.setItem('fedalign.mode',mode)
    localStorage.setItem('fedalign.sidebar',collapsed?'collapsed':'expanded')
  },[theme,mode,collapsed])
  useEffect(()=>{
    const controller=new AbortController()
    setData(null);setError(false)
    fetch('/api/overview',{signal:controller.signal}).then(response=>{
      if(!response.ok) throw Error('Evidence request failed')
      return response.json() as Promise<Overview>
    }).then(setData).catch(error=>{if(error.name!=='AbortError')setError(true)})
    return ()=>controller.abort()
  },[revision])
  const item=navigation.find(item=>item.id===page.section)!
  const presentation=mode==='presentation'
  const sectionIndex=navigation.findIndex(entry=>entry.id===page.section)
  const previous=navigation[sectionIndex-1],next=navigation[sectionIndex+1]
  useEffect(()=>{
    if(!presentation) return
    function turn(event:KeyboardEvent){
      const target=event.key==='ArrowRight'?next:event.key==='ArrowLeft'?previous:undefined
      if(event.altKey&&target){event.preventDefault();window.location.hash=target.id}
    }
    window.addEventListener('keydown',turn)
    return ()=>window.removeEventListener('keydown',turn)
  },[presentation,previous,next])
  const SelectedSection=sections[page.section]
  const runs=data?.runs??[]
  const selected=runs.find(run=>run.id===(page.id??selectedId))??runs.find(run=>run.status==='completed')??runs[0]
  const source=error?'Evidence offline':!data?'Checking evidence':runs.some(r=>r.source==='recorded_actual_model')?sourceLabels.recorded_actual_model:
    runs.length?sourceLabels[runs[0].source]:'Evidence unavailable'
  document.title=brand.name+' · '+item.label
  return <div className={'shell '+(collapsed?'collapsed ':'')+(presentation?'presentation ':'')+(menu?'menu-open':'')}>
    <a className="skip" href="#main-content" onClick={event=>{event.preventDefault();document.getElementById('main-content')?.focus()}}>Skip to content</a>
    {menu&&<button className="backdrop" aria-label="Close navigation" onClick={()=>setMenu(false)}/>}
    <aside className="sidebar">
      <a href="#command" className="brand" aria-label={brand.name+' home'}><span className="mark"><GitFork size={23}/></span>
        <div className="brand-text"><strong>{brand.name}<span>.</span></strong><small>{brand.subtitle}</small></div></a>
      <nav aria-label="Sections">{navigation.map(({id,label,icon:Icon})=><a key={id} href={'#'+id} title={label} aria-current={page.section===id?'page':undefined}><Icon size={18} strokeWidth={1.7}/><span>{label}</span></a>)}</nav>
      <div className="sidebar-bottom"><span className="studio-version"><CircleHelp size={16}/> <span>Studio <span className="mono">v{brand.version}</span></span></span>
        <button className="icon-button collapse-button" aria-label={collapsed?'Expand navigation':'Collapse navigation'} onClick={()=>setCollapsed(!collapsed)}>{collapsed?<ChevronRight size={17}/>:<ChevronLeft size={17}/>}</button>
      </div>
    </aside>
    <div className="workspace">
      <header className="topbar"><div className="breadcrumb"><button className="icon-button mobile-menu" aria-label="Open navigation" onClick={()=>setMenu(!menu)}><Menu size={20}/></button>
        <span>{brand.name}</span><ChevronRight size={14}/><strong>{item.label}</strong></div>
        <div className="top-actions"><span className={'data-source '+(data&&runs.length?'connected':'')} role="status"><i/>{source}</span>
          <div className="top-divider"/><button className={'button mode-button '+(presentation?'active':'')} aria-label={presentation?'Presentation mode':'Research mode'} aria-pressed={presentation} onClick={()=>setMode(presentation?'research':'presentation')}><MonitorUp size={16}/><span>{presentation?'Presentation':'Research'} mode</span></button>
          <button className="icon-button theme-button" aria-label={theme==='dark'?'Switch to light theme':'Switch to dark theme'} onClick={()=>setTheme(theme==='dark'?'light':'dark')}>{theme==='dark'?<Sun size={18}/>:<Moon size={18}/>}</button>
        </div></header>
      <main id="main-content" tabIndex={-1}>
        {error?<section className="panel error" role="alert"><AlertCircle size={23}/><h1>Evidence API unavailable</h1><p>The studio could not load local evidence.</p><button className="button" onClick={()=>reload(revision+1)}>Retry connection</button></section>:
        !data?<Empty><span role="status">Loading approved evidence…</span></Empty>:<>
          {data.issues.length>0&&<details className="validation"><summary>{data.issues.length} evidence validation {data.issues.length===1?'issue':'issues'}</summary><ul>{data.issues.map(issue=><li key={issue}>{issue}</li>)}</ul></details>}
          <SelectedSection data={data} runs={runs} selected={selected} select={id=>{setSelected(id);if(page.id)window.location.hash=page.section+'/'+encodeURIComponent(id)}} presentation={presentation} refreshEvidence={refreshEvidence}/>
          {presentation&&<nav className="presentation-guide" aria-label="Presentation walkthrough">
            {previous?<a className="button" href={'#'+previous.id}><ChevronLeft size={16}/> Previous · {previous.label}</a>:<span/>}
            {next?<a className="button" href={'#'+next.id}>Next · {next.label} <ChevronRight size={16}/></a>:<a className="button" href="#command">Return to Command Center</a>}
          </nav>}
        </>}
      </main>
    </div>
  </div>
}

createRoot(document.getElementById('root')!).render(<App/>)
