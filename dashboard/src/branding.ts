import { Activity, Archive, FlaskConical, LayoutDashboard, Network, ShieldCheck, Signal } from 'lucide-react'

export const brand = { name: 'FedAlign', subtitle: 'Federated LLM Alignment Studio', version: '0.1.0' }
export const navigation = [
  {id:'command', label:'Command Center', icon:LayoutDashboard},
  {id:'federation', label:'Federation Explorer', icon:Network},
  {id:'alignment', label:'Alignment Laboratory', icon:FlaskConical},
  {id:'compression', label:'Compression Laboratory', icon:Signal},
  {id:'privacy', label:'Privacy Laboratory', icon:ShieldCheck},
  {id:'experiments', label:'Experiment Studio', icon:Activity},
  {id:'evidence', label:'Evidence Vault', icon:Archive},
] as const
