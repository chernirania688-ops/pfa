"""
AlBrain S&OP AI Platform — Version finale corrigée
"""
import sys, os, re, warnings, tempfile, base64
from pathlib import Path
from datetime import datetime

APP_DIR = Path(__file__).parent.resolve()
if str(APP_DIR) not in sys.path: sys.path.insert(0, str(APP_DIR))
os.chdir(str(APP_DIR))

import streamlit as st
import pandas as pd
import numpy as np
warnings.filterwarnings("ignore")

st.set_page_config(page_title="AlBrain S&OP", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');
:root{--navy:#1e3a8a;--blue:#2563eb;--bl:#eff6ff;--tx:#1a1a2e;--mu:#6b7299;
      --bg:#fff;--bg1:#f8f9fc;--bg2:#f0f2f7;--br:#d0d5e8;--br2:#b8c0d8;
      --gn:#16a34a;--rd:#dc2626;--am:#d97706;}
*{box-sizing:border-box;margin:0;padding:0}
html,body,[class*="css"]{font-family:'Outfit',sans-serif!important;background:#fff!important;color:var(--tx)!important}
#MainMenu,footer,header{visibility:hidden}
.block-container{padding:.35rem .65rem!important;max-width:100%!important}

/* TOPBAR */
.tb{display:flex;align-items:center;gap:.65rem;padding:.3rem 0 .4rem;border-bottom:2px solid var(--br);margin-bottom:.35rem}
.tb-name{font-weight:800;font-size:.92rem;color:var(--navy)}
.tb-name span{color:var(--blue)}

/* TABS */
.stTabs [data-baseweb="tab-list"]{background:var(--bg2)!important;border-bottom:2px solid var(--br)!important;gap:0!important;padding:0 .25rem}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:var(--mu)!important;font-weight:600!important;font-size:.8rem!important;padding:.42rem .85rem!important;border-bottom:2px solid transparent!important;border-radius:0!important}
.stTabs [aria-selected="true"]{color:var(--navy)!important;border-bottom-color:var(--navy)!important;background:#fff!important}
.stTabs [data-baseweb="tab-panel"]{background:#fff!important;padding:0!important}

/* BUTTONS */
.stButton>button{background:#fff!important;color:var(--tx)!important;border:1.5px solid var(--br)!important;
  border-radius:6px!important;font-weight:600!important;font-size:.78rem!important;
  padding:.28rem .5rem!important;transition:all .15s!important;white-space:nowrap!important;
  line-height:1.3!important}
.stButton>button:hover{border-color:var(--navy)!important;color:var(--navy)!important;background:var(--bl)!important}
.stButton>button:disabled{opacity:.35!important}
.btn-p>button{background:var(--navy)!important;color:#fff!important;border:none!important;font-weight:700!important}
.btn-p>button:hover{background:var(--blue)!important;color:#fff!important}
.btn-sm>button{font-size:.72rem!important;padding:.2rem .4rem!important}
/* Bouton primaire = premier de chaque rangée via nth-child */
[data-testid="column"]:first-child .stButton>button{background:var(--navy)!important;color:#fff!important;border:none!important;font-weight:700!important}
[data-testid="column"]:first-child .stButton>button:hover{background:var(--blue)!important;color:#fff!important}

/* INPUTS */
.stTextInput>div>div>input{background:var(--bg1)!important;border:1.5px solid var(--br)!important;
  color:var(--tx)!important;border-radius:6px!important;font-size:.84rem!important;padding:.38rem .65rem!important}
.stTextInput>div>div>input:focus{border-color:var(--navy)!important}
.stTextArea textarea{background:var(--bg1)!important;border:1.5px solid var(--br)!important;
  color:var(--tx)!important;border-radius:6px!important;font-size:.82rem!important}
.stRadio label{color:var(--tx)!important;font-size:.8rem!important}
.stSlider label{color:var(--mu)!important;font-size:.78rem!important}

/* COMPACT FILE UPLOADER */
.stFileUploader{margin:0!important}
.stFileUploader>div{background:var(--bg1)!important;border:1px dashed var(--br2)!important;
  border-radius:6px!important;padding:.2rem .35rem!important;min-height:0!important}
.stFileUploader label{display:none!important}
.stFileUploader [data-testid="stFileUploaderDropzone"]{padding:.3rem!important;min-height:42px!important}
.stFileUploader [data-testid="stFileUploaderDropzone"] div{font-size:.7rem!important;color:var(--mu)!important}
.stFileUploader [data-testid="stFileUploaderDropzoneInstructions"] div{display:none!important}
.stFileUploader button{font-size:.7rem!important;padding:.15rem .35rem!important}

/* METRICS */
[data-testid="stMetric"]{background:var(--bg1)!important;border:1.5px solid var(--br)!important;
  border-radius:7px!important;padding:.55rem .75rem!important}
[data-testid="stMetricLabel"]{color:var(--mu)!important;font-size:.68rem!important}
[data-testid="stMetricValue"]{font-family:'JetBrains Mono',monospace!important;font-size:1.25rem!important}

/* CHAT */
.chat-box{border:1.5px solid var(--br);border-radius:8px;background:var(--bg1);padding:.5rem .6rem;overflow-y:auto}
.msg-u{display:flex;justify-content:flex-end;margin-bottom:.35rem}
.msg-a{display:flex;gap:.35rem;margin-bottom:.35rem;align-items:flex-start}
.bub{padding:.42rem .68rem;border-radius:8px;font-size:.8rem;line-height:1.6;max-width:93%;border:1px solid;word-break:break-word}
.bub-u{background:var(--bl);border-color:#bfdbfe}
.bub-a{background:#fff;border-color:var(--br);box-shadow:0 1px 2px rgba(0,0,0,.04)}
.bub-a strong,.bub-a b{color:var(--navy)}
.av{width:22px;height:22px;border-radius:4px;background:var(--navy);color:#fff;
  display:flex;align-items:center;justify-content:center;font-size:.62rem;
  font-weight:700;font-family:'JetBrains Mono',monospace;flex-shrink:0;margin-top:.1rem}

/* TABLES */
.tw{overflow-x:auto;margin:.3rem 0;border:1.5px solid var(--br);border-radius:8px}
table.sop{width:100%;border-collapse:collapse;font-size:.79rem}
table.sop th{background:var(--navy);color:#fff;padding:.3rem .5rem;
  font-family:'JetBrains Mono',monospace;font-size:.71rem;text-align:center;
  border:1px solid #1e3a8a;white-space:nowrap}
table.sop td{padding:.24rem .48rem;border:1px solid var(--br);vertical-align:middle;text-align:right}
table.sop td.l{text-align:left;font-family:'JetBrains Mono',monospace;font-size:.72rem;font-weight:600}
table.sop td.c{text-align:center}
table.sop tr:nth-child(even){background:#f8f9fc}
table.sop tr.surge{background:#fef2f2}
table.sop tr.alrt{background:#fffbeb}
table.sop tr.ok-row{background:#f0fdf4}

/* SYNTHESIS */
.synth{background:var(--bl);border:1.5px solid #bfdbfe;border-radius:7px;
  padding:.45rem .7rem;margin:.3rem 0;font-size:.79rem;color:#1e3a8a;line-height:1.55}
.synth-h{font-weight:700;font-size:.72rem;letter-spacing:.07em;text-transform:uppercase;
  font-family:'JetBrains Mono',monospace;margin-bottom:.18rem}

/* ALERTS */
.ae{background:#fef2f2;border-left:3px solid var(--rd);border-radius:5px;padding:.38rem .65rem;margin:.2rem 0;font-size:.79rem;color:#991b1b}
.aw{background:#fffbeb;border-left:3px solid var(--am);border-radius:5px;padding:.38rem .65rem;margin:.2rem 0;font-size:.79rem;color:#92400e}
.ag{background:#f0fdf4;border-left:3px solid var(--gn);border-radius:5px;padding:.38rem .65rem;margin:.2rem 0;font-size:.79rem;color:#15803d}
.ai{background:var(--bl);border-left:3px solid var(--blue);border-radius:5px;padding:.38rem .65rem;margin:.2rem 0;font-size:.79rem;color:#1d4ed8}

/* SEND BUTTON */
.btn-send>button{background:var(--navy)!important;color:#fff!important;border:none!important;
  font-size:.85rem!important;padding:.3rem .55rem!important;font-weight:700!important;border-radius:6px!important}

/* SECTION LABEL */
.slbl{font-size:.6rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase;
  color:var(--mu);font-family:'JetBrains Mono',monospace;padding:.15rem 0 .3rem;
  border-bottom:1px solid var(--br);margin-bottom:.38rem}

.cap{padding:.1rem 0;font-size:.76rem;color:#374151;display:flex;gap:.28rem}
.cap-dot{color:var(--navy);font-size:.55rem;margin-top:.22rem;flex-shrink:0}
.pill-ok{display:inline-block;background:#dcfce7;color:#16a34a;border:1px solid #86efac;
  border-radius:20px;padding:.06rem .38rem;font-size:.66rem;font-weight:700;
  font-family:'JetBrains Mono',monospace;margin-left:.3rem;vertical-align:middle}
.fbadge{background:var(--bl);border:1px solid #bfdbfe;border-radius:4px;padding:.12rem .35rem;
  font-size:.67rem;font-family:'JetBrains Mono',monospace;color:var(--blue);display:inline-block;margin-top:.1rem}

::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-thumb{background:var(--br2);border-radius:4px}
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ──────────────────────────────────────────────────────────────
AGS = ["marketing","demande","production","finance","orchestrateur"]
if "dfs"   not in st.session_state: st.session_state.dfs   = {}
if "files" not in st.session_state: st.session_state.files = {}
if "chats" not in st.session_state: st.session_state.chats = {a:[] for a in AGS}
if "disc"  not in st.session_state: st.session_state.disc  = []
if "views" not in st.session_state: st.session_state.views = {a:"chat" for a in AGS}

def get_dfs(agent):
    d = st.session_state.dfs.get(agent,{})
    return d or st.session_state.dfs.get("orchestrateur",{})

def get_any():
    for a in AGS:
        d = st.session_state.dfs.get(a,{})
        if d: return d
    return {}

def add_msg(agent, role, content):
    st.session_state.chats.setdefault(agent,[]).append(
        {"role":role,"content":content,"ts":datetime.now().strftime("%H:%M")})

def load_file(agent, up):
    tmp = Path(tempfile.mkdtemp())/up.name
    tmp.write_bytes(up.getvalue())
    try:
        xls = pd.ExcelFile(str(tmp))
        dfs = {}
        for sh in xls.sheet_names:
            df = pd.read_excel(xls,sh)
            df.columns = [str(c).strip() for c in df.columns]
            dfs[sh]=df
        st.session_state.dfs[agent]=dfs
        st.session_state.files[agent]=up.name
        return dfs, None
    except Exception as e:
        return None, str(e)

# ── GROQ ──────────────────────────────────────────────────────────────────────
def groq(system, user, max_tokens=700):
    try:
        from groq import Groq
        key = st.secrets.get("GROQ_API_KEY","") or os.environ.get("GROQ_API_KEY","")
        if not key: return "Cle GROQ_API_KEY manquante dans .streamlit/secrets.toml"
        if len(user)>3000: user=user[:1800]+"\n[tronque]\n"+user[-1100:]
        r = Groq(api_key=key).chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
            max_tokens=max_tokens, temperature=0.2)
        return r.choices[0].message.content.strip()
    except Exception as e: return f"Erreur Groq : {e}"

# ── UTILITAIRES ───────────────────────────────────────────────────────────────
def cn(v):
    if v is None: return 0.0
    if isinstance(v,(int,float)): return float(v) if not(isinstance(v,float) and np.isnan(v)) else 0.0
    try: return float(str(v).strip().replace(" ","").replace(",","."))
    except: return 0.0

def T(headers, rows, row_cls=None, title=None):
    """HTML table with borders and title."""
    h = ['<div class="tw">']
    if title: h.append(f'<div style="background:var(--navy);color:#fff;font-size:.71rem;font-weight:700;font-family:JetBrains Mono,monospace;padding:.28rem .55rem;letter-spacing:.06em;text-transform:uppercase">{title}</div>')
    h.append('<table class="sop"><thead><tr>')
    for hd in headers: h.append(f'<th>{hd}</th>')
    h.append('</tr></thead><tbody>')
    for i,row in enumerate(rows):
        cls = row_cls[i] if row_cls and i<len(row_cls) else ""
        h.append(f'<tr class="{cls}">')
        for j,cell in enumerate(row):
            c = "l" if j==0 else "c" if isinstance(cell,str) else ""
            val = cell if (cell is not None and cell!="") else "—"
            h.append(f'<td class="{c}">{val}</td>')
        h.append('</tr>')
    h.append('</tbody></table></div>')
    return "".join(h)

def S(title, lines):
    """Synthesis box."""
    body = "".join(f'<div style="padding:.06rem 0">{l}</div>' for l in lines)
    return f'<div class="synth"><div class="synth-h">Synthese — {title}</div>{body}</div>'

def fmt(text):
    if "<table" in str(text) or "<div" in str(text): return str(text)
    import html as hl
    lines=str(text).split("\n"); out=[]; tbls=[]
    def sep(l): s=l.strip().strip("|").strip(); return bool(re.match(r'[-:\s|]+$',s)) and "---" in s
    def trow(l): return l.strip().startswith("|") and "|" in l.strip()[1:]
    def inl(t):
        t=hl.escape(t)
        t=re.sub(r'\*\*(.*?)\*\*',r'<strong style="color:#1e3a8a">\1</strong>',t)
        t=re.sub(r'\*(.*?)\*',r'<em>\1</em>',t)
        t=re.sub(r'`(.*?)`',r'<code style="background:#e8ebf2;padding:.05rem .2rem;border-radius:3px;color:#1e3a8a;font-size:.75em">\1</code>',t)
        return t
    def flush():
        if not tbls: return ""
        h=['<div class="tw"><table class="sop"><thead><tr>']
        for i,row in enumerate(tbls):
            cells=[c.strip() for c in row.strip().strip("|").split("|")]
            if i==0: h+=[f'<th>{inl(c)}</th>' for c in cells]; h.append('</tr></thead><tbody>')
            else: h.append('<tr>'); h+=[f'<td class="{"l" if j==0 else ""}">{inl(c) or "—"}</td>' for j,c in enumerate(cells)]; h.append('</tr>')
        h.append('</tbody></table></div>'); return "".join(h)
    in_t=False
    for line in lines:
        if trow(line):
            if not sep(line): tbls.append(line)
            in_t=True; continue
        if in_t: out.append(flush()); tbls=[]; in_t=False
        s=line.strip()
        if s.startswith("### "): out.append(f'<div style="font-weight:700;font-size:.83rem;color:var(--navy);margin:.4rem 0 .12rem;border-bottom:1px solid #e8ebf2;padding-bottom:.1rem">{inl(s[4:])}</div>')
        elif s.startswith("## "): out.append(f'<div style="font-weight:700;font-size:.86rem;color:var(--navy);margin:.45rem 0 .15rem">{inl(s[3:])}</div>')
        elif s.startswith("# "): out.append(f'<div style="font-weight:800;font-size:.9rem;color:var(--navy);margin:.5rem 0 .18rem">{inl(s[2:])}</div>')
        elif s.startswith(("- ","* ")): out.append(f'<div style="padding:.07rem 0 .07rem .75rem;display:flex;gap:.25rem"><span style="color:var(--navy);font-size:.52rem;margin-top:.24rem;flex-shrink:0">&#9658;</span><span>{inl(s[2:])}</span></div>')
        elif re.match(r'^\d+\.\s',s):
            n,rest=s.split(". ",1)
            out.append(f'<div style="padding:.07rem 0 .07rem .75rem;display:flex;gap:.28rem"><span style="color:var(--navy);font-weight:700;flex-shrink:0;font-size:.74rem">{n}.</span><span>{inl(rest)}</span></div>')
        elif s=="": out.append('<div style="height:.18rem"></div>')
        else: out.append(f'<div style="padding:.05rem 0;line-height:1.62">{inl(s)}</div>')
    if in_t and tbls: out.append(flush())
    return "".join(out)

# ── MRP ────────────────────────────────────────────────────────────────────────
def mrp_calc(dfs, overrides=None):
    df=None; lc=None
    for d in dfs.values():
        for c in d.columns:
            if str(c).lower() in ("donnees","data field","data fields"): df=d; lc=c; break
        if df is not None: break
    if df is None: df=list(dfs.values())[0]; lc=df.columns[1]
    weeks=[c for c in df.columns if c not in [df.columns[0],lc,"Resource","resource"]
           and not str(c).lower().startswith("unnamed")]
    def gs(*kws):
        for _,row in df.iterrows():
            if all(k.lower() in str(row[lc]).lower() for k in kws): return {w:cn(row[w]) for w in weeks}
        return {w:0.0 for w in weeks}
    G=gs("gross"); V=gs("variable"); C=gs("capacity"); S=gs("safety")
    P=gs("production","plan"); B=gs("batch"); MP=gs("minimum","production"); I=gs("initial")
    def fp(d): return next((cn(v) for v in d.values() if cn(v)>0),0.0)
    cap_v=fp(C) or 1400.0; var_v=fp(V) or 0.4667; bat_v=fp(B) or 1.0
    ss_v=fp(S) or 0.0; inv=fp(I) or 0.0; max_u=round(cap_v/var_v,0)
    ov=overrides or {}
    R={k:[] for k in ["weeks","gross","charge","cap","surplus","sat","net","po","plan","inv_s","inv_e","status","mod"]}
    R["p"]={"cap_v":cap_v,"var_v":var_v,"ss_v":ss_v,"inv0":inv,"max_u":max_u,"bat_v":bat_v}
    for w in weeks:
        g=ov.get(w,cn(G.get(w,0))); v=cn(V.get(w,var_v)) or var_v
        c=cn(C.get(w,cap_v)) or cap_v; ss=cn(S.get(w,ss_v)) or ss_v
        b=cn(B.get(w,bat_v)) or bat_v; mp=cn(MP.get(w,0)); pp=cn(P.get(w,0))
        ch=round(g*v,2); surp=round(c-ch,2); sat=round(ch/c*100,1) if c>0 else 0.0
        net=max(0.0,g-inv+ss); po=max(mp,b*np.ceil(net/b)) if net>0 else 0.0
        i_s=inv; i_e=round(inv+pp-g,2)
        st_v="SURCHARGE" if surp<0 else ("ALERTE" if sat>85 else "OK")
        for k,val in [("weeks",str(w)),("gross",g),("charge",ch),("cap",c),("surplus",surp),
                      ("sat",sat),("net",round(net,0)),("po",round(po,0)),("plan",pp),
                      ("inv_s",i_s),("inv_e",i_e),("status",st_v),("mod",w in ov)]:
            R[k].append(val)
        inv=i_e
    return R

def parse_ov(q,weeks):
    ov={}
    for m in re.finditer(r'(w\d{2}[^→àa\d]{0,15})[\d\s,.]{2,15}(?:à|a|→|->|=)\s*([\d\s,.]{1,12})',q.lower()):
        wm=re.search(r'w(\d{2})',m.group(1))
        if not wm: continue
        wk=next((w for w in weeks if f"W{wm.group(1)}" in w.upper()),None)
        try:
            val=float(re.sub(r'[^\d.]','',m.group(2).replace(',','.')))
            if wk and val>0: ov[wk]=val
        except: pass
    return ov

# ── DEMANDE ────────────────────────────────────────────────────────────────────
def demand_calc(dfs):
    df_s=df_k=None
    for sh,d in dfs.items():
        sl=sh.lower()
        if "series" in sl or "serie" in sl: df_s=d
        elif "kpi" in sl or "compare" in sl: df_k=d
    if df_s is None: df_s=list(dfs.values())[0]
    ac=df_s.columns[0]; fc=df_s.columns[1]
    tc=[c for c in df_s.columns if c not in [ac,fc] and not str(c).lower().startswith("unnamed")]
    arts={}; cur=None
    for _,row in df_s.iterrows():
        av=str(row[ac]).strip()
        if av and av.lower() not in ("nan",""): cur=av
        if not cur: continue
        arts.setdefault(cur,{})[str(row[fc]).strip()]=pd.Series([cn(row[c]) for c in tc],index=tc,dtype=float)
    MN=["Jan","Fev","Mar","Avr","Mai","Jun","Jul","Aou","Sep","Oct","Nov","Dec"]
    res={}
    for art,fields in arts.items():
        hk=next((k for k in fields if "calculation history" in k.lower()),None)
        sk=next((k for k in fields if "statistical" in k.lower() and "forecast" in k.lower()),None)
        if hk is None: continue
        h=fields[hk].dropna(); h=h[h>0]
        if len(h)<3: continue
        v=h.values.astype(float); n=len(v)
        mn=round(float(np.mean(v)),1); std=round(float(np.std(v)),1)
        cv=round(std/mn*100,1) if mn>0 else 0
        tr=round(float(np.polyfit(np.arange(n),v,1)[0]),2)
        monthly={}
        for i,val in enumerate(v):
            if val>0: monthly.setdefault(i%12,[]).append(val)
        mall=np.mean(v[v>0]) if len(v[v>0])>0 else 1
        fac={m:round(np.mean(vs)/mall,3) for m,vs in monthly.items()}
        seas=np.std(list(fac.values()))/mall*100>15 if fac else False
        best_a,best_mae=0.3,np.inf
        for alpha in [.1,.2,.3,.4,.5,.6,.7,.8,.9]:
            ft=[v[0]]
            for vv in v[1:]: ft.append(alpha*vv+(1-alpha)*ft[-1])
            mae=np.mean(np.abs(v-np.array(ft)))
            if mae<best_mae: best_mae,best_a=mae,alpha
        les=[v[0]]
        for vv in v[1:]: les.append(best_a*vv+(1-best_a)*les[-1])
        les_mape=round(float(np.mean(np.abs((v-np.array(les))/(v+1e-9)))*100),1)
        les_rmse=round(float(np.sqrt(np.mean((v-np.array(les))**2))),1)
        # HW
        hl_v=[v[0]]; ht=[v[1]-v[0] if len(v)>1 else 0]
        for vv in v[1:]:
            nl=.3*vv+.7*(hl_v[-1]+ht[-1]); nt=.1*(nl-hl_v[-1])+.9*ht[-1]
            hl_v.append(nl); ht.append(nt)
        hw_fit=[hl_v[i]+ht[i] for i in range(len(v))]
        hw_mape=round(float(np.mean(np.abs((v-np.array(hw_fit[:len(v)]))/(v+1e-9)))*100),1)
        hw_mae=round(float(np.mean(np.abs(v-np.array(hw_fit[:len(v)])))),1)
        hw_rmse=round(float(np.sqrt(np.mean((v-np.array(hw_fit[:len(v)]))**2))),1)
        # MA
        w6=min(6,n//2); ma_v=np.convolve(v,np.ones(w6)/w6,'valid')
        ma_mape=round(float(np.mean(np.abs((v[w6-1:]-ma_v)/(v[w6-1:]+1e-9)))*100),1)
        ma_mae=round(float(np.mean(np.abs(v[w6-1:]-ma_v))),1)
        ma_rmse=round(float(np.sqrt(np.mean((v[w6-1:]-ma_v)**2))),1)
        fc_py=[round(float(v[-1])+tr*i,0) for i in range(1,7)]
        fc_hw=[round(hl_v[-1]+ht[-1]*i,0) for i in range(1,7)]
        fc_erp=[]
        if sk:
            sv=fields[sk].dropna(); sv=sv[sv>0]
            if len(sv)>n: fc_erp=[round(float(x),0) for x in sv.values[n:n+6]]
        mape_e=mae_e=rmse_e=0.0
        if df_k is not None:
            kr=df_k[df_k[df_k.columns[0]].astype(str).str.contains(art[:10],na=False,case=False)]
            if not kr.empty: mape_e=cn(kr.iloc[0].iloc[2]); mae_e=cn(kr.iloc[0].iloc[1])
        bm=max(fac,key=fac.get) if fac else 0; wm=min(fac,key=fac.get) if fac else 0
        bst="LES" if les_mape<=hw_mape and les_mape<=ma_mape else ("HW" if hw_mape<=ma_mape else "MA")
        res[art]={"n":n,"mean":mn,"std":std,"cv":cv,"trend":tr,"seasonal":seas,
                  "last":float(v[-1]),"les_mape":les_mape,"les_mae":round(best_mae,1),
                  "les_rmse":les_rmse,"les_alpha":best_a,
                  "hw_mape":hw_mape,"hw_mae":hw_mae,"hw_rmse":hw_rmse,
                  "ma_mape":ma_mape,"ma_mae":ma_mae,"ma_rmse":ma_rmse,
                  "fc_py":fc_py,"fc_hw":fc_hw,"fc_erp":fc_erp,
                  "mape_erp":mape_e,"mae_erp":mae_e,"MN":MN,
                  "factors":fac,"best_m":bm,"worst_m":wm,"best":bst,"hist":h}
    return res

# ── ANALYSES PRODUCTION ────────────────────────────────────────────────────────
def sc(s):
    """Status color span."""
    c={"SURCHARGE":"#dc2626","ALERTE":"#d97706","OK":"#16a34a"}.get(s,"#374151")
    return f'<span style="color:{c};font-weight:700">{s}</span>'

def prod_mrp(dfs, q=""):
    mrp=mrp_calc(dfs,{}); ov=parse_ov(q,mrp["weeks"]) if q else {}
    if ov: mrp=mrp_calc(dfs,ov)
    p=mrp["p"]; W=mrp["weeks"]
    n_s=sum(1 for x in mrp["status"] if x=="SURCHARGE")
    n_a=sum(1 for x in mrp["status"] if x=="ALERTE")
    ms=max(mrp["sat"]); mi=min(mrp["inv_e"])
    out=[]
    # Alertes
    peaks=[(W[i],mrp["gross"][i]) for i in range(len(W)) if mrp["gross"][i]>p["max_u"]*3]
    if peaks:
        w,g=max(peaks,key=lambda x:x[1]); r=round(g/p["max_u"],1)
        out.append(f'<div class="ae"><strong>Pic critique</strong> : {w.replace(" Y23","")} demande {g:,.0f} U/sem — cap. max {p["max_u"]:.0f} U (x{r}). Sous-traitance obligatoire.</div>')
    if mi<0:
        fi=next((W[i] for i in range(len(W)) if mrp["inv_e"][i]<0),None)
        fv=next((mrp["inv_e"][i] for i in range(len(W)) if mrp["inv_e"][i]<0),0)
        if fi: out.append(f'<div class="ae"><strong>Rupture stock</strong> : des {fi.replace(" Y23","")}, stock = {fv:,.0f} U — cumule a {mi:,.0f} U en {W[-1].replace(" Y23","")}.</div>')
    if n_s==0: out.append(f'<div class="ag">Aucune surcharge. Saturation max {ms:.1f}%.</div>')
    # Tableau MRP
    hd=["Periode","Gross Req","Charge PHR","Cap PHR","Surplus PHR","Sat %","Net Req","PO","Plan ajuste","Stock fin","Statut"]
    rows=[]; cls=[]
    for i,w in enumerate(W):
        wl=w.replace(" Y23","").replace(" Y2023","")
        adj=int(min(mrp["gross"][i],p["max_u"])) if mrp["status"][i]=="SURCHARGE" else int(mrp["plan"][i])
        rows.append([wl,f"{mrp['gross'][i]:,.0f}",f"{mrp['charge'][i]:,.1f}",f"{mrp['cap'][i]:,.0f}",
                     f"{mrp['surplus'][i]:,.1f}",f"{mrp['sat'][i]:.1f}%",f"{mrp['net'][i]:,.0f}",
                     f"{mrp['po'][i]:,.0f}",f"{adj:,}",f"{mrp['inv_e'][i]:,.0f}",sc(mrp["status"][i])])
        cls.append("surge" if mrp["status"][i]=="SURCHARGE" else "alrt" if mrp["status"][i]=="ALERTE" else "")
    out.append(T(hd,rows,cls,"Tableau MRP Complet — 19 periodes"))
    out.append(S("MRP",[
        f"• <strong>{n_s}/{len(W)}</strong> surcharges — <strong>{n_a}</strong> alertes.",
        f"• Saturation max : <strong>{ms:.1f}%</strong> | Capacite Fill-L1 : {p['cap_v']:.0f} PHR/sem.",
        f"• Stock min projete : <strong>{mi:,.0f} U</strong>{'  (RUPTURE)' if mi<0 else ''}.",
        f"• Max nom. : <strong>{p['max_u']:.0f} U/sem</strong> | +25%HS : <strong>{p['cap_v']*1.25/p['var_v']:.0f} U/sem</strong>.",
    ]))
    # Stock
    hd2=["Periode","Stock debut","+ Production","- Gross Req","= Stock fin","Statut"]
    rows2=[]; cls2=[]
    for i,w in enumerate(W):
        wl=w.replace(" Y23",""); fin=mrp["inv_e"][i]
        rows2.append([wl,f"{mrp['inv_s'][i]:,.0f}",f"+{mrp['plan'][i]:,.0f}",
                      f"-{mrp['gross'][i]:,.0f}",f"{fin:,.0f}",
                      f'<span style="color:{"#dc2626" if fin<0 else "#16a34a"};font-weight:700">{"RUPTURE" if fin<0 else "OK"}</span>'])
        cls2.append("surge" if fin<0 else "")
    out.append(T(hd2,rows2,cls2,"Stock Projete Periode par Periode"))
    out.append(S("Stock",[
        f"• Stock initial : <strong>{p['inv0']:,.0f} U</strong>.",
        f"• <strong>{sum(1 for v in mrp['inv_e'] if v<0)}</strong> periodes en rupture.",
        f"• Stock final W{len(W)} : <strong>{mrp['inv_e'][-1]:,.0f} U</strong>.",
    ]))
    # Options
    if n_s>0:
        hs25=round(p["cap_v"]*1.25/p["var_v"],0); hs50=round(p["cap_v"]*1.5/p["var_v"],0)
        wi=max((i for i in range(len(W)) if mrp["status"][i]=="SURCHARGE"),key=lambda i:mrp["gross"][i])
        stu=int(mrp["gross"][wi]-p["max_u"])
        sur_u=round(sum(max(0.0,p["cap_v"]-mrp["charge"][i]) for i in range(len(W)) if mrp["sat"][i]<50)/p["var_v"],0)
        hd3=["Option","Description","Capacite resultante","Avantage","Risque"]
        rows3=[
            ["[A] Reduction","Plafonner a la cap. nominale",f"{p['max_u']:.0f} U/sem","Zero cout","Perte CA possible"],
            ["[B] HS +25%","Fill-L1 + 350 PHR",f"{hs25:.0f} U/sem","Couvre surcharges faibles","Cout MO +25%"],
            ["[C] HS +50%","Fill-L1 + 700 PHR",f"{hs50:.0f} U/sem","Meilleure couverture","Cout MO +50%, fatigue"],
            ["[D] Sous-traitance",f"{stu:,} U a externaliser",f"{p['max_u']:.0f}+{stu:,} U","Couvre les pics","Cout +30-40%, delai 2-4 sem"],
            ["[E] Anticipation",f"~{sur_u:,.0f} U sur semaines creuses","Utilise surplus W34-W37","Cout nul","Besoin stockage"],
        ]
        out.append(T(hd3,rows3, None, "Options d'Action Chiffrees"))
        out.append(S("Recommandation",[
            f"• Combiner <strong>[E]</strong> (anticiper {sur_u:,.0f} U) + <strong>[D]</strong> (sous-traiter pics) + <strong>[B]</strong> (HS sur surcharges residuelles).",
            "• <strong>Verdict : GO CONDITIONNEL</strong> — plan faisable avec mise en oeuvre des options ci-dessus.",
        ]))
    # IA short comment
    facts=f"Fill-L1 cap={p['cap_v']:.0f}PHR max={p['max_u']:.0f}U/sem {n_s}/{len(W)} surcharges sat={ms:.0f}% stock_min={mi:.0f}U"
    cmt=groq("Agent Production S&OP. 2 phrases : verdict GO/NO-GO + 1 action prioritaire chiffree.",facts,300)
    out.append(f'<div class="ai" style="margin-top:.3rem"><strong>Verdict IA :</strong> {cmt}</div>')
    return "".join(out)

def prod_surcharges(dfs):
    mrp=mrp_calc(dfs,{}); p=mrp["p"]; W=mrp["weeks"]
    surge=[(i,W[i]) for i in range(len(W)) if mrp["status"][i]=="SURCHARGE"]
    if not surge: return '<div class="ag"><strong>Aucune surcharge</strong> sur les 19 periodes. Capacite suffisante.</div>'
    hs25=round(p["cap_v"]*1.25/p["var_v"],0); hs50=round(p["cap_v"]*1.5/p["var_v"],0)
    hd=["Periode","Gross Req","Charge PHR","Cap PHR","Deficit PHR","Sat %","Deficit U","HS+25%?","HS+50%?"]
    rows=[]; cls=[]
    for i,w in enumerate(W):
        if mrp["status"][i]!="SURCHARGE": continue
        wl=w.replace(" Y23",""); du=round(abs(mrp["surplus"][i])/p["var_v"],0)
        ok25="OUI" if hs25>=mrp["gross"][i] else "NON"
        ok50="OUI" if hs50>=mrp["gross"][i] else "NON"
        c25=f'<span style="color:{"#16a34a" if ok25=="OUI" else "#dc2626"};font-weight:700">{ok25}</span>'
        c50=f'<span style="color:{"#16a34a" if ok50=="OUI" else "#dc2626"};font-weight:700">{ok50}</span>'
        rows.append([wl,f"{mrp['gross'][i]:,.0f}",f"{mrp['charge'][i]:,.1f}",f"{mrp['cap'][i]:,.0f}",
                     f"{abs(mrp['surplus'][i]):,.1f}",f"{mrp['sat'][i]:.1f}%",f"{du:,.0f}",c25,c50])
        cls.append("surge")
    out=[T(hd,rows,cls,"Periodes en Surcharge Capacite")]
    out.append(S("Surcharges",[
        f"• <strong>{len(surge)}/{len(W)}</strong> semaines en surcharge Fill-L1.",
        f"• Saturation max : <strong>{max(mrp['sat'][i] for i,_ in surge):.1f}%</strong>.",
        f"• Deficit total : <strong>{round(sum(abs(mrp['surplus'][i]) for i,_ in surge),1):,.1f} PHR</strong>.",
        f"• HS+25% couvre : <strong>{sum(1 for i,_ in surge if hs25>=mrp['gross'][i])}/{len(surge)}</strong> surcharges.",
        f"• HS+50% couvre : <strong>{sum(1 for i,_ in surge if hs50>=mrp['gross'][i])}/{len(surge)}</strong> surcharges.",
    ]))
    return "".join(out)

def prod_sim30(dfs):
    mrp_b=mrp_calc(dfs,{})
    ov30={w:round(mrp_b["gross"][i]*1.3,0) for i,w in enumerate(mrp_b["weeks"])}
    mrp30=mrp_calc(dfs,ov30); W=mrp_b["weeks"]
    ns_b=sum(1 for s in mrp_b["status"] if s=="SURCHARGE")
    ns30=sum(1 for s in mrp30["status"] if s=="SURCHARGE")
    hd=["Periode","Gross Avant","Gross +30%","Surplus Avant","Surplus Apres","Statut Avant","Statut Apres"]
    rows=[]; cls=[]
    for i,w in enumerate(W):
        wl=w.replace(" Y23","")
        rows.append([wl,f"{mrp_b['gross'][i]:,.0f}",f"{mrp30['gross'][i]:,.0f}",
                     f"{mrp_b['surplus'][i]:,.1f}",f"{mrp30['surplus'][i]:,.1f}",
                     sc(mrp_b["status"][i]),sc(mrp30["status"][i])])
        cls.append("surge" if mrp30["status"][i]=="SURCHARGE" else "alrt" if mrp30["status"][i]=="ALERTE" else "")
    out=[T(hd,rows,cls,"Simulation Hausse Demande +30%")]
    out.append(S("Simulation +30%",[
        f"• Surcharges avant : <strong>{ns_b}</strong> — apres : <strong>{ns30}</strong> (+{ns30-ns_b}).",
        f"• Stock min avant : <strong>{min(mrp_b['inv_e']):,.0f} U</strong> — apres : <strong>{min(mrp30['inv_e']):,.0f} U</strong>.",
        f"• Saturation max avant : <strong>{max(mrp_b['sat']):.1f}%</strong> — apres : <strong>{max(mrp30['sat']):.1f}%</strong>.",
        f"• {'CRITIQUE' if ns30>ns_b+3 else 'Situation moderee'} — renforcer la capacite avant toute hausse de demande.",
    ]))
    return "".join(out)

# ── ANALYSES DEMANDE / MARKETING ──────────────────────────────────────────────
def dem_auto(dfs, mode="demande"):
    res=demand_calc(dfs)
    if not res: return '<div class="ae">Aucun article detecte.</div>'
    total=sum(r["mean"] for r in res.values()); out=[]
    MN=list(res.values())[0]["MN"] if res else []
    if mode=="marketing":
        hd=["Article","Vol moy/periode","Part %","Tendance","CV %","Type","Priorite"]
        rows=[]; cls=[]
        for art,r in sorted(res.items(),key=lambda x:x[1]["mean"],reverse=True):
            sh=round(r["mean"]/total*100,1) if total>0 else 0
            p="CRITIQUE" if r["trend"]<-30 else ("SURVEILLER" if r["cv"]>40 else "STABLE")
            col={"CRITIQUE":"#dc2626","SURVEILLER":"#d97706","STABLE":"#16a34a"}[p]
            rows.append([art[:22],f"{r['mean']:,.0f}",f"{sh}%",
                         f"{'+' if r['trend']>=0 else ''}{r['trend']:.1f}/mois",
                         f"{r['cv']:.1f}%","Saisonnier" if r["seasonal"] else "Stable",
                         f'<span style="color:{col};font-weight:700">{p}</span>'])
            cls.append("")
        out.append(T(hd,rows,cls,"Classement Portefeuille Produits"))
        top=sorted(res.items(),key=lambda x:x[1]["mean"],reverse=True)[0]
        out.append(S("Portefeuille",[
            f"• Volume total : <strong>{total:,.0f} U/periode</strong>.",
            f"• Article leader : <strong>{top[0][:20]}</strong> ({round(top[1]['mean']/total*100,1)}%).",
            f"• Articles saisonniers : <strong>{sum(1 for r in res.values() if r['seasonal'])}/{len(res)}</strong>.",
            f"• En declin (tendance < 0) : <strong>{sum(1 for r in res.values() if r['trend']<0)}</strong>.",
        ]))
        # Saisonnalite
        hd2=["Article","Meilleur mois","Facteur max","Pire mois","Facteur min","Amplitude"]
        rows2=[]
        for art,r in res.items():
            if r["factors"] and MN:
                bm=r["best_m"]; wm=r["worst_m"]; f=r["factors"]
                amp=round((f.get(bm,1)-f.get(wm,1))*100,0)
                rows2.append([art[:22],MN[bm],f"{f.get(bm,0):.2f}x",MN[wm],f"{f.get(wm,0):.2f}x",f"{amp:.0f}%"])
        if rows2:
            out.append(T(hd2,rows2, None, "Saisonnalite par Article"))
            out.append(S("Saisonnalite",[
                "• Planifier les promotions sur les mois a facteur > 1.2x.",
                "• Anticiper les creux (facteur < 0.8x) pour reduire les stocks.",
            ]))
    else:
        hd=["Article","N","Moy","Std","CV %","Tendance","Type","MAPE ERP","LES MAPE","Gain"]
        rows=[]; cls=[]
        for art,r in res.items():
            gain=round(r["mape_erp"]-r["les_mape"],1)
            qe="MAUVAIS" if r["mape_erp"]>50 else "MOYEN" if r["mape_erp"]>25 else "BON"
            ce={"MAUVAIS":"#dc2626","MOYEN":"#d97706","BON":"#16a34a"}[qe]
            cg="#16a34a" if gain>0 else "#dc2626"
            rows.append([art[:22],str(r["n"]),f"{r['mean']:,.0f}",f"{r['std']:,.0f}",f"{r['cv']:.1f}%",
                         f"{'+' if r['trend']>=0 else ''}{r['trend']:.2f}",
                         "Saisonniere" if r["seasonal"] else "Non-saison.",
                         f'<span style="color:{ce};font-weight:700">{r["mape_erp"]:.1f}% ({qe})</span>',
                         f"{r['les_mape']:.1f}%",
                         f'<span style="color:{cg};font-weight:700">{"+"+str(gain) if gain>0 else str(gain)}%</span>'])
            cls.append("")
        out.append(T(hd,rows,cls,"Statistiques & Qualite Prevision par Article"))
        out.append(S("Qualite prevision",[
            f"• <strong>{sum(1 for r in res.values() if r['mape_erp']>50)}</strong> article(s) MAPE > 50% (methode ERP inadaptee).",
            f"• LES Python ameliore la precision sur <strong>{sum(1 for r in res.values() if r['mape_erp']>r['les_mape'])}/{len(res)}</strong> articles.",
        ]))
        for art,r in res.items():
            hdf=["Periode","LES Python","Holt-Winters","ERP","Int bas (-15%)","Int haut (+15%)"]
            rf=[]
            for i in range(6):
                fv=r["fc_py"][i]; hw=r["fc_hw"][i] if i<len(r["fc_hw"]) else round(fv,0)
                ev=r["fc_erp"][i] if i<len(r["fc_erp"]) else None
                rf.append([f"M+{i+1}",f"{fv:,.0f}",f"{hw:,.0f}",
                           f"{ev:,.0f}" if ev else "—",f"{round(fv*.85,0):,.0f}",f"{round(fv*1.15,0):,.0f}"])
            out.append(T(hdf,rf, None, "Forecast 6 mois — {art[:22]}"))
            out.append(S(f"Forecast {art[:16]}",[
                f"• Tendance : <strong>{'+' if r['trend']>=0 else ''}{r['trend']:.2f} U/mois</strong>.",
                f"• Methode recommandee : <strong>{r['best']}</strong> (MAPE={min(r['les_mape'],r['hw_mape'],r['ma_mape']):.1f}%).",
                f"• M+1 : <strong>{r['fc_py'][0]:,.0f} U</strong> | M+6 : <strong>{r['fc_py'][-1]:,.0f} U</strong>.",
            ]))
    return "".join(out)

def dem_methods(dfs):
    res=demand_calc(dfs)
    if not res: return '<div class="ae">Aucune donnee.</div>'
    hd=["Article","LES MAE","LES MAPE%","LES RMSE","HW MAE","HW MAPE%","HW RMSE","MA MAE","MA MAPE%","Meilleure"]
    rows=[]; cls=[]
    for art,r in res.items():
        bst=r["best"]
        def hl(v,is_b): return f'<strong style="color:#16a34a">{v}</strong>' if is_b else str(v)
        rows.append([art[:22],
                     hl(f"{r['les_mae']:.1f}",bst=="LES"),hl(f"{r['les_mape']:.1f}%",bst=="LES"),hl(f"{r['les_rmse']:.1f}",bst=="LES"),
                     hl(f"{r['hw_mae']:.1f}",bst=="HW"),hl(f"{r['hw_mape']:.1f}%",bst=="HW"),hl(f"{r['hw_rmse']:.1f}",bst=="HW"),
                     hl(f"{r['ma_mae']:.1f}",bst=="MA"),hl(f"{r['ma_mape']:.1f}%",bst=="MA"),
                     f'<strong style="color:var(--navy)">{bst}</strong>'])
        cls.append("")
    out=[T(hd,rows,cls,"Comparaison Methodes de Prevision — MAE MAPE RMSE")]
    bc={"LES":0,"HW":0,"MA":0}
    for r in res.values(): bc[r["best"]]+=1
    winner=max(bc,key=bc.get)
    out.append(S("Meilleure methode",[
        f"• LES meilleure sur <strong>{bc['LES']}</strong> art. | HW sur <strong>{bc['HW']}</strong> | MA sur <strong>{bc['MA']}</strong>.",
        f"• Methode globalement recommandee : <strong>{winner}</strong>.",
        f"• MAPE ERP moyen actuel : <strong>{round(sum(r['mape_erp'] for r in res.values())/len(res),1)}%</strong>.",
        f"• Critere de selection : MAPE minimum (erreur relative absolue moyenne).",
    ]))
    return "".join(out)

def dem_anomalies(dfs):
    res=demand_calc(dfs)
    if not res: return '<div class="ae">Aucune donnee.</div>'
    out=[]
    for art,r in res.items():
        h=r["hist"]; v=h.values.astype(float)
        mn=np.mean(v); std=np.std(v)
        up=mn+2*std; lo=max(0,mn-2*std)
        anom=[(str(h.index[i]),round(float(v[i]),0)) for i in range(len(v)) if v[i]>up or v[i]<lo]
        if not anom:
            out.append(f'<div class="ag"><strong>{art[:28]}</strong> : aucune anomalie (seuil ±2σ = [{lo:,.0f} — {up:,.0f}]).</div>')
            continue
        hd=["Periode","Valeur","Seuil bas","Seuil haut","Type","Ecart σ"]
        rows=[]
        for per,val in anom:
            typ="PIC" if val>up else "CREUX"
            ec=round(abs(val-mn)/std,1) if std>0 else 0
            col="#dc2626" if typ=="PIC" else "#d97706"
            rows.append([per,f"{val:,.0f}",f"{lo:,.0f}",f"{up:,.0f}",
                         f'<span style="color:{col};font-weight:700">{typ}</span>',f"{ec:.1f}σ"])
        out.append(T(hd,rows, None, "Anomalies — {art[:22]}"))
        out.append(S(f"Anomalies {art[:16]}",[
            f"• <strong>{len(anom)}</strong> anomalie(s) sur {len(v)} periodes.",
            f"• Moyenne : <strong>{mn:,.0f} U</strong> | Sigma : <strong>{std:,.0f} U</strong>.",
            "• Ces anomalies peuvent biaiser les previsions — verifier avec les metiers.",
        ]))
    return "".join(out)

def dem_mape_top(dfs):
    res=demand_calc(dfs)
    if not res: return '<div class="ae">Aucune donnee.</div>'
    worst=max(res.items(),key=lambda x:x[1]["mape_erp"])
    art,r=worst
    hd=["Methode","MAE","MAPE %","RMSE","Recommandee"]
    rows=[
        ["ERP actuel",f"{r['mae_erp']:.1f}",f"{r['mape_erp']:.1f}%","—","NON"],
        [f"LES (α={r['les_alpha']})",f"{r['les_mae']:.1f}",f"{r['les_mape']:.1f}%",f"{r['les_rmse']:.1f}","OUI" if r["best"]=="LES" else "NON"],
        ["Holt-Winters",f"{r['hw_mae']:.1f}",f"{r['hw_mape']:.1f}%",f"{r['hw_rmse']:.1f}","OUI" if r["best"]=="HW" else "NON"],
        ["Moyenne Mobile",f"{r['ma_mae']:.1f}",f"{r['ma_mape']:.1f}%",f"{r['ma_rmse']:.1f}","OUI" if r["best"]=="MA" else "NON"],
    ]
    out=[f'<div class="ae"><strong>Article avec MAPE le plus eleve : {art[:28]}</strong> — MAPE ERP = {r["mape_erp"]:.1f}%</div>']
    out.append(T(hd,rows, None, "Comparaison methodes — {art[:22]}"))
    gain=round(r["mape_erp"]-min(r["les_mape"],r["hw_mape"],r["ma_mape"]),1)
    out.append(S(f"Analyse {art[:16]}",[
        f"• MAPE ERP actuel : <strong>{r['mape_erp']:.1f}%</strong> — methode inadaptee.",
        f"• Meilleure methode Python : <strong>{r['best']}</strong> — MAPE = <strong>{min(r['les_mape'],r['hw_mape'],r['ma_mape']):.1f}%</strong>.",
        f"• Gain potentiel : <strong>-{gain:.1f}%</strong> de MAPE.",
        f"• CV = <strong>{r['cv']:.1f}%</strong> — serie {'tres variable' if r['cv']>40 else 'moderement variable'}.",
    ]))
    return "".join(out)

def dem_forecast(dfs):
    res=demand_calc(dfs)
    if not res: return '<div class="ae">Aucune donnee.</div>'
    out=[]
    for art,r in res.items():
        hd=["Periode","LES Python","Holt-Winters","ERP","Int. bas -15%","Int. haut +15%","Methode rec."]
        rows=[]
        for i in range(6):
            fv=r["fc_py"][i]; hw=r["fc_hw"][i] if i<len(r["fc_hw"]) else round(fv,0)
            ev=r["fc_erp"][i] if i<len(r["fc_erp"]) else None
            bst_v=fv if r["best"]=="LES" else hw
            rows.append([f"M+{i+1}",f"{fv:,.0f}",f"{hw:,.0f}",
                         f"{ev:,.0f}" if ev else "—",
                         f"{round(fv*.85,0):,.0f}",f"{round(fv*1.15,0):,.0f}",
                         f'<strong>{bst_v:,.0f}</strong>'])
        out.append(T(hd,rows, None, "Forecast 6 mois — {art[:22]}"))
        out.append(S(f"Forecast {art[:16]}",[
            f"• Tendance reelle : <strong>{'+' if r['trend']>=0 else ''}{r['trend']:.2f} U/mois</strong>.",
            f"• Methode recommandee : <strong>{r['best']}</strong>.",
            f"• M+1 estime : <strong>{r['fc_py'][0]:,.0f} U</strong> | M+6 : <strong>{r['fc_py'][-1]:,.0f} U</strong>.",
        ]))
    return "".join(out)

# ── FINANCE ───────────────────────────────────────────────────────────────────
def fin_auto(dfs):
    out=[]; total_profit=0
    for sh,df in dfs.items():
        df=df.dropna(how="all").reset_index(drop=True)
        nc=[c for c in df.select_dtypes(include=[np.number]).columns if df[c].dropna().shape[0]>0]
        sc_c=df.select_dtypes(exclude=[np.number]).columns.tolist()
        if not nc: continue
        mg=next((c for c in nc if any(k in c.lower() for k in ["marge","margin"])),None)
        vl=next((c for c in nc if any(k in c.lower() for k in ["volume","forecast","qty","sales"])),None)
        pc=sc_c[0] if sc_c else None
        if mg and vl and pc:
            hd=["Produit","Volume","Marge Unit.","Profit Total","Taux marge %","Statut"]
            rows=[]; cls=[]
            for _,row in df.iterrows():
                vol=cn(row[vl]); marg=cn(row[mg])
                if vol<=0 and marg<=0: continue
                profit=round(vol*marg,0); total_profit+=profit
                taux=round(marg/max(vol,1)*100,1)
                st_c="DEFICIT" if profit<0 else "ATTENTION" if taux<10 else "OK"
                col={"DEFICIT":"#dc2626","ATTENTION":"#d97706","OK":"#16a34a"}[st_c]
                rows.append([str(row[pc])[:20],f"{vol:,.0f}",f"{marg:,.2f}",f"{profit:,.0f}",f"{taux:.1f}%",
                             f'<span style="color:{col};font-weight:700">{st_c}</span>'])
                cls.append("surge" if profit<0 else "alrt" if taux<10 else "")
            out.append(T(hd,rows,cls,f"P&L par Produit — {sh}"))
            out.append(S("Finance",[
                f"• Profit total : <strong>{total_profit:,.0f}</strong>.",
                f"• Produits deficitaires : <strong>{sum(1 for r in rows if 'DEFICIT' in str(r))}</strong>.",
                f"• Produits marge critique (<10%) : <strong>{sum(1 for r in rows if 'ATTENTION' in str(r))}</strong>.",
            ]))
        else:
            for nc_col in nc[:3]:
                col_d=df[nc_col].dropna(); col_d=col_d[col_d!=0]
                if len(col_d)>0:
                    out.append(f'<div style="font-size:.8rem;margin:.2rem 0"><strong>{nc_col}</strong> : Total={col_d.sum():,.1f} | Moy={col_d.mean():,.1f} | Max={col_d.max():,.1f}</div>')
    if not out: out.append('<div class="aw">Aucune colonne Volume et Marge detectees. Verifie le format du fichier.</div>')
    return "".join(out)

# ── DASHBOARD ─────────────────────────────────────────────────────────────────
def render_dashboard(agent, dfs):
    try: import plotly.graph_objects as go
    except: st.warning("Installer plotly"); return
    LAY=dict(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="#f8f9fc",
             font=dict(color="#1a1a2e",family="JetBrains Mono",size=10),
             margin=dict(l=0,r=0,t=32,b=0),
             xaxis=dict(gridcolor="#e8ebf2",tickangle=-45,linecolor="#d0d5e8"),
             legend=dict(bgcolor="rgba(0,0,0,0)",font=dict(size=9)))
    LAY_Y=dict(**LAY,yaxis=dict(gridcolor="#e8ebf2",linecolor="#d0d5e8"))
    if agent=="production":
        mrp=mrp_calc(dfs,{}); p=mrp["p"]; W=mrp["weeks"]
        ms=max(mrp["sat"]); mi=min(mrp["inv_e"]); ns=sum(1 for s in mrp["status"] if s=="SURCHARGE")
        # Filtres
        fa,fb=st.columns(2)
        with fa:
            wsel=st.multiselect("Semaines",W,default=W,key=f"dwk_{agent}",label_visibility="collapsed")
        with fb:
            ssel=st.multiselect("Statut",["SURCHARGE","ALERTE","OK"],default=["SURCHARGE","ALERTE","OK"],key=f"dst_{agent}",label_visibility="collapsed")
        idx=[i for i,w in enumerate(W) if w in wsel and mrp["status"][i] in ssel]
        Wf=[W[i] for i in idx]
        k1,k2,k3,k4,k5=st.columns(5)
        k1.metric("Surcharges",f"{ns}/{len(W)}")
        k2.metric("Sat max",f"{ms:.0f}%")
        k3.metric("Stock min",f"{mi:,.0f} U","RUPTURE" if mi<0 else "OK")
        k4.metric("Max nominal",f"{p['max_u']:.0f} U/sem")
        k5.metric("Max +25%HS",f"{p['cap_v']*1.25/p['var_v']:.0f} U/sem")
        g1,g2=st.columns(2)
        with g1:
            bc=["#dc2626" if mrp["status"][i]=="SURCHARGE" else "#d97706" if mrp["status"][i]=="ALERTE" else "#16a34a" for i in idx]
            fig=go.Figure()
            fig.add_trace(go.Bar(x=Wf,y=[mrp["charge"][i] for i in idx],marker_color=bc,name="Charge PHR",opacity=.85))
            fig.add_trace(go.Scatter(x=Wf,y=[mrp["cap"][i] for i in idx],mode="lines",name="Capacite",line=dict(color="#dc2626",width=2,dash="dash")))
            fig.update_layout(**LAY_Y,height=255,title=dict(text="Charge PHR vs Capacite",font=dict(size=10)))
            st.plotly_chart(fig,use_container_width=True)
        with g2:
            sc2=["#dc2626" if mrp["inv_e"][i]<0 else "#16a34a" for i in idx]
            fig2=go.Figure()
            fig2.add_trace(go.Bar(x=Wf,y=[mrp["inv_e"][i] for i in idx],marker_color=sc2,opacity=.85))
            fig2.add_hline(y=0,line_color="#dc2626",line_dash="dash")
            fig2.update_layout(**LAY_Y,height=255,title=dict(text="Stock projete",font=dict(size=10)))
            st.plotly_chart(fig2,use_container_width=True)
        g3,g4=st.columns(2)
        with g3:
            fig3=go.Figure()
            fig3.add_trace(go.Scatter(x=Wf,y=[mrp["sat"][i] for i in idx],fill="tozeroy",
                                      fillcolor="rgba(217,119,6,.1)",line=dict(color="#d97706",width=2)))
            fig3.add_hline(y=100,line_color="#dc2626",line_dash="dash")
            fig3.add_hline(y=85,line_color="#d97706",line_dash="dot")
            fig3.update_layout(**LAY,height=235,
                               yaxis=dict(gridcolor="#e8ebf2",ticksuffix="%",linecolor="#d0d5e8"),
                               title=dict(text="Saturation capacite %",font=dict(size=10)))
            st.plotly_chart(fig3,use_container_width=True)
        with g4:
            fig4=go.Figure()
            fig4.add_trace(go.Bar(x=Wf,y=[mrp["net"][i] for i in idx],name="Besoins nets",marker_color="#7c3aed",opacity=.8))
            fig4.add_trace(go.Bar(x=Wf,y=[mrp["po"][i] for i in idx],name="Planned Orders",marker_color="#2563eb",opacity=.7))
            fig4.update_layout(**LAY_Y,height=235,barmode="group",title=dict(text="Besoins nets & PO",font=dict(size=10)))
            st.plotly_chart(fig4,use_container_width=True)
    elif agent in ("demande","marketing"):
        res=demand_calc(dfs); CLRS=["#1e3a8a","#16a34a","#ea580c","#7c3aed","#d97706"]
        fa,fb=st.columns(2)
        with fa:
            asel=st.multiselect("Articles",list(res.keys()),default=list(res.keys()),key=f"da_{agent}",label_visibility="collapsed")
        with fb:
            nfc=st.slider("Forecast (mois)",1,6,6,key=f"df_{agent}",label_visibility="collapsed")
        resf={a:r for a,r in res.items() if a in asel}
        if not resf: st.info("Selectionne au moins un article."); return
        fig5=go.Figure()
        for idx,(art,r) in enumerate(resf.items()):
            h=r["hist"]; col=CLRS[idx%len(CLRS)]
            fig5.add_trace(go.Scatter(x=list(h.index),y=list(h.values),name=art[:18],
                                      mode="lines+markers",line=dict(color=col,width=2),marker=dict(size=3)))
        fig5.update_layout(**LAY_Y,height=280,title=dict(text="Historique reel par article",font=dict(size=10)))
        st.plotly_chart(fig5,use_container_width=True)
        g1,g2=st.columns(2)
        with g1:
            arts=list(resf.keys()); mapes=[resf[a]["mape_erp"] for a in arts]; lm=[resf[a]["les_mape"] for a in arts]
            mc=["#dc2626" if m>50 else "#d97706" if m>25 else "#16a34a" for m in mapes]
            fig6=go.Figure()
            fig6.add_trace(go.Bar(x=[a[:16] for a in arts],y=mapes,name="MAPE ERP",marker_color=mc,opacity=.85))
            fig6.add_trace(go.Bar(x=[a[:16] for a in arts],y=lm,name="LES Python",marker_color="#2563eb",opacity=.7))
            fig6.add_hline(y=25,line_color="#d97706",line_dash="dot")
            fig6.add_hline(y=50,line_color="#dc2626",line_dash="dash")
            fig6.update_layout(**LAY_Y,height=250,barmode="group",title=dict(text="MAPE ERP vs LES Python",font=dict(size=10)))
            st.plotly_chart(fig6,use_container_width=True)
        with g2:
            fig7=go.Figure()
            for idx,(art,r) in enumerate(resf.items()):
                col=CLRS[idx%len(CLRS)]
                fig7.add_trace(go.Scatter(x=[f"M+{i+1}" for i in range(nfc)],y=r["fc_py"][:nfc],
                                          name=art[:16],mode="lines+markers",line=dict(color=col,width=2),marker=dict(size=6)))
            fig7.update_layout(**LAY_Y,height=250,title=dict(text=f"Forecast {nfc} mois LES Python",font=dict(size=10)))
            st.plotly_chart(fig7,use_container_width=True)
        # Heatmap
        MN=list(resf.values())[0]["MN"]
        hd=[]; ha=[]
        for art,r in resf.items():
            if r["factors"] and len(r["factors"])>=6:
                hd.append([r["factors"].get(m,1.0) for m in range(12)]); ha.append(art[:18])
        if hd:
            fig8=go.Figure(go.Heatmap(z=hd,x=MN,y=ha,zmid=1.0,
                colorscale=[[0,"#fef2f2"],[0.5,"#f0f2f7"],[1,"#f0fdf4"]],
                text=[[f"{v:.2f}x" for v in row] for row in hd],
                texttemplate="%{text}",textfont=dict(size=9)))
            fig8.update_layout(**LAY,height=200,title=dict(text="Facteurs saisonniers (1.0 = moyenne)",font=dict(size=10)))
            st.plotly_chart(fig8,use_container_width=True)
    else:
        st.info("Dashboard disponible pour Production, Demande et Marketing.")

# ── ORCHESTRATEUR — analyse automatique de tous les agents ────────────────────
def orchestrate(scenario="SITUATION NOMINALE"):
    disc=[]; ts=lambda: datetime.now().strftime("%H:%M:%S")
    def add(ag,c): disc.append({"agent":ag,"content":c,"ts":ts()}); st.session_state.disc=disc.copy()
    add("ORCH",f"<strong>Scenario</strong> : {scenario} — Analyse de tous les agents...")
    summaries={}
    for ag in ["marketing","demande","production","finance"]:
        add(ag.upper(),"Calcul en cours...")
        dfs_ag=get_dfs(ag)
        if not dfs_ag:
            disc[-1]["content"]="Aucune donnee pour cet agent."; st.session_state.disc=disc.copy(); continue
        try:
            if ag=="production":
                mrp=mrp_calc(dfs_ag,{})
                p=mrp["p"]; ns=sum(1 for s in mrp["status"] if s=="SURCHARGE"); ms=max(mrp["sat"]); mi=min(mrp["inv_e"])
                hs25=round(p["cap_v"]*1.25/p["var_v"],0)
                facts=f"cap={p['cap_v']:.0f}PHR max={p['max_u']:.0f}U/sem {ns}/19 surcharges sat={ms:.0f}% stock_min={mi:.0f}U hs25={hs25:.0f}U"
                summaries["production"]=facts
                cmt=groq("Agent Production. 5 lignes : bilan surcharges, stock, 2 actions concretes chiffrees (qui fait quoi dans quel delai).",
                         f"Scenario: {scenario}\n{facts}",400)
                disc[-1]["content"]=cmt
            elif ag in ("demande","marketing"):
                dem=demand_calc(dfs_ag)
                summ=" | ".join(f"{a[:14]}: mape={r['mape_erp']:.0f}% les={r['les_mape']:.0f}% trend={r['trend']:+.1f}" for a,r in dem.items())
                total=sum(r["mean"] for r in dem.values())
                summaries[ag]=summ
                cmt=groq(f"Agent {ag}. 5 lignes : volume total {total:,.0f}U/periode, qualite prevision, 2 actions concretes (qui fait quoi).",
                         f"Scenario: {scenario}\n{summ}",400)
                disc[-1]["content"]=cmt
            else:
                df_txt="\n".join(f"=={sh}==\n{df.head(8).to_string(index=False)}" for sh,df in dfs_ag.items())
                summaries["finance"]=df_txt[:400]
                cmt=groq("Agent Finance. 5 lignes : rentabilite globale, risques, 2 actions concretes chiffrees.",
                         f"Scenario: {scenario}\n{df_txt[:1500]}",400)
                disc[-1]["content"]=cmt
            st.session_state.disc=disc.copy()
        except Exception as e:
            disc[-1]["content"]=f"Erreur : {e}"; st.session_state.disc=disc.copy()
    # Synthese orchestrateur avec plan d'action
    all_s="\n\n".join(f"=={d['agent']}==\n{d['content']}" for d in disc if d["agent"]!="ORCH")
    add("ORCH","Synthese et plan d'action...")
    sys_orch="""COO S&OP. Sur base des analyses des 4 agents, produis :
1. BILAN (2 lignes) : situation globale chiffree
2. RISQUES : liste 3 risques CRITIQUE/IMPORTANT/MINEUR avec impact chiffre
3. DECISION GO/NO-GO par domaine (1 ligne par domaine)
4. PLAN D'ACTION : 5 actions concretes avec Responsable - Delai - Indicateur
5. VERDICT FINAL : GO / NO-GO / GO CONDITIONNEL avec condition precise
Sois concis et decisionnaire. Chaque action doit etre SPECIFIQUE et MESURABLE."""
    verdict=groq(sys_orch,f"Scenario: {scenario}\n\n{all_s[:2500]}",800)
    disc[-1]["content"]=verdict; st.session_state.disc=disc.copy()

# ── RENDER CHAT ────────────────────────────────────────────────────────────────
def render_chat(agent):
    msgs=st.session_state.chats.get(agent,[])
    abbr={"marketing":"MKT","demande":"DEM","production":"PRD","finance":"FIN","orchestrateur":"ORC"}.get(agent,"AGT")
    if not msgs:
        st.markdown('<div style="color:#6b7299;font-size:.79rem;text-align:center;padding:1.2rem 0">Charge un fichier puis clique sur un bouton d\'analyse.</div>',unsafe_allow_html=True)
        return
    for m in msgs[-25:]:
        if m["role"]=="user":
            st.markdown(f'<div class="msg-u"><div class="bub bub-u">{fmt(m["content"])}</div></div>',unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="msg-a"><div class="av">{abbr}</div><div class="bub bub-a">{fmt(m["content"])}</div></div>',unsafe_allow_html=True)

def render_disc():
    disc=st.session_state.disc
    if not disc:
        st.markdown('<div style="color:#6b7299;font-size:.79rem;text-align:center;padding:1.2rem 0">Lance l\'analyse S&OP pour voir la discussion inter-agents.</div>',unsafe_allow_html=True)
        return
    for item in disc:
        st.markdown(
            f'<div class="msg-a" style="padding:.3rem 0;border-bottom:1px solid var(--bg2)">'
            f'<div class="av">{item["agent"][:3]}</div>'
            f'<div style="flex:1"><div style="font-size:.67rem;font-family:JetBrains Mono,monospace;color:var(--navy);font-weight:700;margin-bottom:.08rem">'
            f'{item["agent"]} <span style="color:var(--mu);font-weight:400">{item["ts"]}</span></div>'
            f'<div style="font-size:.79rem;line-height:1.58">{fmt(item["content"])}</div></div></div>',
            unsafe_allow_html=True)

# ── BUTTONS MAP ────────────────────────────────────────────────────────────────
BTNS={
    "marketing":[
        ("Analyse complete","__MKT_AUTO__"),
        ("Dashboard","__DASHBOARD__"),
        ("Produits en declin","Quels produits sont en declin ? Tendances baissières et chiffres."),
        ("Meilleurs mois promo","Meilleurs mois pour les promotions ? Facteurs saisonniers."),
        ("Impact promo -20%","Calcule l'impact d'une promotion -20% sur le volume et le CA."),
    ],
    "demande":[
        ("Analyse complete","__DEM_AUTO__"),
        ("Dashboard","__DASHBOARD__"),
        ("Meilleure methode","__DEM_METHODS__"),
        ("Anomalies historique","__DEM_ANOM__"),
        ("MAPE le plus eleve","__DEM_MAPE__"),
        ("Forecast 6 mois","__DEM_FC__"),
    ],
    "production":[
        ("Analyse & MRP complet","__PRD_MRP__"),
        ("Dashboard","__DASHBOARD__"),
        ("Surcharges uniquement","__PRD_SURGE__"),
        ("Simulation +30%","__PRD_SIM30__"),
        ("Stock securite","Calcule le stock de securite optimal : SS = Z x sigma x racine(LT)."),
    ],
    "finance":[
        ("Analyse complete","__FIN_AUTO__"),
        ("Dashboard","__DASHBOARD__"),
        ("Rentabilite","Profit par produit (Volume x Marge). Classe par rentabilite."),
        ("Seuil rentabilite","Seuil de rentabilite par produit : CF / (Prix - Cout variable)."),
        ("Alertes marges","Produits marge insuffisante : CRITIQUE < 5%, ATTENTION 5-10%, SAIN > 10%."),
    ],
}
CAPS={
    "marketing":    ["Classement portefeuille","Saisonnalite calculee","Simulation promotions","Alertes declin"],
    "demande":      ["LES optimise α=0.1-0.9","MAPE/MAE/RMSE vs ERP","Forecast 6 mois","Comparaison 3 methodes"],
    "production":   ["MRP complet Python","19 periodes sans cellule vide","5 options chiffrees","Stock projete"],
    "finance":      ["P&L Volume x Marge","Seuil rentabilite","Alertes marges","Impact scenarios"],
    "orchestrateur":["Analyse auto tous agents","Plan d'action concret","GO/NO-GO chiffre","Rapport S&OP final"],
}

def do_action(agent, q, dfs, sc_txt):
    """Execute l'action et retourne uniquement le resultat demande."""
    if q=="__MKT_AUTO__":   return dem_auto(dfs,"marketing")
    elif q=="__DEM_AUTO__":  return dem_auto(dfs,"demande")
    elif q=="__DEM_METHODS__": return dem_methods(dfs)
    elif q=="__DEM_ANOM__":  return dem_anomalies(dfs)
    elif q=="__DEM_MAPE__":  return dem_mape_top(dfs)
    elif q=="__DEM_FC__":    return dem_forecast(dfs)
    elif q=="__PRD_MRP__":   return prod_mrp(dfs,"")
    elif q=="__PRD_SURGE__": return prod_surcharges(dfs)
    elif q=="__PRD_SIM30__": return prod_sim30(dfs)
    elif q=="__FIN_AUTO__":  return fin_auto(dfs)
    else:
        df_txt="\n".join(f"=={sh}==\n{df.head(12).to_string(index=False)}" for sh,df in dfs.items())
        return groq(f"Agent {agent} S&OP. Reponds en 5-7 lignes a la question. Chiffres exacts. PAS de tableau generique.",
                    f"Donnees:\n{df_txt[:2500]}\nScenario: {sc_txt}\nQuestion: {q}",500)

# ── ONGLET AGENT ────────────────────────────────────────────────────────────────
def render_tab(agent):
    dfs=get_dfs(agent); has=bool(dfs)

    # ── LIGNE 1 : Titre (gauche) | Import COMPACT (droite) ─────────────
    row_l, row_r = st.columns([3, 1])
    with row_l:
        pill=f'<span class="pill-ok">Charge</span>' if has else ""
        st.markdown(f'<div style="display:flex;align-items:center;gap:.38rem;padding:.15rem 0">'
                    f'<span style="font-weight:800;font-size:.88rem;color:var(--navy)">{agent.upper()}</span>'
                    f'{pill}</div>',unsafe_allow_html=True)
    with row_r:
        # Import compact dans une petite colonne
        st.markdown('<div style="font-size:.62rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--mu);font-family:JetBrains Mono,monospace;margin-bottom:.1rem">Import</div>',unsafe_allow_html=True)
        up=st.file_uploader(f"up {agent}",type=["xlsx","xls"],key=f"up_{agent}",label_visibility="collapsed")
        if up is not None and st.session_state.files.get(agent)!=up.name:
            dfl,err=load_file(agent,up)
            if err: st.error(f"Erreur : {err}")
            else: add_msg(agent,"agent",f"Fichier <strong>{up.name}</strong> charge — {len(dfl)} feuille(s). Clique sur un bouton d'action."); st.rerun()
        if has: st.markdown(f'<div class="fbadge">{st.session_state.files.get(agent,"")[:18]}</div>',unsafe_allow_html=True)

    # ── LIGNE 2 : Boutons — UNIQUEMENT si fichier charge ──────────────
    if has:
        sc_txt=st.session_state.get(f"sc_{agent}","SITUATION NOMINALE")
        btns=BTNS.get(agent,[])
        # Boutons sur une seule ligne bien alignée
        cols=st.columns(len(btns))
        clicked_btn=None
        for i,(lbl,q) in enumerate(btns):
            with cols[i]:
                # Style primaire via CSS inline pour éviter les div wrappers
                btn_style="background:var(--navy);color:#fff;border:none;font-weight:700" if i==0 else ""
                if st.button(lbl,key=f"btn_{agent}_{i}",use_container_width=True):
                    clicked_btn=(lbl,q)
        if clicked_btn:
            lbl,q=clicked_btn
            if q=="__DASHBOARD__":
                st.session_state.views[agent]="dashboard"; st.rerun()
            else:
                st.session_state.views[agent]="chat"
                # ── CLEF : on efface le chat et on met UNIQUEMENT ce résultat ──
                st.session_state.chats[agent]=[]
                add_msg(agent,"user",lbl)
                with st.spinner(f"Calcul : {lbl}..."):
                    result=do_action(agent,q,dfs,sc_txt)
                add_msg(agent,"agent",result); st.rerun()
    else:
        st.markdown('<div style="height:.25rem"></div>',unsafe_allow_html=True)

    st.markdown('<hr style="border:none;border-top:1px solid var(--br);margin:.28rem 0 .38rem">',unsafe_allow_html=True)

    # ── LAYOUT gauche / droite ─────────────────────────────────────────
    L,R=st.columns([1,2.8],gap="small")
    with L:
        st.markdown('<div class="slbl">Scenario</div>',unsafe_allow_html=True)
        sc_type=st.radio("Scenario",["Nominal","Alea production","Pic demande","Personnalise"],
                         key=f"sc_type_{agent}",label_visibility="collapsed")
        sc_txt="SITUATION NOMINALE"
        if "Alea" in sc_type:
            pct=st.slider("Baisse cap %",10,90,30,key=f"sc_p_{agent}",label_visibility="collapsed")
            sc_txt=f"CRISE : Capacite -{pct}%"
            st.markdown(f'<div class="aw">{sc_txt}</div>',unsafe_allow_html=True)
        elif "Pic" in sc_type:
            pct=st.slider("Hausse dem %",10,150,50,key=f"sc_p2_{agent}",label_visibility="collapsed")
            sc_txt=f"PIC DEMANDE : +{pct}%"
            st.markdown(f'<div class="aw">{sc_txt}</div>',unsafe_allow_html=True)
        elif "Personnalise" in sc_type:
            sc_txt=st.text_input("Scenario","",key=f"sc_txt_{agent}",label_visibility="collapsed",placeholder="Decris le scenario...")
        st.session_state[f"sc_{agent}"]=sc_txt
        st.markdown('<div class="slbl" style="margin-top:.45rem">Capacites</div>',unsafe_allow_html=True)
        for cap in CAPS.get(agent,[]):
            st.markdown(f'<div class="cap"><span class="cap-dot">+</span><span>{cap}</span></div>',unsafe_allow_html=True)

    with R:
        view=st.session_state.views.get(agent,"chat")
        if view=="dashboard" and has:
            if st.button("Retour au chat",key=f"bk_{agent}",help="Retour"):
                st.session_state.views[agent]="chat"; st.rerun()
            with st.spinner("Dashboard..."):
                render_dashboard(agent,dfs)
        else:
            with st.container(height=415):
                render_chat(agent)
            c1,c2=st.columns([7,1])
            with c1:
                qi=st.text_input("Question",key=f"q_{agent}",label_visibility="collapsed",
                                 placeholder=f"Question a l'agent {agent}..." if has else "Charge un fichier d'abord...")
            with c2:
                st.markdown('<div class="btn-send">',unsafe_allow_html=True)
                send=st.button("->",key=f"s_{agent}")
                st.markdown('</div>',unsafe_allow_html=True)
            if send and qi.strip():
                if not has: st.warning("Charge un fichier.")
                else:
                    add_msg(agent,"user",qi.strip())
                    with st.spinner("Calcul..."):
                        if agent=="production":
                            mrp_b=mrp_calc(dfs,{}); ov=parse_ov(qi,mrp_b["weeks"])
                            result=prod_mrp(dfs,qi) if ov else do_action(agent,qi,dfs,st.session_state.get(f"sc_{agent}","SITUATION NOMINALE"))
                        else:
                            result=do_action(agent,qi,dfs,st.session_state.get(f"sc_{agent}","SITUATION NOMINALE"))
                    add_msg(agent,"agent",result); st.rerun()

# ── ORCHESTRATEUR ─────────────────────────────────────────────────────────────
def render_orchestrateur():
    has_any=any(bool(get_dfs(a)) for a in ["marketing","demande","production","finance"])

    row_l,row_r=st.columns([3,1])
    with row_l:
        pill=f'<span class="pill-ok">Donnees agents disponibles</span>' if has_any else ""
        st.markdown(f'<div style="display:flex;align-items:center;gap:.38rem;padding:.15rem 0">'
                    f'<span style="font-weight:800;font-size:.88rem;color:var(--navy)">ORCHESTRATEUR</span>'
                    f'{pill}</div>',unsafe_allow_html=True)
    with row_r:
        st.markdown('<div style="font-size:.62rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--mu);font-family:JetBrains Mono,monospace;margin-bottom:.1rem">Import global</div>',unsafe_allow_html=True)
        up=st.file_uploader("up orch",type=["xlsx","xls"],key="up_orch",label_visibility="collapsed")
        if up is not None and st.session_state.files.get("orchestrateur")!=up.name:
            dfl,err=load_file("orchestrateur",up)
            if err: st.error(f"Erreur : {err}")
            else:
                for a in ["marketing","demande","production","finance"]:
                    if not st.session_state.dfs.get(a):
                        st.session_state.dfs[a]=dfl; st.session_state.files[a]=up.name
                st.success(f"Partage a tous les agents."); st.rerun()
        if has_any: st.markdown('<div class="fbadge">Agents charges</div>',unsafe_allow_html=True)

    # Boutons orchestrateur — même pattern que les onglets agents
    sc_txt=st.session_state.get("sc_orch","SITUATION NOMINALE")
    ORCH_BTNS=[
        ("Lancer analyse S&OP","__ORCH_LAUNCH__"),
        ("Decision GO/NO-GO","__ORCH_GONO__"),
        ("Plan d'action","__ORCH_PLAN__"),
        ("Rapport S&OP","__ORCH_RAPPORT__"),
        ("Effacer","__ORCH_CLEAR__"),
    ]
    ocols=st.columns(len(ORCH_BTNS))
    clicked_orch=None
    for i,(lbl,q) in enumerate(ORCH_BTNS):
        with ocols[i]:
            if st.button(lbl,key=f"bo{i}",use_container_width=True):
                clicked_orch=(lbl,q)
    if clicked_orch:
        lbl,q=clicked_orch
        st.session_state.chats["orchestrateur"]=[]
        if q=="__ORCH_LAUNCH__":
            with st.spinner("Discussion inter-agents..."):
                orchestrate(sc_txt)
            st.rerun()
        elif q=="__ORCH_GONO__":
            add_msg("orchestrateur","user",lbl)
            data=""
            for ag in ["production","demande","marketing","finance"]:
                d=get_dfs(ag)
                if d:
                    try:
                        if ag=="production": mrp=mrp_calc(d,{}); data+=f"PROD: {sum(1 for s in mrp['status'] if s=='SURCHARGE')} surcharges, sat={max(mrp['sat']):.0f}%, stock_min={min(mrp['inv_e']):.0f}U\n"
                        elif ag in ("demande","marketing"): dem=demand_calc(d); data+=f"{ag.upper()}: {len(dem)} articles, mape_moy={round(sum(r['mape_erp'] for r in dem.values())/len(dem),1) if dem else 0}%\n"
                    except: pass
            result=groq("COO S&OP. Tableau decision par domaine : Domaine | Situation chiffree | Decision (GO/NO-GO) | Action immediate | Delai. Verdict global en 1 phrase.",
                        f"Scenario: {sc_txt}\n{data}",500)
            add_msg("orchestrateur","agent",result); st.rerun()
        elif q=="__ORCH_PLAN__":
            add_msg("orchestrateur","user",lbl)
            data=""
            for ag in ["production","demande","marketing"]:
                d=get_dfs(ag)
                if d:
                    try:
                        if ag=="production": mrp=mrp_calc(d,{}); data+=f"PROD: {sum(1 for s in mrp['status'] if s=='SURCHARGE')} surcharges, stock_min={min(mrp['inv_e']):.0f}U\n"
                        else: dem=demand_calc(d); data+=f"{ag.upper()}: {len(dem)} articles\n"
                    except: pass
            result=groq("COO S&OP. Plan d'action en 6 etapes : Action | Responsable | Delai | Indicateur succes. Specifique et chiffre.",
                        f"Scenario: {sc_txt}\n{data}",600)
            add_msg("orchestrateur","agent",result); st.rerun()
        elif q=="__ORCH_RAPPORT__":
            add_msg("orchestrateur","user",lbl)
            with st.spinner("Generation rapport..."):
                orchestrate(sc_txt)
            synth="\n\n".join(f"=={d['agent']}==\n{d['content']}" for d in st.session_state.disc)
            result=groq("COO S&OP. Rapport executif : 1) Executive Summary 2) Situation par domaine 3) Top 3 risques 4) GO/NO-GO 5) Plan 3 semaines avec responsables.",
                        f"Scenario: {sc_txt}\n\n{synth[:2500]}",800)
            add_msg("orchestrateur","agent",result); st.rerun()
        elif q=="__ORCH_CLEAR__":
            st.session_state.disc=[]; st.rerun()

    st.markdown('<hr style="border:none;border-top:1px solid var(--br);margin:.28rem 0 .38rem">',unsafe_allow_html=True)
    L,R=st.columns([1,2.8],gap="small")
    with L:
        st.markdown('<div class="slbl">Scenario</div>',unsafe_allow_html=True)
        sc_type=st.radio("Scenario orch",["Nominal","Alea production -30%","Pic demande +50%","Personnalise"],
                         key="sc_type_orch",label_visibility="collapsed")
        sc_txt2="SITUATION NOMINALE"
        if "Alea" in sc_type: sc_txt2="CRISE : Capacite reduite 30%"
        elif "Pic" in sc_type: sc_txt2="PIC DEMANDE : +50%"
        elif "Personnalise" in sc_type: sc_txt2=st.text_input("Scenario orch txt","",key="sc_orch_txt",label_visibility="collapsed",placeholder="Decris...")
        if sc_txt2 not in ("SITUATION NOMINALE",""):
            st.markdown(f'<div class="aw">{sc_txt2}</div>',unsafe_allow_html=True)
        st.session_state["sc_orch"]=sc_txt2
        st.markdown('<div class="slbl" style="margin-top:.45rem">Statut agents</div>',unsafe_allow_html=True)
        for ag in ["marketing","demande","production","finance"]:
            has_a=bool(get_dfs(ag)); fn=st.session_state.files.get(ag,"")
            col="#16a34a" if has_a else "#dc2626"
            st.markdown(f'<div class="cap"><span style="color:{col};font-weight:700;font-size:.7rem">{"OK" if has_a else "XX"}</span>'
                        f'<span style="font-weight:600">{ag.capitalize()}</span>'
                        f'{"<span style=\"color:var(--mu);font-size:.68rem\">"+fn[:12]+"</span>" if has_a else ""}</div>',
                        unsafe_allow_html=True)
        st.markdown('<div class="slbl" style="margin-top:.45rem">Capacites</div>',unsafe_allow_html=True)
        for cap in CAPS["orchestrateur"]:
            st.markdown(f'<div class="cap"><span class="cap-dot">+</span><span>{cap}</span></div>',unsafe_allow_html=True)

    with R:
        sub=st.tabs(["Discussion inter-agents","Chat direct"])
        with sub[0]:
            with st.container(height=390):
                render_disc()
        with sub[1]:
            with st.container(height=330):
                render_chat("orchestrateur")
            c1,c2=st.columns([7,1])
            with c1:
                oq=st.text_input("Question orch",key="q_orch",label_visibility="collapsed",
                                 placeholder="Question ou ordre a l'Orchestrateur...")
            with c2:
                st.markdown('<div class="btn-send">',unsafe_allow_html=True)
                send_o=st.button("->",key="so")
                st.markdown('</div>',unsafe_allow_html=True)
            if send_o and oq.strip():
                add_msg("orchestrateur","user",oq.strip())
                with st.spinner("Analyse des donnees reelles..."):
                    # Construit un contexte COMPLET avec les vraies données
                    real_context=""
                    for ag in ["production","demande","marketing","finance"]:
                        d=get_dfs(ag)
                        if not d: continue
                        try:
                            if ag=="production":
                                mrp=mrp_calc(d,{})
                                p=mrp["p"]
                                ns=sum(1 for s in mrp["status"] if s=="SURCHARGE")
                                real_context+=f"\n=== PRODUCTION ===\n"
                                real_context+=f"Ressource: Fill-L1, Cap={p['cap_v']:.0f} PHR/sem, Max={p['max_u']:.0f} U/sem\n"
                                real_context+=f"Surcharges: {ns}/{len(mrp['weeks'])} | Sat max: {max(mrp['sat']):.1f}% | Stock min: {min(mrp['inv_e']):,.0f} U\n"
                                for i,w in enumerate(mrp["weeks"]):
                                    real_context+=f"{w}: Gross={mrp['gross'][i]:.0f}U, Charge={mrp['charge'][i]:.1f}PHR, Surplus={mrp['surplus'][i]:.1f}, Sat={mrp['sat'][i]:.1f}%, Stock={mrp['inv_e'][i]:.0f}U, {mrp['status'][i]}\n"
                            elif ag in ("demande","marketing"):
                                dem=demand_calc(d)
                                real_context+=f"\n=== DEMANDE ({len(dem)} articles) ===\n"
                                for art,r in dem.items():
                                    real_context+=f"Article: {art}\n"
                                    real_context+=f"  N={r['n']} periodes | Moy={r['mean']:.0f}U | Std={r['std']:.0f} | CV={r['cv']:.1f}% | Tendance={r['trend']:+.2f}/mois\n"
                                    real_context+=f"  MAPE ERP={r['mape_erp']:.1f}% | LES MAPE={r['les_mape']:.1f}% | Gain={round(r['mape_erp']-r['les_mape'],1):.1f}%\n"
                                    real_context+=f"  Forecast M+1={r['fc_py'][0]:.0f}U | M+6={r['fc_py'][-1]:.0f}U\n"
                                    # Données brutes pour vérification
                                    h=r["hist"]
                                    real_context+=f"  Historique: {dict(list(zip([str(i) for i in h.index[:6]],[round(float(v),0) for v in h.values[:6]])))}"
                                    real_context+=f" ... derniere valeur={r['last']:.0f}U\n"
                            elif ag=="finance":
                                for sh,df in d.items():
                                    real_context+=f"\n=== FINANCE ({sh}) ===\n"
                                    real_context+=df.head(10).to_string(index=False)+"\n"
                        except Exception as e:
                            real_context+=f"Erreur calcul {ag}: {e}\n"
                    
                    sc_now=st.session_state.get("sc_orch","SITUATION NOMINALE")
                    sys_prompt="""Tu es l'Orchestrateur S&OP d'AlBrain Consulting.
REGLE ABSOLUE : Utilise UNIQUEMENT les donnees fournies. 
- Cite les vrais noms d'articles (ex: 1138146-148-CULL)
- Cite les vrais chiffres (ex: MAPE=60.24%, moy=4905U)
- Ne jamais inventer "Article 1, Article 2" 
- Si une modification est demandee, verifie dans les donnees si c'est justifie
- Reponds en 5-8 lignes max. PAS de liste generique.
- Pour chaque recommandation : chiffre l'impact concret."""
                    result=groq(sys_prompt,
                               f"DONNEES REELLES:\n{real_context[:3000]}\n\nScenario: {sc_now}\nQuestion: {oq.strip()}",
                               600)
                add_msg("orchestrateur","agent",result); st.rerun()

# ── TOPBAR ─────────────────────────────────────────────────────────────────────
logo_path=Path(__file__).parent/"albrain_logo.png"
if logo_path.exists():
    logo_b64=base64.b64encode(logo_path.read_bytes()).decode()
    logo_html=f'<img src="data:image/png;base64,{logo_b64}" style="height:38px;object-fit:contain">'
else:
    logo_html=(
        '<svg width="145" height="38" viewBox="0 0 145 38" xmlns="http://www.w3.org/2000/svg">' +
        '<rect x="1" y="1" width="34" height="34" rx="3" fill="#fff" stroke="#1e3a8a" stroke-width="2.5"/>' +
        '<text x="4" y="14" font-family="Georgia,serif" font-size="9" fill="#1e3a8a">[</text>' +
        '<text x="9" y="14" font-family="Arial,sans-serif" font-size="10" fill="#1e3a8a" font-weight="700">AL</text>' +
        '<text x="26" y="14" font-family="Georgia,serif" font-size="9" fill="#1e3a8a">]</text>' +
        '<line x1="4" y1="18" x2="30" y2="18" stroke="#1e3a8a" stroke-width="1"/>' +
        '<line x1="4" y1="28" x2="30" y2="28" stroke="#1e3a8a" stroke-width="1"/>' +
        '<text x="41" y="21" font-family="Arial,sans-serif" font-size="17" fill="#1e3a8a" font-weight="800" letter-spacing="1">BRAIN</text>' +
        '<text x="41" y="33" font-family="Arial,sans-serif" font-size="7.5" fill="#6b7299" letter-spacing="2.5">CONSULTING</text>' +
        '</svg>'
    )

try:
    _key=st.secrets.get("GROQ_API_KEY","") or os.environ.get("GROQ_API_KEY","")
    _ok=bool(_key)
except: _ok=False

st.markdown(f"""
<div class="tb">
  {logo_html}
  <div>
    <div class="tb-name">AL<span>BRAIN</span> Consulting</div>
    <div style="font-size:.68rem;color:var(--mu)">S&OP AI Platform</div>
  </div>
  <div style="margin-left:auto;font-size:.7rem;font-family:'JetBrains Mono',monospace;
    color:{"#16a34a" if _ok else "#dc2626"}">
    {"Groq connecte" if _ok else "Groq non configure — verifier secrets.toml"}
  </div>
</div>
""", unsafe_allow_html=True)

# ── ONGLETS ────────────────────────────────────────────────────────────────────
tabs=st.tabs(["Marketing","Demande","Production","Finance","Orchestrateur"])
with tabs[0]: render_tab("marketing")
with tabs[1]: render_tab("demande")
with tabs[2]: render_tab("production")
with tabs[3]: render_tab("finance")
with tabs[4]: render_orchestrateur()