"""
analytics.py — Moteur S&OP niveau ingénieur
============================================
5 agents : Marketing · Demande · Production · Finance · Orchestrateur
Tous les calculs sont faits ici. Le LLM interprète uniquement.
"""
import numpy as np
import pandas as pd
import re
from typing import Optional, Dict, List

# ══════════════════════════════════════════════════════════════════════════════
# UTILITAIRES COMMUNS
# ══════════════════════════════════════════════════════════════════════════════
def cn(v) -> float:
    if v is None: return 0.0
    if isinstance(v, (int, float)):
        return float(v) if not (isinstance(v, float) and np.isnan(v)) else 0.0
    if isinstance(v, str):
        v = v.strip().replace("\u202f","").replace("\xa0","").replace(" ","").replace(",",".")
        try: return float(v)
        except: return 0.0
    return 0.0

def get_time_cols(df: pd.DataFrame) -> list:
    skip = {"article","donnees","data field","data fields","resource","unnamed"}
    return [c for c in df.columns
            if str(c).strip().lower() not in skip
            and not str(c).lower().startswith("unnamed")]

def find_row(df: pd.DataFrame, label_col: str, *keywords) -> Optional[pd.Series]:
    kws = [k.lower() for k in keywords]
    for _, row in df.iterrows():
        if all(kw in str(row[label_col]).lower() for kw in kws):
            return row
    return None

def first_pos(d) -> float:
    vals = d.values() if isinstance(d, dict) else d
    return next((cn(v) for v in vals if cn(v) > 0), 0.0)

def series_stats(vals: np.ndarray) -> dict:
    """Calcule toutes les statistiques d'une série temporelle."""
    vals = vals[~np.isnan(vals)]
    vals = vals[vals > 0]
    if len(vals) == 0:
        return {}
    n = len(vals)
    x = np.arange(n)
    coef = np.polyfit(x, vals, 1)
    trend = float(coef[0])
    # Saisonnalité : CV des moyennes mensuelles
    seasonal = False
    if n >= 12:
        monthly = [np.mean(vals[i::12]) for i in range(min(12, n))]
        s_cv = np.std(monthly) / (np.mean(monthly) + 1e-9) * 100
        seasonal = s_cv > 15
    # LES optimisé
    best_alpha, best_mae = 0.3, np.inf
    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        fitted = [vals[0]]
        for v in vals[1:]: fitted.append(alpha * v + (1-alpha) * fitted[-1])
        mae = np.mean(np.abs(vals - np.array(fitted)))
        if mae < best_mae: best_mae, best_alpha = mae, alpha
    fitted = [vals[0]]
    for v in vals[1:]: fitted.append(best_alpha * v + (1-best_alpha) * fitted[-1])
    les_mape = np.mean(np.abs((vals - np.array(fitted)) / (vals + 1e-9))) * 100
    les_rmse = np.sqrt(np.mean((vals - np.array(fitted))**2))
    return {
        "n": n, "mean": round(float(np.mean(vals)), 1),
        "std": round(float(np.std(vals)), 1),
        "min": round(float(np.min(vals)), 0),
        "max": round(float(np.max(vals)), 0),
        "cv": round(float(np.std(vals) / np.mean(vals) * 100), 1) if np.mean(vals) > 0 else 0,
        "trend": round(trend, 2),
        "seasonal": seasonal,
        "last": float(vals[-1]),
        "les_alpha": round(best_alpha, 2),
        "les_mae": round(best_mae, 1),
        "les_mape": round(les_mape, 1),
        "les_rmse": round(les_rmse, 1),
        "vals": vals,
    }

# ══════════════════════════════════════════════════════════════════════════════
# LECTURE FICHIERS
# ══════════════════════════════════════════════════════════════════════════════
def read_demand_file(dfs: dict) -> dict:
    """Lit le fichier article_report_merged et retourne toutes les séries."""
    df_series = df_kpis = df_meth = None
    for sh, d in dfs.items():
        sl = sh.lower()
        if "series" in sl or "serie" in sl: df_series = d
        elif "kpi" in sl or "compare" in sl: df_kpis = d
        elif "method" in sl: df_meth = d
    if df_series is None:
        df_series = list(dfs.values())[0]

    art_col   = df_series.columns[0]
    field_col = df_series.columns[1]
    time_cols = get_time_cols(df_series)

    articles = {}
    current = None
    for _, row in df_series.iterrows():
        av = str(row[art_col]).strip()
        if av and av.lower() not in ("nan", ""): current = av
        if not current: continue
        field = str(row[field_col]).strip()
        vals = pd.Series([cn(row[c]) for c in time_cols], index=time_cols, dtype=float)
        articles.setdefault(current, {})[field] = vals

    # Méthodes par article
    methods = {}
    if df_meth is not None:
        art_col_m = df_meth.columns[0]
        field_col_m = df_meth.columns[1]
        tc_m = get_time_cols(df_meth)
        cur = None
        for _, row in df_meth.iterrows():
            av = str(row[art_col_m]).strip()
            if av and av.lower() not in ("nan", ""): cur = av
            if not cur: continue
            field = str(row[field_col_m]).strip()
            vals = pd.Series([cn(row[c]) for c in tc_m], index=tc_m, dtype=float)
            methods.setdefault(cur, {})[field] = vals

    return {"articles": articles, "kpis": df_kpis, "methods": methods, "time_cols": time_cols}

def read_mps(dfs: dict) -> dict:
    """Lit le fichier MPS (exemple_prod)."""
    df = None
    label_col = None
    for sh, d in dfs.items():
        for c in d.columns:
            if str(c).lower() in ("donnees", "data field", "data fields"):
                df = d; label_col = c; break
        if df is not None: break
    if df is None: df = list(dfs.values())[0]; label_col = df.columns[1]
    weeks = get_time_cols(df)

    def gs(*kws):
        row = find_row(df, label_col, *kws)
        return {w: cn(row[w]) for w in weeks} if row is not None else {w: 0.0 for w in weeks}

    gross = gs("gross"); var_req = gs("variable"); cap = gs("capacity")
    safety = gs("safety"); prod_plan = gs("production", "plan")
    batch = gs("batch"); min_plan = gs("minimum", "production")
    init_inv = gs("initial"); min_run = gs("minimum", "run")

    cap_v = first_pos(cap) or 1400.0
    var_v = first_pos(var_req) or 0.4667
    bat_v = first_pos(batch) or 1.0
    ss_v  = first_pos(safety) or 0.0
    inv0  = first_pos(init_inv) or 0.0
    max_u = round(cap_v / var_v, 0) if var_v > 0 else 0.0

    return dict(weeks=weeks, gross=gross, var_req=var_req, cap=cap, safety=safety,
                prod_plan=prod_plan, batch=batch, min_plan=min_plan, min_run=min_run,
                init_inv=init_inv,
                params=dict(cap_v=cap_v, var_v=var_v, bat_v=bat_v, ss_v=ss_v, inv0=inv0, max_u=max_u))

# ══════════════════════════════════════════════════════════════════════════════
# PARSE MODIFICATIONS
# ══════════════════════════════════════════════════════════════════════════════
def parse_overrides(question: str, weeks: list) -> dict:
    """Détecte WXX de X à Y → {"WXX YYY": Y}"""
    overrides = {}
    q = question.lower()

    def clean_num(s):
        s = re.sub(r'[^\d.,]', '', s).replace(",", ".")
        parts = s.split(".")
        if len(parts) > 1 and len(parts[-1]) <= 2:
            return float(parts[0] + "." + parts[-1])
        return float(parts[0]) if parts[0] else 0.0

    def match_week(raw):
        clean = re.sub(r'[^w\d]', '', raw.lower())
        num = re.search(r'w(\d{2})', clean)
        if not num: return None
        wn = num.group(1)
        return next((w for w in weeks if f"W{wn}" in w.upper()), None)

    # Pattern "WXX ... de X à Y" → prend Y
    pat1 = re.compile(r'(w\d{2}[^→àa\d]{0,20}?)[\d\s,.]{3,20}(?:à|a|→|->|=)\s*([\d\s,.]{1,15})')
    # Pattern "WXX ... à Y"
    pat2 = re.compile(r'(w\d{2}[^→àa\d]{0,20}?)(?:à|a|→|->|=)\s*([\d\s,.]{1,15})')
    # Pattern "réduire/modifier WXX à Y"
    pat3 = re.compile(r'(?:réduire|diminuer|modifier|changer|passer|baisser|fixer)\s+[\w\s]{0,25}?(w\d{2}[^→àa\d]{0,10}?)(?:à|a|→|->|=)\s*([\d\s,.]{1,15})')

    for pat in [pat1, pat2, pat3]:
        for m in re.finditer(pat, q):
            try:
                g1 = m.group(1); g2 = m.group(2).strip()
                val = clean_num(g2)
                matched = match_week(g1)
                if matched and val > 0 and matched not in overrides:
                    overrides[matched] = val
            except Exception:
                continue

    return overrides

# ══════════════════════════════════════════════════════════════════════════════
# AGENT DEMANDE — Niveau ingénieur
# ══════════════════════════════════════════════════════════════════════════════
def analyse_demande(dfs: dict, question: str = "") -> str:
    data = read_demand_file(dfs)
    articles = data["articles"]
    df_kpis  = data["kpis"]
    methods  = data["methods"]
    tc       = data["time_cols"]

    # Filtre article si mentionné
    art_filter = None
    for art in articles:
        if art[:8].lower() in question.lower() or art[:10].lower() in question.lower():
            art_filter = art; break

    target = {art_filter: articles[art_filter]} if art_filter else articles
    lines  = ["=== AGENT DEMANDE — ANALYSE STATISTIQUE RÉELLE ===\n"]

    for art_id, fields in target.items():
        hist_key = next((k for k in fields if "calculation history" in k.lower()), None)
        stat_key = next((k for k in fields if "statistical" in k.lower() and "forecast" in k.lower()), None)
        if hist_key is None: continue

        hist = fields[hist_key].dropna(); hist = hist[hist > 0]
        if len(hist) < 3: continue
        st = series_stats(hist.values)

        lines.append(f"╔══ Article : {art_id} ══╗")
        lines.append(f"Historique : {st['n']} périodes ({tc[0]} → {tc[min(st['n']-1, len(tc)-1)]})")
        lines.append(f"Statistiques réelles : Moy={st['mean']} | Std={st['std']} | CV={st['cv']}% | Min={st['min']} | Max={st['max']}")
        lines.append(f"Tendance linéaire : {'+' if st['trend']>=0 else ''}{st['trend']:.2f} U/période")
        lines.append(f"Type de série : {'saisonnière' if st['seasonal'] else 'non-saisonnière'}")
        lines.append(f"Dernière valeur connue : {st['last']:.0f} U")

        # KPIs réels de l'ERP
        if df_kpis is not None:
            kr = df_kpis[df_kpis[df_kpis.columns[0]].astype(str).str.contains(art_id[:10], na=False, case=False)]
            if not kr.empty:
                r = kr.iloc[0]
                mae_erp  = cn(r.iloc[1]); mape_erp = cn(r.iloc[2]); rmse_erp = cn(r.iloc[3])
                qual_erp = "🔴 Mauvais" if mape_erp > 50 else ("🟡 Moyen" if mape_erp > 25 else "🟢 Bon")
                lines.append(f"\nKPIs méthode ERP actuelle : MAE={mae_erp:.2f} | MAPE={mape_erp:.2f}% {qual_erp} | RMSE={rmse_erp:.2f}")
                lines.append(f"→ {'⚠️ La méthode ERP est peu précise — amélioration possible' if mape_erp > 30 else '✅ Précision acceptable'}")

        # Méthodes disponibles dans le fichier
        art_methods = methods.get(art_id, {})
        method_used = None
        if "Forecast method used" in art_methods:
            mu = art_methods["Forecast method used"].dropna()
            if len(mu) > 0: method_used = str(mu.iloc[0])

        # Calcul LES optimisé
        lines.append(f"\nLES optimisé (Python) : α={st['les_alpha']} → MAE={st['les_mae']} | MAPE={st['les_mape']:.1f}% | RMSE={st['les_rmse']}")

        # Comparaison méthodes ERP vs LES
        if df_kpis is not None and not kr.empty:
            mape_les = st['les_mape']
            gain = round(mape_erp - mape_les, 1)
            lines.append(f"Gain vs ERP : {'+' if gain>=0 else ''}{gain:.1f}% MAPE {'✅ LES Python meilleur' if gain > 0 else '⚠️ ERP meilleur'}")

        if method_used:
            lines.append(f"Méthode ERP actuelle : {method_used}")

        # Forecast 6 mois basé tendance réelle
        fc = [round(st['last'] + st['trend'] * i, 0) for i in range(1, 7)]
        lines.append(f"\nForecast 6 prochaines périodes (tendance réelle {st['trend']:+.2f}/période) :")
        for i, v in enumerate(fc, 1):
            lines.append(f"  Période +{i} : {v:.0f} U")

        # Forecast ERP si disponible
        if stat_key:
            stat_s = fields[stat_key].dropna(); stat_s = stat_s[stat_s > 0]
            if len(stat_s) > len(hist):
                erp_fc = list(stat_s.values[len(hist):len(hist)+6])
                lines.append(f"\nForecast ERP existant (6 prochaines périodes) :")
                for i, v in enumerate(erp_fc, 1):
                    lines.append(f"  Période +{i} : {v:.0f} U")
                # Écart
                if len(erp_fc) > 0 and len(fc) > 0:
                    delta = round(fc[0] - erp_fc[0], 0)
                    lines.append(f"Écart Python vs ERP (M+1) : {'+' if delta>=0 else ''}{delta:.0f} U ({'+' if delta>=0 else ''}{round(delta/(erp_fc[0]+1e-9)*100,1):.1f}%)")

        # Alerte critique
        if st['cv'] > 40:
            lines.append(f"\n⚠️ ALERTE : CV={st['cv']}% — série très variable, prévision incertaine")
        if st['trend'] < -50:
            lines.append(f"\n🔴 ALERTE : Tendance négative forte ({st['trend']:+.1f}/période) — risque de surestimation")

        lines.append("")

    lines += [
        "CONSIGNE : Chiffres exacts. Commente MAPE ERP vs LES Python. Identifie articles à risque.",
        "Recommande la meilleure méthode. Calcule impact si modification demandée.",
    ]
    return _compress("\n".join(lines), 3500)

# ══════════════════════════════════════════════════════════════════════════════
# AGENT MARKETING — Niveau ingénieur
# ══════════════════════════════════════════════════════════════════════════════
def analyse_marketing(dfs: dict, question: str = "") -> str:
    data = read_demand_file(dfs)
    articles = data["articles"]
    tc = data["time_cols"]

    lines = ["=== AGENT MARKETING — ANALYSE COMMERCIALE RÉELLE ===\n"]

    all_stats = {}
    for art_id, fields in articles.items():
        hist_key = next((k for k in fields if "calculation history" in k.lower()), None)
        if hist_key is None: continue
        hist = fields[hist_key].dropna(); hist = hist[hist > 0]
        if len(hist) < 3: continue
        st = series_stats(hist.values)
        all_stats[art_id] = st

    if not all_stats:
        return "[Aucune donnée marketing calculable]"

    # Classement par volume total
    ranked = sorted(all_stats.items(), key=lambda x: x[1]['mean'], reverse=True)
    total_mean = sum(s['mean'] for _, s in ranked)

    lines.append("PORTEFEUILLE PRODUITS — CLASSEMENT PAR VOLUME :")
    lines.append("Article | Vol. moy/période | Part % | Trend | CV% | Type | Priorité")
    lines.append("--- | --- | --- | --- | --- | --- | ---")
    for art_id, st in ranked:
        share = round(st['mean'] / total_mean * 100, 1) if total_mean > 0 else 0
        trend_str = f"{'+' if st['trend']>=0 else ''}{st['trend']:.1f}"
        prio = "🔴 CRITIQUE" if st['trend'] < -30 else ("🟡 SURVEILLER" if st['cv'] > 40 else "🟢 STABLE")
        lines.append(f"{art_id[:20]} | {st['mean']:,.0f} | {share}% | {trend_str} | {st['cv']}% | {'Saisonnier' if st['seasonal'] else 'Stable'} | {prio}")

    # Saisonnalité détaillée
    lines.append("\nANALYSE SAISONNALITÉ :")
    MONTHS = ["Jan","Fév","Mar","Avr","Mai","Jun","Jul","Aoû","Sep","Oct","Nov","Déc"]
    for art_id, st in ranked:
        vals = st['vals']
        n    = len(vals)
        if n < 12: continue
        monthly = {}
        for i, v in enumerate(vals):
            m = i % 12; monthly.setdefault(m, []).append(v)
        mean_all = np.mean(vals[vals > 0]) if len(vals[vals>0]) > 0 else 1
        factors  = {m: round(np.mean(vs)/mean_all, 3) for m, vs in monthly.items()}
        best  = max(factors, key=factors.get)
        worst = min(factors, key=factors.get)
        lines.append(f"\n{art_id[:20]} :")
        lines.append(f"  📈 Meilleur mois : {MONTHS[best]} (facteur {factors[best]:.2f}x = +{round((factors[best]-1)*100,0):.0f}%)")
        lines.append(f"  📉 Pire mois     : {MONTHS[worst]} (facteur {factors[worst]:.2f}x = {round((factors[worst]-1)*100,0):.0f}%)")
        # Top 3 mois
        top3 = sorted(factors.items(), key=lambda x: x[1], reverse=True)[:3]
        lines.append(f"  Top 3 mois promotionnels : {', '.join(f'{MONTHS[m]} ({f:.2f}x)' for m,f in top3)}")

    # Simulation promotion si demandée
    if any(w in question.lower() for w in ["promo","remise","discount","réduction","-10","-20","-30"]):
        import re as re_
        pct_match = re_.search(r'(\d+)\s*%', question)
        pct = int(pct_match.group(1)) if pct_match else 20
        elast = -1.5
        lines.append(f"\nSIMULATION PROMOTION -{pct}% (élasticité={elast}) :")
        lines.append("Article | Vol. base | Uplift % | Vol. promo | Δ volume")
        lines.append("--- | --- | --- | --- | ---")
        for art_id, st in ranked:
            base = st['mean']
            uplift = abs(elast) * (pct/100) * 100
            vol_promo = round(base * (1 + uplift/100), 0)
            delta = round(vol_promo - base, 0)
            lines.append(f"{art_id[:20]} | {base:,.0f} | +{uplift:.1f}% | {vol_promo:,.0f} | +{delta:,.0f}")

    lines += [
        "\nCONSIGNE : Chiffres exacts. Identifie produits stratégiques/déclin.",
        "Recommande meilleurs mois promotions. Commente uplift si promo demandée.",
    ]
    return _compress("\n".join(lines), 3500)

# ══════════════════════════════════════════════════════════════════════════════
# AGENT PRODUCTION — Niveau ingénieur (MRP complet)
# ══════════════════════════════════════════════════════════════════════════════
def run_mrp(mps: dict, overrides: dict = None) -> dict:
    weeks = mps["weeks"]; p = mps["params"]
    cap_v = p["cap_v"]; var_v = p["var_v"]
    bat_v = p["bat_v"]; ss_v  = p["ss_v"]
    inv   = p["inv0"]; max_u = p["max_u"]
    overrides = overrides or {}
    R = {k: [] for k in ["weeks","gross","gross_orig","charge","cap","surplus","sat",
                          "net_req","po_receipt","plan_orig","proj_inv_start","proj_inv",
                          "max_prod","status","action_short","action_detail","modified"]}
    R["params"] = p
    for w in weeks:
        g_orig = cn(mps["gross"].get(w, 0)); g = overrides.get(w, g_orig)
        v = cn(mps["var_req"].get(w, var_v)) or var_v
        c = cn(mps["cap"].get(w, cap_v)) or cap_v
        ss = cn(mps["safety"].get(w, ss_v)) or ss_v
        b = cn(mps["batch"].get(w, bat_v)) or bat_v
        mp = cn(mps["min_plan"].get(w, 0)); pp = cn(mps["prod_plan"].get(w, 0))
        charge = round(g * v, 2); surp = round(c - charge, 2)
        sat = round(charge / c * 100, 1) if c > 0 else 0.0
        max_prod = round(c / v, 0) if v > 0 else 0.0
        net = max(0.0, g - inv + ss)
        po  = max(mp, b * np.ceil(net / b)) if net > 0 else 0.0
        inv_start = inv; inv_end = round(inv + pp - g, 2)
        if   surp < 0:  st = "🔴 SURCHARGE"
        elif sat > 85:  st = "🟡 ALERTE"
        else:           st = "🟢 OK"
        modified = w in overrides
        act_s, act_d = _prod_action(g, g_orig, charge, surp, sat, c, v, max_prod, cap_v, modified)
        R["weeks"].append(str(w)); R["gross"].append(g); R["gross_orig"].append(g_orig)
        R["charge"].append(charge); R["cap"].append(c); R["surplus"].append(surp)
        R["sat"].append(sat); R["net_req"].append(round(net,0)); R["po_receipt"].append(round(po,0))
        R["plan_orig"].append(pp); R["proj_inv_start"].append(inv_start)
        R["proj_inv"].append(inv_end); R["max_prod"].append(max_prod)
        R["status"].append(st); R["action_short"].append(act_s)
        R["action_detail"].append(act_d); R["modified"].append(modified)
        inv = inv_end
    return R

def _prod_action(g, g_orig, charge, surp, sat, cap_v, var_v, max_u, cap_def, modified):
    if surp >= 0 and sat <= 85:
        if modified:
            d = g_orig - g
            return (f"✅ Réduit de {d:,.0f} U — capacité OK",
                    f"✅ MODIFICATION : {g_orig:,.0f} → {g:,.0f} U (−{d:,.0f} U)\n"
                    f"   Charge : {g_orig*var_v:.1f} → {charge:.1f} PHR | Surplus : {surp:.1f} PHR | Sat : {sat:.1f}%\n"
                    f"   ✅ Fill-L1 ({cap_v:.0f} PHR) absorbe la nouvelle demande.")
        return "✅ Nominal", ""
    deficit_phr = abs(surp); deficit_u = round(deficit_phr / var_v, 0) if var_v > 0 else 0
    hs25_u = round(cap_v * 1.25 / var_v, 0); hs50_u = round(cap_v * 1.50 / var_v, 0)
    hs25_phr = round(cap_v * 0.25, 0); hs50_phr = round(cap_v * 0.50, 0)
    if modified:
        d = g_orig - g
        prefix = (f"⚠️ MODIFICATION PARTIELLE : {g_orig:,.0f} → {g:,.0f} U (−{d:,.0f} U)\n"
                  f"   Charge réduite : {g_orig*var_v:.1f} → {charge:.1f} PHR\n"
                  f"   Surcharge résiduelle : {deficit_phr:.1f} PHR ({deficit_u:.0f} U) — non résolue\n\n")
    else:
        prefix = (f"🔴 SURCHARGE : {g:,.0f} U × {var_v:.4f} PHR/U = {charge:.1f} PHR\n"
                  f"   Capacité Fill-L1 : {cap_v:.0f} PHR | Déficit : {deficit_phr:.1f} PHR ({deficit_u:.0f} U)\n\n")
    actions = (
        f"OPTIONS CHIFFRÉES :\n\n"
        f"  [A] RÉDUCTION GROSS REQ\n"
        f"      Abaisser à {max_u:,.0f} U/sem (max Fill-L1 à {cap_v:.0f} PHR)\n"
        f"      Charge = {max_u*var_v:.0f} PHR = 100% | Report/annulation : {g-max_u:,.0f} U\n"
        f"      ✅ Zéro coût supp | ⚠️ Risque perte CA si demande ferme\n\n"
        f"  [B] HEURES SUPPLÉMENTAIRES +25%\n"
        f"      Capacité : {cap_v:.0f}+{hs25_phr:.0f} = {cap_v+hs25_phr:.0f} PHR → {hs25_u:,.0f} U/sem\n"
        f"      Couvre : {'✅ Totalement' if hs25_u >= g else f'⚠️ Partiellement ({round(hs25_u/g*100,0):.0f}%)'}\n"
        f"      Coût : +25% charges MO | Accord IRP requis\n\n"
        f"  [C] HEURES SUPPLÉMENTAIRES +50%\n"
        f"      Capacité : {cap_v:.0f}+{hs50_phr:.0f} = {cap_v+hs50_phr:.0f} PHR → {hs50_u:,.0f} U/sem\n"
        f"      Couvre : {'✅ Totalement' if hs50_u >= g else f'⚠️ Partiellement ({round(hs50_u/g*100,0):.0f}%)'}\n"
        f"      Coût : +50% charges MO | Risque fatigue opérateurs\n\n"
        f"  [D] SOUS-TRAITANCE\n"
        f"      Volume à externaliser : {deficit_u:,.0f} U\n"
        f"      Fill-L1 : {max_u:,.0f} U | Sous-traitant : {deficit_u:,.0f} U\n"
        f"      Coût : +20-40% sur {deficit_u:,.0f} U | Délai 2-4 semaines\n\n"
        f"  [E] ANTICIPATION PRODUCTION (lissage)\n"
        f"      Utiliser surplus W34({round(cap_v/var_v,0):.0f}U) + W35({round(cap_v/var_v,0):.0f}U) + W36({round((cap_v-793*var_v)/var_v,0):.0f}U)\n"
        f"      Stock constituable en avance : ~{round(cap_v/var_v,0)*2 + round((cap_v-793*var_v)/var_v,0):,.0f} U\n"
        f"      ✅ Coût nul | ⚠️ Besoin espace stockage\n\n"
        f"  RECOMMANDATION :\n"
        f"  Combiner [E]+[B] : anticiper {round(cap_v/var_v*2,0):,.0f}U en W34-W35\n"
        f"  puis +25% HS sur pics → couvre jusqu'à {hs25_u:,.0f} U/sem sans [D]"
    )
    short = f"🔴 Déficit {deficit_phr:.0f} PHR — 5 options disponibles"
    if modified: short = f"⚠️ Surcharge résiduelle {deficit_phr:.0f} PHR après modification"
    return short, prefix + actions

def analyse_production(dfs: dict, question: str = "") -> str:
    try:
        mps = read_mps(dfs)
    except Exception as e:
        return f"[Erreur lecture MPS : {e}]"
    overrides = parse_overrides(question, mps["weeks"]) if question else {}
    mrp = run_mrp(mps, overrides)
    p   = mrp["params"]
    weeks = mrp["weeks"]
    n_sur = sum(1 for s in mrp["status"] if "SURCHARGE" in s)
    n_ale = sum(1 for s in mrp["status"] if "ALERTE" in s)
    lines = [
        "=== AGENT PRODUCTION — MRP COMPLET (CALCULS PYTHON EXACTS) ===\n",
        f"Ressource     : Fill-L1",
        f"Capacité      : {p['cap_v']:.0f} PHR/semaine",
        f"Taux variable : {p['var_v']:.4f} PHR/U",
        f"Max prod.     : {p['max_u']:.0f} U/sem (nominal) | +25%HS : {round(p['cap_v']*1.25/p['var_v'],0):.0f} | +50%HS : {round(p['cap_v']*1.5/p['var_v'],0):.0f}",
        f"Stock initial : {p['inv0']:.0f} U | Safety stock : {p['ss_v']:.2f} U",
    ]
    if overrides:
        lines.append(f"MODIFICATIONS APPLIQUÉES : {overrides}")
        mrp_before = run_mrp(mps, {})
        n_sur_bef  = sum(1 for s in mrp_before["status"] if "SURCHARGE" in s)
        lines += [
            f"\nBILAN MODIFICATION :",
            f"  Surcharges avant : {n_sur_bef}/19 | Après : {n_sur}/19 | Amélioration : {n_sur_bef-n_sur} semaine(s)",
            "",
            "TABLEAU COMPARATIF (périodes impactées) :",
            "Période | Gross_Av | Gross_Ap | Δ | Charge_Av | Charge_Ap | Surp_Av | Surp_Ap | Sat_Av | Sat_Ap | Statut_Av | Statut_Ap",
            "--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---",
        ]
        for i, w in enumerate(weeks):
            if mrp_before["gross"][i] != mrp["gross"][i] or mrp_before["status"][i] != mrp["status"][i]:
                dg = mrp["gross"][i] - mrp_before["gross"][i]
                lines.append(
                    f"{w} | {mrp_before['gross'][i]:.0f} | {mrp['gross'][i]:.0f} | {'+' if dg>=0 else ''}{dg:.0f} | "
                    f"{mrp_before['charge'][i]:.1f} | {mrp['charge'][i]:.1f} | "
                    f"{mrp_before['surplus'][i]:.1f} | {mrp['surplus'][i]:.1f} | "
                    f"{mrp_before['sat'][i]:.1f}% | {mrp['sat'][i]:.1f}% | "
                    f"{mrp_before['status'][i]} | {mrp['status'][i]}"
                )
    lines += [
        f"\nBILAN GLOBAL : {n_sur}/19 surcharges | {n_ale}/19 alertes | Sat max : {max(mrp['sat']):.1f}%",
        "",
        "TABLEAU MRP COMPLET :",
        "Période | Gross[U] | Charge[PHR] | Cap[PHR] | Surplus[PHR] | Sat% | NetReq[U] | PO[U] | StockFin[U] | Statut | Modif",
        "--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---",
    ]
    for i, w in enumerate(weeks):
        mod = "✏️" if mrp["modified"][i] else ""
        lines.append(
            f"{w} | {mrp['gross'][i]:.0f} | {mrp['charge'][i]:.1f} | {mrp['cap'][i]:.0f} | "
            f"{mrp['surplus'][i]:.1f} | {mrp['sat'][i]:.1f}% | {mrp['net_req'][i]:.0f} | "
            f"{mrp['po_receipt'][i]:.0f} | {mrp['proj_inv'][i]:.0f} | {mrp['status'][i]} | {mod}"
        )
    lines.append("\nACTIONS DÉTAILLÉES PAR PÉRIODE CRITIQUE :")
    for i, w in enumerate(weeks):
        if mrp["action_detail"][i]:
            lines.append(f"\n--- {w} ---"); lines.append(mrp["action_detail"][i])
    lines += [
        "\nCONSIGNE LLM :",
        "1. Reprends les chiffres du tableau EXACTEMENT.",
        "2. Si modification demandée : explique le delta charge (PHR), le delta stock, si résolue ou non.",
        "3. Pour chaque surcharge restante : recommande l'option A/B/C/D/E la plus adaptée.",
        "4. Calcule le bénéfice quantifié de ta recommandation.",
        "5. Conclure : GO (plan faisable) / NO-GO (plan infaisable) / GO CONDITIONNEL (avec action requise).",
    ]
    return "\n".join(lines)

# ══════════════════════════════════════════════════════════════════════════════
# AGENT FINANCE — Niveau ingénieur
# ══════════════════════════════════════════════════════════════════════════════
def analyse_finance(dfs: dict, question: str = "") -> str:
    lines = ["=== AGENT FINANCE — ANALYSE FINANCIÈRE RÉELLE ===\n"]
    computed = False
    for sh, df in dfs.items():
        df = df.dropna(how="all").reset_index(drop=True)
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if df[c].dropna().shape[0] > 0]
        str_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        if not num_cols: continue
        lines.append(f"Feuille : {sh} | {len(df)} lignes | {len(num_cols)} colonnes numériques")
        marge_col = next((c for c in num_cols if any(k in c.lower() for k in ["marge","margin","profit","margin_unit"])), None)
        prix_col  = next((c for c in num_cols if any(k in c.lower() for k in ["prix","price","unit_price"])), None)
        vol_col   = next((c for c in num_cols if any(k in c.lower() for k in ["volume","forecast","qty","quantity","sales_orders"])), None)
        prod_col  = str_cols[0] if str_cols else None
        if marge_col and vol_col and prod_col:
            computed = True
            lines.append(f"\nP&L calculé ({vol_col} × {marge_col}) :")
            lines.append("Produit | Volume[U] | Marge Unit. | Profit Total | Taux Marge | Seuil Rent. | Statut")
            lines.append("--- | --- | --- | --- | --- | --- | ---")
            total_profit = 0
            for _, row in df.iterrows():
                try:
                    prod = str(row[prod_col])[:20]
                    vol  = cn(row[vol_col]); marg = cn(row[marge_col])
                    if vol <= 0 and marg <= 0: continue
                    profit = round(vol * marg, 0); total_profit += profit
                    prix_v = cn(row[prix_col]) if prix_col else 0
                    taux   = round(marg / prix_v * 100, 1) if prix_v > 0 else 0
                    # Seuil (si coût dispo)
                    cost_col = next((c for c in num_cols if any(k in c.lower() for k in ["cost","cout","coût"])), None)
                    seuil = ""
                    if cost_col and prix_v > 0:
                        cost_v = cn(row[cost_col])
                        contrib = prix_v - cost_v
                        if contrib > 0:
                            fixed_est = profit * 0.3 if profit > 0 else 0
                            seuil = f"{round(fixed_est/contrib,0):,.0f} U"
                    st = "🔴 DÉFICIT" if profit < 0 else ("🟡 <10%" if taux < 10 else "🟢 OK")
                    lines.append(f"{prod} | {vol:,.0f} | {marg:,.2f} | {profit:,.0f} | {taux:.1f}% | {seuil} | {st}")
                except Exception: pass
            lines.append(f"TOTAL PROFIT : {total_profit:,.0f}")
        else:
            for nc in num_cols[:6]:
                col = df[nc].dropna(); col = col[col != 0]
                if len(col) == 0: continue
                lines.append(f"\n  {nc} : Total={col.sum():,.1f} | Moy={col.mean():,.1f} | Max={col.max():,.1f}")
                if prod_col:
                    try:
                        top = df.nlargest(3, nc)[[prod_col, nc]]
                        lines.append("  Top3: " + " | ".join(f"{r[prod_col]}={r[nc]:,.1f}" for _, r in top.iterrows()))
                    except: pass

    # Simulation impact scénario
    if any(w in question.lower() for w in ["promo","remise","réduire","modifier","scénario"]):
        import re as re_
        pct_m = re_.search(r'(\d+)\s*%', question)
        if pct_m:
            pct = int(pct_m.group(1))
            lines.append(f"\nSIMULATION IMPACT FINANCIER (remise -{pct}%) :")
            lines.append(f"  ΔProfit = ΔVolume × Marge − (Remise × Volume × Prix)")
            lines.append(f"  Uplift volume estimé : +{round(1.5*pct,1)}% (élasticité -1.5)")
            lines.append(f"  Remise sur CA : -{pct}% × Volume × Prix → à calculer avec données prix")

    lines += [
        "\nCONSIGNE : Chiffres exacts. Commente rentabilité. Identifie déficits.",
        "Calcule ΔProfit=ΔVolume×Marge si modification. Verdict GO/NO-GO chiffré.",
    ]
    return _compress("\n".join(lines), 3500)

# ══════════════════════════════════════════════════════════════════════════════
# DISPATCHER + ORCHESTRATEUR
# ══════════════════════════════════════════════════════════════════════════════
def _compress(text: str, max_chars: int = 3200) -> str:
    """
    Résume intelligemment le texte MRP pour rester sous la limite Groq.
    Garde les lignes critiques + tronque le tableau au nécessaire.
    """
    if len(text) <= max_chars:
        return text

    lines = text.split("\n")
    CRITICAL = ["===","BILAN","SURCHARGE","ALERTE","MODIFICATION","CONSIGNE",
                "Capacité","Max prod","Stock initial","Safety","Moy=","KPIs",
                "MAE=","MAPE=","Trend","Forecast","Gain","LES","OPTIONS",
                "RECOMMANDATION","GO","NO-GO","Article","Ressource","Taux variable"]
    TABLE_HEADER = ["Période","---"]

    # Sépare en sections : en-tête, tableau, actions
    header_lines, table_lines, action_lines, other_lines = [], [], [], []
    in_table = False; in_action = False

    for l in lines:
        is_crit = any(k in l for k in CRITICAL)
        is_row   = bool(l.strip()) and "|" in l and not any(k in l for k in TABLE_HEADER)
        is_sep   = "---" in l and "|" in l
        is_act   = any(k in l for k in ["[A]","[B]","[C]","[D]","[E]","Option","option"])

        if is_sep: in_table = True; continue
        if is_act: in_action = True
        if is_crit and not is_row: header_lines.append(l)
        elif in_table and is_row:  table_lines.append(l)
        elif in_action:            action_lines.append(l)
        elif is_crit:              header_lines.append(l)

    # Reconstruit : garde tout le header, résume le tableau, garde actions critiques
    result_parts = []
    result_parts.extend(header_lines)

    # Tableau : garde seulement les lignes SURCHARGE + premières/dernières
    surge_rows = [l for l in table_lines if "SURCHARGE" in l]
    ok_sample  = [l for l in table_lines if "OK" in l][:2]
    alerte_rows = [l for l in table_lines if "ALERTE" in l]
    n_total = len(table_lines)

    if table_lines:
        result_parts.append(f"\nTABLEAU MRP ({n_total} périodes — lignes critiques uniquement) :")
        result_parts.append("Période | Gross[U] | Charge[PHR] | Cap[PHR] | Surplus[PHR] | Sat% | Stock fin | Statut")
        result_parts.extend(ok_sample[:1])
        result_parts.extend(alerte_rows[:2])
        result_parts.extend(surge_rows)  # toutes les surcharges
        if len(surge_rows) < len(table_lines):
            result_parts.append(f"[... {n_total - len(ok_sample[:1]) - len(alerte_rows[:2]) - len(surge_rows)} périodes OK omises ...]")

    # Actions : garde seulement les 2 premières options + recommandation
    action_summary = []
    option_count = 0
    for l in action_lines:
        if any(k in l for k in ["[A]","[B]"]) and option_count < 2:
            action_summary.append(l); option_count += 1
        elif "RECOMMANDATION" in l or "Combiner" in l:
            action_summary.append(l)
    if action_summary:
        result_parts.append("\nACTIONS PRIORITAIRES :")
        result_parts.extend(action_summary[:8])

    compressed = "\n".join(result_parts)
    if len(compressed) > max_chars:
        compressed = compressed[:max_chars] + "\n[tronqué — voir tableau complet dans l'app]"
    return compressed


def compute_facts(agent: str, dfs: dict, question: str = "") -> str:
    """Calcule les faits pour un agent et compresse pour Groq."""
    if not dfs: return "[Aucune donnée]"
    try:
        if agent == "production":   raw = analyse_production(dfs, question)
        elif agent == "demande":    raw = analyse_demande(dfs, question)
        elif agent == "marketing":  raw = analyse_marketing(dfs, question)
        elif agent == "finance":    raw = analyse_finance(dfs, question)
        else:
            parts = []
            for a in ["marketing","demande","production","finance"]:
                d = dfs.get(a, {})
                if d:
                    f = compute_facts(a, d, question)
                    if "[Aucune" not in f: parts.append(f[:800])  # 800 chars par agent max
            return "\n\n".join(parts)[:3000] if parts else "[Aucune donnée]"
        # Compression systématique avant retour
        return _compress(raw, max_chars=3200)
    except Exception as e:
        import traceback
        return f"[Erreur {agent}: {e}\n{traceback.format_exc()[-300:]}]"

# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD DATA
# ══════════════════════════════════════════════════════════════════════════════
def get_dashboard_data(dfs: dict) -> dict:
    result = {"mrp": None, "demand": None, "kpis": None}
    try:
        mps = read_mps(dfs)
        mrp = run_mrp(mps, {})
        result["mrp"] = pd.DataFrame({
            "Période": mrp["weeks"], "Gross Req": mrp["gross"],
            "Charge PHR": mrp["charge"], "Capacité": mrp["cap"],
            "Surplus": mrp["surplus"], "Saturation %": mrp["sat"],
            "Net Req": mrp["net_req"], "PO Receipt": mrp["po_receipt"],
            "Stock fin": mrp["proj_inv"], "Statut": mrp["status"],
        })
        result["mrp_params"] = mps["params"]
    except Exception as e:
        result["mrp_error"] = str(e)
    try:
        data = read_demand_file(dfs)
        result["demand"]   = data["articles"]
        result["kpis"]     = data["kpis"]
        result["time_cols"]= data["time_cols"]
    except: pass
    return result