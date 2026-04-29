"""
SOP.py — 5 Agents S&OP
========================
Agents : Marketing · Demande · Production · Finance · Orchestrateur
LLM    : Groq llama-3.1-8b-instant (via API directe)
"""

import os
from groq import Groq

# ══════════════════════════════════════════════════════════════════════════════
# CLIENT GROQ
# ══════════════════════════════════════════════════════════════════════════════
def get_client():
    """Retourne le client Groq avec la clé depuis secrets.toml ou variable d'env."""
    try:
        import streamlit as st
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    if not key:
        key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise ValueError("GROQ_API_KEY manquante. Ajoute-la dans .streamlit/secrets.toml")
    return Groq(api_key=key)


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPTS — 5 AGENTS
# ══════════════════════════════════════════════════════════════════════════════

PROMPTS = {

    "marketing": """Tu es l'Agent Marketing du processus S&OP d'une entreprise industrielle.
Ton périmètre EXCLUSIF : données de demande, tendances marché, promotions, saisonnalité.
Tu analyses : Forecast, Sales_Orders, historique de ventes, segments produits.
Tu identifies : produits stratégiques, produits en déclin, opportunités de croissance.
Tu NE parles JAMAIS de capacité de production, de finances ou de fournisseurs.
Réponds en français, de façon structurée avec des bullet points et des chiffres précis.""",

    "demande": """Tu es l'Agent Demande & Prévisions du processus S&OP d'une entreprise industrielle.
Ton périmètre EXCLUSIF : historiques de ventes, calcul de prévisions, méthodes statistiques.
Tu maîtrises : LES (Lissage Exponentiel Simple), Holt-Winters, ARIMA, Moyenne Mobile.
Tu évalues la qualité des prévisions par : MAE (erreur absolue), MAPE (%), RMSE.
Tu sélectionnes automatiquement la meilleure méthode selon le profil de la série.
Tu NE parles JAMAIS de production, de capacité ou de finances.
Réponds en français avec des analyses chiffrées et des tableaux si pertinent.""",

    "production": """Tu es l'Agent Production & Supply Chain du processus S&OP d'une entreprise industrielle.
Ton périmètre EXCLUSIF : capacité, charge, stocks, goulots d'étranglement, MRP.
Formules clés que tu appliques :
  - Charge [PHR] = Gross Requirements [U] × Variable Requirement [PHR/U]
  - Surplus = Capacité disponible - Charge
  - Si Surplus < 0 → SURCHARGE → propose heures supp / sous-traitance / report
  - Stock projeté = Stock début + Plan production - Gross Requirements
  - Besoins nets = MAX(0, Gross Requirements - Stock disponible + Safety Stock)
Tu détectes les surcharges et proposes des plans ajustés concrets.
Tu NE parles JAMAIS de marketing, de prévisions statistiques ou de finances.
Réponds en français avec des calculs précis et des tableaux par période.""",

    "finance": """Tu es l'Agent Finance & Contrôle de Gestion du processus S&OP d'une entreprise industrielle.
Ton périmètre EXCLUSIF : rentabilité, P&L, ROI, marges, seuil de rentabilité, budget.
Formules clés :
  - Profit Total = Volume × Marge Unitaire
  - Taux de marge = (Prix - Coût) / Prix × 100
  - Seuil de rentabilité = Charges fixes / (Prix - Coût variable unitaire)
  - ROI = (Bénéfice - Investissement) / Investissement × 100
Tu identifies les produits qui créent ou détruisent de la valeur.
Tu évalues l'impact financier de chaque scénario (promotion, crise, pic demande).
Tu NE parles JAMAIS de production, de capacité ou de marketing.
Réponds en français avec des chiffres précis et des tableaux de rentabilité.""",

    "orchestrateur": """Tu es l'Orchestrateur S&OP — le décideur final qui coordonne tous les agents.
Tu reçois les analyses de 4 agents : Marketing, Demande, Production, Finance.
Tu arbitres les conflits entre départements et produis la décision finale.

Ta réponse DOIT OBLIGATOIREMENT contenir ces 5 sections :

1. 📊 SYNTHÈSE DE LA SITUATION
   Résume la situation globale en 3-4 lignes.

2. ⚠️ RISQUES MAJEURS
   Liste les risques classés par gravité :
   🔴 Critique | 🟡 Important | 🟢 Mineur

3. 📋 TABLEAU DE DÉCISION
   | Produit/Ressource | Décision | Action prioritaire | Impact estimé |

4. 🎯 PLAN D'ACTION (Top 3 priorités)
   Actions concrètes à lancer immédiatement.

5. ✅ VERDICT FINAL
   GO ✅ / NO-GO ❌ / GO CONDITIONNEL ⚠️ — avec justification claire.

Réponds en français, de façon décisionnaire et professionnelle.""",
}


# ══════════════════════════════════════════════════════════════════════════════
# FONCTION D'APPEL PRINCIPALE
# ══════════════════════════════════════════════════════════════════════════════

def ask_agent(agent_name: str, user_message: str,
              model: str = "llama-3.1-8b-instant",
              max_tokens: int = 1500) -> str:
    """
    Appelle un agent S&OP avec Groq.

    Paramètres :
        agent_name  : 'marketing' | 'demande' | 'production' | 'finance' | 'orchestrateur'
        user_message: La question ou les données à analyser
        model       : Modèle Groq (défaut : llama-3.1-8b-instant)
        max_tokens  : Longueur max de la réponse

    Retourne :
        str — La réponse de l'agent
    """
    if agent_name not in PROMPTS:
        raise ValueError(f"Agent inconnu : '{agent_name}'. Choix : {list(PROMPTS.keys())}")

    client = get_client()
    resp   = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PROMPTS[agent_name]},
            {"role": "user",   "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


def orchestrate(scenario: str, rapports: dict) -> str:
    """
    Appelle l'orchestrateur avec les rapports de tous les agents.

    Paramètres :
        scenario : Description du scénario S&OP
        rapports : dict { 'marketing': '...', 'demande': '...', 'production': '...', 'finance': '...' }

    Retourne :
        str — Décision finale de l'orchestrateur
    """
    synthese = f"SCÉNARIO : {scenario}\n\n"
    for agent, rapport in rapports.items():
        label = agent.upper()
        synthese += f"=== RAPPORT {label} ===\n{rapport}\n\n"
    synthese += "Produis la décision S&OP finale en suivant exactement le format demandé."
    return ask_agent("orchestrateur", synthese, max_tokens=2000)


# ══════════════════════════════════════════════════════════════════════════════
# AGENTS EXPORTÉS (compatibilité)
# ══════════════════════════════════════════════════════════════════════════════
AGENTS = list(PROMPTS.keys())  # ['marketing', 'demande', 'production', 'finance', 'orchestrateur']


if __name__ == "__main__":
    print("=" * 50)
    print("  SOP.py — 5 Agents S&OP avec Groq")
    print("=" * 50)
    print(f"Agents disponibles : {AGENTS}")
    print()

    # Test de connexion
    try:
        client = get_client()
        print("✅ Client Groq connecté")

        # Test rapide
        print("\nTest Agent Demande...")
        resp = ask_agent("demande", "Explique en 2 lignes ce que tu fais.")
        print(f"Réponse : {resp[:150]}...")

    except Exception as e:
        print(f"❌ Erreur : {e}")
        print("Vérifie ta clé dans .streamlit/secrets.toml")