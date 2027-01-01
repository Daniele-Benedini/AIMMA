"""AIMMA: sito con modello basato su statistiche ed Elo."""
import random
import warnings
from zoneinfo import ZoneInfo
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from gtts import gTTS
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
METODI = ["KO/TKO", "Sottomissione", "Decisione"]


def dati_finale(v, p, giri):
    """Caratteristiche per stimare come vince v contro p."""
    v, p = frena(v), frena(p)
    tv, tp = v["Vittorie"] + K, p["Sconfitte"] + K
    return [(v["Vittorie per KO"] + K * 0.33) / tv, (v["Vittorie per sottomissione"] + K * 0.2) / tv,
            (p["Sconfitte per KO"] + K * 0.33) / tp, (p["Sconfitte per sottomissione"] + K * 0.2) / tp,
            v["Colpi a segno (media)"], v["Takedown (media)"], v["Sottomissioni tentate"],
            v["Età"], p["Età"], (v["_lbs"] + p["_lbs"]) / 2, giri]


def classificatore():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(max_iter=3000))

# nome mostrato -> colonna del dataset (senza prefisso R_ / B_)
STAT = {"Età": "age", "Altezza cm": "Height_cms", "Allungo cm": "Reach_cms",
        "Colpi a segno (media)": "avg_SIG_STR_landed", "Precisione colpi": "avg_SIG_STR_pct",
        "Sottomissioni tentate": "avg_SUB_ATT", "Takedown (media)": "avg_TD_landed",
        "Precisione takedown": "avg_TD_pct", "Vittorie": "wins", "Sconfitte": "losses",
        "Serie vittorie": "current_win_streak", "Serie sconfitte": "current_lose_streak",
        "Round disputati": "total_rounds_fought", "Vittorie per KO": "win_by_KO/TKO",
        "Vittorie per sottomissione": "win_by_Submission"}
NOMI = list(STAT) + ["Sconfitte per KO", "Sconfitte per sottomissione", "Elo",
                     "Anni di inattività"]
CONTATORI = ("Vittorie", "Sconfitte", "Serie vittorie", "Serie sconfitte",
             "Vittorie per KO", "Vittorie per sottomissione")


K = 9  # "round fittizi" nella media: frenano chi ha poca esperienza
MEDIE = {}
DA_FRENARE = ["Colpi a segno (media)", "Precisione colpi", "Sottomissioni tentate",
              "Takedown (media)", "Precisione takedown"]


def frena(d):
    n = d["Round disputati"]
    n = 0 if pd.isna(n) else n
    nuovi = {k: (n * min(d[k], MEDIE["max " + k]) + K * MEDIE[k]) / (n + K) for k in DA_FRENARE}
    return {**d, **nuovi}


def vettore(a, b):
    a, b = frena(a), frena(b)
    return np.nan_to_num(np.array([a[n] - b[n] for n in NOMI], dtype=float))


def carica(percorso):
    df = pd.read_csv(percorso, low_memory=False)
    df["date"] = pd.to_datetime(df["date"])
    for k in DA_FRENARE:
        valori = pd.concat([df[f"R_{STAT[k]}"], df[f"B_{STAT[k]}"]])
        MEDIE[k], MEDIE["max " + k] = valori.mean(), valori.quantile(0.98)  # taglia gli estremi
    stato, profili, X, y, quote = {}, {}, [], [], []
    finali, metodi, giri_fine = [], [], []
    for r in df.sort_values("date", kind="stable").to_dict("records"):
        esito = {"red": 1, "blue": 0}.get(str(r["Winner"]).strip().lower())
        if esito is None:
            continue
        nomi = [r["R_fighter"].strip(), r["B_fighter"].strip()]
        s = [stato.setdefault(n, {"Elo": 1500.0, "Sconfitte per KO": 0,
                                  "Sconfitte per sottomissione": 0, "_lunghi": 0,
                                  "_lunghi_vinti": 0}) for n in nomi]
        p = []
        for lato, extra in zip("RB", s):
            d = {k: r.get(f"{lato}_{c}", np.nan) for k, c in STAT.items()}
            for k in ("Altezza cm", "Allungo cm", "Età"):
                if d[k] == 0:
                    d[k] = np.nan
            for k in CONTATORI:
                if pd.isna(d[k]):
                    d[k] = 0
            ultima = extra.get("_ultima")
            pausa = np.nan if ultima is None else min((r["date"] - ultima).days / 365.25, 3)
            p.append({**d, **extra, "Anni di inattività": pausa,
                      "_lbs": r.get(f"{lato}_Weight_lbs", np.nan)})
            extra["_ultima"] = r["date"]
        X.append(vettore(p[0], p[1]))  # dati noti PRIMA dell'incontro
        y.append(esito)
        ro, bo = r.get("R_odds", np.nan), r.get("B_odds", np.nan)
        quote.append(np.nan if pd.isna(ro) or pd.isna(bo) or ro == bo else int(ro < bo))

        atteso = 1 / (1 + 10 ** ((s[1]["Elo"] - s[0]["Elo"]) / 400))
        delta = 32 * (esito - atteso)
        s[0]["Elo"] += delta
        s[1]["Elo"] -= delta
        finale = str(r.get("finish", "")).upper()
        metodo = 0 if "KO" in finale else 1 if "SUB" in finale else 2 if "DEC" in finale else None
        if metodo is not None:
            finali.append(dati_finale(p[1 - esito], p[esito], r.get("no_of_rounds", 3)))
            metodi.append(metodo)
            giri_fine.append(r.get("finish_round", np.nan))
        perdente = s[esito]  # se vince il rosso (1) perde il blu (indice 1)
        if "KO" in finale:
            perdente["Sconfitte per KO"] += 1
        if "SUB" in finale:
            perdente["Sconfitte per sottomissione"] += 1

        if r.get("finish_round", 0) >= 3:  # incontro arrivato almeno al 3° round
            for i in range(2):
                s[i]["_lunghi"] += 1
                s[i]["_lunghi_vinti"] += int(esito == (1 if i == 0 else 0))

        for i, nome in enumerate(nomi):  # profilo aggiornato dopo l'incontro
            vinto = esito == (1 if i == 0 else 0)
            d = {**p[i], **s[i]}
            d["Vittorie" if vinto else "Sconfitte"] += 1
            d["Serie vittorie"] = d["Serie vittorie"] + 1 if vinto else 0
            d["Serie sconfitte"] = 0 if vinto else d["Serie sconfitte"] + 1
            if vinto and "KO" in finale:
                d["Vittorie per KO"] += 1
            if vinto and "SUB" in finale:
                d["Vittorie per sottomissione"] += 1
            d["_data"], d["_peso"] = r["date"], r.get("weight_class", "?")
            profili[nome] = d

    X, y, quote = np.array(X), np.array(y), np.array(quote)
    scala = X.std(axis=0)
    scala[scala == 0] = 1
    X = X / scala

    def allena(A, t):  # ogni match nei due versi: l'angolo non conta
        m = LogisticRegression(fit_intercept=False, C=0.3, max_iter=2000)
        return m.fit(np.vstack([A, -A]), np.concatenate([t, 1 - t]))

    taglio = int(len(y) * 0.8)
    prob = allena(X[:taglio], y[:taglio]).predict_proba(X[taglio:])[:, 1]
    prova = (prob > 0.5).astype(int)
    sicurezza, giusto = np.maximum(prob, 1 - prob), prova == y[taglio:]
    righe = ["Quando il modello dice... il suo favorito vince:"]
    for basso in (0.5, 0.6, 0.7, 0.8, 0.9):
        m = (sicurezza >= basso) & ((sicurezza < basso + 0.1) | (basso == 0.9))
        esito = f"{giusto[m].mean():.0%} delle volte ({m.sum()} incontri)" if m.any() else "nessun caso"
        righe.append(f"{basso:.0%}-{min(basso + 0.1, 1):.0%}: {esito}")
    q = quote[taglio:]
    con_quote = ~np.isnan(q)
    voto = f"Test su {len(prova)} incontri recenti: {(prova == y[taglio:]).mean():.1%}"
    if con_quote.any():
        veri = y[taglio:][con_quote]
        voto += (f"\nSulle gare con quote: modello {(prova[con_quote] == veri).mean():.1%}, "
                 f"favorito bookmaker {(q[con_quote] == veri).mean():.1%}")

    F, m, g = np.array(finali, dtype=float), np.array(metodi), np.array(giri_fine, dtype=float)
    t = int(len(m) * 0.8)
    indovinati = (classificatore().fit(F[:t], m[:t]).predict(F[t:]) == m[t:]).mean()
    base = (m[t:] == np.bincount(m[:t]).argmax()).mean()
    righe.append(f"\nMetodo azzeccato: {indovinati:.0%}\n(dicendo sempre il più comune: {base:.0%})")
    prima = (m < 2) & ~np.isnan(g)
    Fp, gp = F[prima], g[prima].astype(int)
    u = int(len(gp) * 0.8)
    ok = (classificatore().fit(Fp[:u], gp[:u]).predict(Fp[u:]) == gp[u:]).mean()
    righe.append(f"\nRound azzeccato: {ok:.0%}\n(dicendo sempre 1: {(gp[u:] == 1).mean():.0%})")
    finale_m = (classificatore().fit(F, m), classificatore().fit(F[prima], g[prima].astype(int)))

    oggi, fine = datetime.now(), df["date"].max()
    for d in profili.values():
        d["Età"] += (oggi - d["_data"]).days / 365.25
        d["Anni di inattività"] = min((fine - d["_data"]).days / 365.25, 3)
    return profili, allena(X, y), scala, voto, "\n".join(righe), finale_m, dict(MEDIE)


LIMITE = 3  # incontri diversi al giorno per utente


@st.cache_resource
def registro():
    return {}


def uso_di_oggi():
    oggi = datetime.now(ZoneInfo("Europe/Rome")).date()
    ip = getattr(st.context, "ip_address", None)
    # senza indirizzo IP il conteggio vale solo per la visita in corso
    memoria = registro() if ip else st.session_state
    chiave = ip or "uso"
    giorno, visti = memoria.get(chiave, (oggi, frozenset()))
    if giorno != oggi:
        visti = frozenset()
    return memoria, chiave, oggi, visti


def consentito(incontro):
    memoria, chiave, oggi, visti = uso_di_oggi()
    if incontro not in visti and len(visti) >= LIMITE:
        return False
    visti = visti | {incontro}
    memoria[chiave] = (oggi, visti)
    return True


def cronaca(na, nb, p, finali):
    """Commento ironico nello stile di Daniele."""
    fav, sfid, pf = (na, nb, p) if p >= 0.5 else (nb, na, 1 - p)
    metodo, giro = finali[fav]
    caso = random.Random(f"{na}{nb}{giro}")  # stesso incontro, stesse battute
    if pf < 0.55:
        apertura = [f"Ciao a tutti! {na} contro {nb}: qui pure la matematica si gratta la testa.",
                    f"Ragazzi, {na} contro {nb} è quasi testa o croce. Fenomeni da bar, scatenatevi."]
    elif pf < 0.7:
        apertura = [f"Ciao a tutti! Per me è avanti {fav}, ma {sfid} non è mica venuto a fare la spesa.",
                    f"Ragazzi, dico {fav}. Però occhio a {sfid}, che sti numeri non li ha letti."]
    else:
        apertura = [f"Ciao a tutti! Qui la matematica non ha dubbi: {fav}. Poi se sbaglia, io non c'ero.",
                    f"Ragazzi, {fav} parte strafavorito. {sfid}, niente di personale, eh."]
    scena = {
        0: [f"Finisce per KO o TKO: {sfid} va a fare un pisolino, probabilmente {giro}.",
            f"Io vedo le mani pesanti di {fav}: KO o TKO {giro}, e si va tutti a casa."],
        1: [f"Finisce per sottomissione: {fav} abbraccia {sfid} un po' troppo forte, occhio {giro}.",
            f"Sottomissione {giro}: {sfid} batte la mano più veloce che al citofono."],
        2: ["Si va ai punti: mettetevi comodi, che decidono i giudici. E lì auguri.",
            f"Decisione dei giudici per {fav}. Preparate le polemiche da bar."],
    }[metodo]
    chiusura = ["Niente quote e niente scommesse: se siete qui per quello, cambiate giro. Ciao da AIMMA e Daniele!",
                "Sembra facile battere AIMMA, ma vi assicuro che non lo è. Ciao da AIMMA e Daniele!"]
    return " ".join(caso.choice(x) for x in (apertura, scena, chiusura))


@st.cache_data(show_spinner="Preparo l'audio...", max_entries=200)
def voce(testo):
    audio = BytesIO()
    gTTS(testo, lang="it").write_to_fp(audio)
    return audio.getvalue()


def grezzi(d):
    """Valori di partenza degli indici, frenati per chi ha poca esperienza."""
    f = frena(d)
    n = d["Vittorie"] + d["Sconfitte"]
    return {"Potenza": (d["Vittorie per KO"] + 4 * 0.2) / (n + 4),
            "Ritmo": f["Colpi a segno (media)"],
            "Cardio": (d["_lunghi_vinti"] + 4 * 0.5) / (d["_lunghi"] + 4),
            "Fight IQ": (f["Precisione colpi"], f["Precisione takedown"], n)}


def indici(profili, nomi):
    """Posizione (0-100) rispetto a tutti i lottatori dei dati."""
    tutti = pd.DataFrame([grezzi(d) for d in profili.values()], index=list(profili))
    iq = pd.DataFrame(tutti.pop("Fight IQ").tolist(), index=tutti.index)
    tutti["Fight IQ"] = iq.rank(pct=True).mean(axis=1)
    ranghi = (tutti.rank(pct=True, numeric_only=True) * 100).round()
    return ranghi.reindex(nomi).astype("Int64").T


st.set_page_config(page_title="AIMMA", page_icon="🥋")
st.title("🥋 AIMMA")
st.caption("Progetto per divertimento: non è un consiglio per scommettere.")

file = Path(__file__).with_name("ufc-master.csv")
if not file.exists():
    file = st.file_uploader("Carica ufc-master.csv", type="csv")
    if file is None:
        st.stop()


@st.cache_resource(show_spinner="Alleno il modello...")
def prepara(f):
    return carica(f)


profili, modello, scala, voto, affidabile, (come, quando), medie = prepara(file)
MEDIE.update(medie)
elenco = sorted(profili)
na = st.selectbox("Lottatore 1", elenco, index=None, placeholder="Scrivi il nome")
nb = st.selectbox("Lottatore 2", elenco, index=None, placeholder="Scrivi il nome")
giri = st.radio("Round previsti", [3, 5], horizontal=True)

premuto = st.button("PRONOSTICA", type="primary")
contatore = st.empty()
if premuto:
    if not na or not nb or na == nb:
        st.warning("Scegli due lottatori diversi.")
    elif not consentito((frozenset((na, nb)), giri)):
        st.error(f"Hai usato i tuoi {LIMITE} pronostici di oggi. Torna domani! 🥋")
    else:
        pa, pb = profili[na], profili[nb]
        p = modello.predict_proba([vettore(pa, pb) / scala])[0, 1]
        if pa["_peso"] != pb["_peso"]:
            st.warning(f"Categorie diverse: {pa['_peso']} / {pb['_peso']}")
        for nome, d in ((na, pa), (nb, pb)):
            n = d["Vittorie"] + d["Sconfitte"]
            if n < 5:
                st.warning(f"{nome} ha solo {n:.0f} incontri nei dati: stima poco affidabile.")
        finali = {}
        for nome, prob, v, sconfitto in ((na, p, pa, pb), (nb, 1 - p, pb, pa)):
            x = [dati_finale(v, sconfitto, giri)]
            pm = dict(zip(come.classes_, come.predict_proba(x)[0]))
            pr = {r: q for r, q in zip(quando.classes_, quando.predict_proba(x)[0]) if r <= giri}
            migliore = max(pr, key=pr.get) if pr else 1
            tot = sum(pr.values()) or 1
            primi = sorted(sorted(pr, key=pr.get, reverse=True)[:2])
            if len(primi) < 2 or pr[migliore] / tot >= 0.6:
                frase = f"al round {migliore}"
            else:
                frase = f"tra il round {primi[0]} e il {primi[1]}"
            finali[nome] = (max(pm, key=pm.get), frase)
            st.subheader(f"{nome}: {prob:.0%}")
            st.write(" | ".join(f"{METODI[i]} {prob * pm.get(i, 0):.0%}" for i in range(3)))
            if pr and sum(pr.values()) > 0:
                st.caption("Se chiude prima del limite: " +
                           " | ".join(f"R{r} {q / tot:.0%}" for r, q in sorted(pr.items())))
        st.subheader("🎙️ La parola ad AIMMA")
        testo = cronaca(na, nb, p, finali)
        st.write(testo)
        try:
            st.audio(voce(testo), format="audio/mp3")
        except Exception:
            st.caption("Audio non disponibile in questo momento.")
        st.subheader("📊 Indici AIMMA (0-100)")
        st.table(indici(profili, [na, nb]))
        st.caption("Stime ricavate dai risultati e dalle statistiche, non misure fisiche. "
                   "Non cambiano la percentuale di vittoria.")
        st.table(pd.DataFrame(
            {n: ["-" if pd.isna(x[k]) else f"{x[k]:.1f}" for k in NOMI]
             for n, x in ((na, pa), (nb, pb))}, index=NOMI))

contatore.caption(f"Pronostici rimasti oggi: {LIMITE - len(uso_di_oggi()[3])}/{LIMITE}")

with st.expander("Quanto è affidabile?"):
    st.text(voto + "\n\n" + affidabile)

st.caption("Dati: [Ultimate UFC Dataset](https://www.kaggle.com/datasets/mdabbert/ultimate-ufc-dataset) di mdabbert, licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). File originale; statistiche ed Elo calcolati da AIMMA.")
st.caption("AIMMA versione 10")
