"""Génère les documents à partir des résultats mesurés, puis les exporte en PDF.

Documents :
  reports/note_template.html    -> reports/note_cadrage.pdf
  reports/rapport_template.html -> reports/rapport_avancement.pdf (rapport + note en annexe)

Chaque valeur chiffrée des gabarits est une référence {{source.clé:format}} vers un
fichier de résultats. Une référence introuvable arrête le script : aucune valeur n'est
inventée ni laissée vide.

Sources : eda = reports/eda_stats.json, pre = reports/preprocess_stats.json,
          base = reports/baseline_results.json, oth = reports/other_corpora_stats.json,
          mod = reports/model_measures.json, env = requirements.txt,
          plan = reports/report_config.json (dates et lien du dépôt : décisions, pas des mesures),
          derived = calculs ci-dessous.
Format : spécification Python ; suffixe P = valeur multipliée par 100.

Usage : python src/build_note.py [--brouillon]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
NNBSP = "\u202f"
DRAFT = "--brouillon" in sys.argv  # mise en page seulement : valeurs manquantes affichées « ▢ »


def fr(value, spec: str = "") -> str:
    if spec.endswith("P"):
        value, spec = value * 100, spec[:-1]
    s = format(value, spec) if spec else str(value)
    return s.replace(",", "\0").replace(".", ",").replace("\0", NNBSP)


def resolve(ctx: dict, path: str):
    cur, buf = ctx, ""
    for part in path.split("."):
        key = f"{buf}.{part}" if buf else part  # clés contenant un point (ex. recall_at_precision_0.90)
        if isinstance(cur, list) and not buf:
            cur = cur[int(part)]
        elif isinstance(cur, dict) and key in cur:
            cur, buf = cur[key], ""
        else:
            buf = key
    if buf:
        raise KeyError(f"Référence introuvable : {path} (à '{buf}')")
    return cur


def baseline_table(base: dict) -> str:
    cv, te = base["cv_oof"]["per_label"], base["test"]["per_label"]
    rows = []
    for l in LABELS:
        rows.append(
            f"<tr><td>{l}</td><td class='n'>{fr(base['chosen'][l]['C'], 'g')}</td>"
            f"<td class='n'>{fr(cv[l]['pr_auc'], '.3f')}</td><td class='n'>{fr(cv[l]['roc_auc'], '.4f')}</td>"
            f"<td class='n'>{fr(te[l]['pr_auc'], '.3f')}</td><td class='n'>{fr(te[l]['roc_auc'], '.4f')}</td>"
            f"<td class='n'>{fr(te[l]['f1_at_cv_threshold'], '.3f')}</td>"
            f"<td class='n'>{fr(te[l]['recall_at_precision_0.90'], '.3f')}</td></tr>")
    lo, hi = base["test"]["pr_auc_macro_ci95_bootstrap"]
    rows.append(
        f"<tr><td><b>Macro / moyenne</b></td><td></td>"
        f"<td class='n'><b>{fr(base['cv_oof']['pr_auc_macro'], '.3f')}</b></td>"
        f"<td class='n'><b>{fr(base['cv_oof']['roc_auc_mean'], '.4f')}</b></td>"
        f"<td class='n'><b>{fr(base['test']['pr_auc_macro'], '.3f')}</b><br>[{fr(lo, '.3f')} ; {fr(hi, '.3f')}]</td>"
        f"<td class='n'><b>{fr(base['test']['roc_auc_mean'], '.4f')}</b></td>"
        f"<td class='n'><b>{fr(base['test']['f1_macro_at_cv_thresholds'], '.3f')}</b></td><td></td></tr>")
    head = ("<table><thead><tr><th>Label</th><th class='n'>C</th><th class='n'>PR-AUC<br>val. croisée</th>"
            "<th class='n'>ROC-AUC<br>val. croisée</th><th class='n'>PR-AUC test<br>[IC 95 %]</th>"
            "<th class='n'>ROC-AUC<br>test</th><th class='n'>F1 test<br>(seuil hors pli)</th>"
            "<th class='n'>Rappel à<br>précision 0,90</th></tr></thead><tbody>")
    return head + "".join(rows) + "</tbody></table>"


def context() -> dict:
    def load(name: str) -> dict:
        path = REPORTS / name
        if DRAFT and not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    ctx = {"eda": load("eda_stats.json"), "pre": load("preprocess_stats.json"),
           "base": load("baseline_results.json"), "oth": load("other_corpora_stats.json"),
           "mod": load("model_measures.json")}
    cfg = load("report_config.json")
    if not DRAFT and not cfg.get("repo_url"):
        raise ValueError("Renseigner repo_url dans reports/report_config.json (ou utiliser --brouillon)")
    ctx["plan"] = cfg.get("plan", {})
    ctx["env"] = dict(l.split("==", 1) for l in (ROOT / "requirements.txt").read_text().splitlines() if "==" in l)
    for m in ("A_BiGRUAtt", "D_Hybrid"):
        p = ctx["mod"][m]["params"]
        p["total_m"] = fr(p["total"] / 1e6, ".2f")
        p["excl_m"] = fr(p["excluding_word_embedding"] / 1e6, ".2f")
    sys.path.insert(0, str(ROOT / "src"))
    from baseline_tfidf import N_BOOT
    ctx["derived"] = {
        "n_search": 3 * ctx["pre"]["folds"]["sizes"][0],
        "shout_ratio": ctx["eda"]["shouting"]["pct_among_toxic"] / ctx["eda"]["shouting"]["pct_among_non_toxic"],
        "n_boot": N_BOOT,
        "today": cfg.get("today", ""), "end_date": cfg.get("end_date", ""),
        "repo_url": cfg.get("repo_url") or "▢ lien du dépôt",
    }
    return ctx


def render(ctx: dict, template: str, stem: str) -> Path:
    html = (REPORTS / template).read_text(encoding="utf-8")
    if "{{TABLE_BASELINE}}" in html:
        table = baseline_table(ctx["base"]) if ctx["base"] else "<p>▢ [tableau de la baseline]</p>" * 4
        html = html.replace("{{TABLE_BASELINE}}", table)

    def sub(m: re.Match) -> str:
        try:
            value = resolve(ctx, m.group(1))
        except KeyError:
            if DRAFT:
                return "▢"
            raise
        if isinstance(value, str):  # déjà formaté (versions, dates, millions) : inchangé
            return value
        return fr(value, m.group(2) or "")

    html = re.sub(r"\{\{([\w.\-]+)(?::([^}]*))?\}\}", sub, html)
    leftover = re.findall(r"\{\{.*?\}\}", html)
    if leftover:
        raise ValueError(f"Références non remplacées : {leftover}")
    stem = f"_brouillon_{stem}" if DRAFT else stem
    out_html = REPORTS / f"{stem}.html"
    out_html.write_text(html, encoding="utf-8")
    out_pdf = REPORTS / f"{stem}.pdf"
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.as_uri()], check=True, timeout=120)
    return out_pdf


def main() -> None:
    ctx = context()
    note = render(ctx, "note_template.html", "note_cadrage")
    rapport = render(ctx, "rapport_template.html", "rapport_avancement")
    n_rapport = len(PdfReader(rapport).pages)
    writer = PdfWriter()
    for pdf in (rapport, note):  # rapport d'avancement, puis la note de cadrage en annexe
        writer.append(str(pdf))
    tmp = rapport.with_suffix(".tmp.pdf")
    with open(tmp, "wb") as f:
        writer.write(f)
    writer.close()
    tmp.replace(rapport)
    print(f"{note.name} : {len(PdfReader(note).pages)} pages")
    print(f"{rapport.name} : {n_rapport} pages + annexe = {len(PdfReader(rapport).pages)} pages")


if __name__ == "__main__":
    main()
