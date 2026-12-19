"""Medication reference from official public APIs (no scraping, no AI-suggested drugs).

* NLM RxNorm (rxnav.nlm.nih.gov): standard medication names for autocomplete
* openFDA drug labels (api.fda.gov): boxed warnings, contraindications, interactions and the
  pharmacologic class, used to flag a clash with the patient's recorded allergies
  (e.g. allergy "penicillin" vs. class "Penicillin-class Antibacterial [EPC]")

Results are cached in memory. If the APIs are unreachable a small offline list keeps
autocomplete working and the label panel says the reference is unavailable.
"""

from __future__ import annotations

import logging
import re
import time
from functools import lru_cache

import httpx

log = logging.getLogger(__name__)
TIMEOUT = httpx.Timeout(6.0)
OFFLINE = ["Amoxicillin", "Amoxicillin / Clavulanate", "Azithromycin", "Cetirizine", "Doxycycline",
           "Ibuprofen", "Levocetirizine", "Loratadine", "Montelukast", "Omeprazole", "Ondansetron",
           "Pantoprazole", "Paracetamol (Acetaminophen)", "Prednisolone", "Salbutamol (Albuterol)",
           "Budesonide", "Fluticasone", "Oseltamivir", "Aspirin", "Atorvastatin", "Metformin"]
_cache: dict[str, tuple[float, object]] = {}
TTL = 6 * 3600


def _cached(key: str, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < TTL:
        return hit[1]
    val = fn()
    _cache[key] = (time.time(), val)
    return val


def search(term: str, limit: int = 8) -> dict:
    term = term.strip()
    if len(term) < 2:
        return {"source": "none", "results": []}

    def fetch():
        try:
            r = httpx.get("https://rxnav.nlm.nih.gov/REST/approximateTerm.json",
                          params={"term": term, "maxEntries": 25, "option": 1}, timeout=TIMEOUT)
            r.raise_for_status()
            names: dict[str, str] = {}
            for c in (r.json().get("approximateGroup") or {}).get("candidate", []):
                name = c.get("name")
                if name and c.get("source") in ("RXNORM", "USP", "VANDF"):
                    names.setdefault(name.lower(), name[0].upper() + name[1:].lower() if name.isupper() else name)
            return {"source": "rxnorm", "results": list(names.values())[:limit]}
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("rxnorm unavailable: %s", exc.__class__.__name__)
            low = term.lower()
            return {"source": "offline", "results": [n for n in OFFLINE if low in n.lower()][:limit]}

    return _cached(f"s:{term.lower()}", fetch)


def _first(d: dict, *keys: str, n: int = 700) -> str | None:
    for k in keys:
        if d.get(k):
            txt = re.sub(r"\s+", " ", d[k][0]).strip()
            txt = re.sub(r"^\d+(\.\d+)?\s+[A-Z &]+\s+", "", txt)  # drop leading "4 CONTRAINDICATIONS"
            return txt[:n] + ("…" if len(txt) > n else "")
    return None


@lru_cache(maxsize=512)
def _label(name: str) -> dict | None:
    q = name.split("(")[0].split("/")[0].strip().lower()
    for field in ("openfda.generic_name", "openfda.brand_name", "openfda.substance_name"):
        try:
            r = httpx.get("https://api.fda.gov/drug/label.json",
                          params={"search": f'{field}:"{q}"', "limit": 1}, timeout=TIMEOUT)
            if r.status_code == 404:
                continue
            r.raise_for_status()
            res = r.json().get("results") or []
            if res:
                return res[0]
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("openfda unavailable: %s", exc.__class__.__name__)
            raise
    return None


def label(name: str, allergies: str | None = None) -> dict:
    try:
        d = _label(name.strip())
    except (httpx.HTTPError, ValueError):
        return {"name": name, "available": False, "message": "Drug reference is unavailable right now"}
    if not d:
        return {"name": name, "available": False, "message": "No FDA label found for this name"}
    of = d.get("openfda", {})
    classes = of.get("pharm_class_epc", []) + of.get("pharm_class_cs", [])
    contraindications = _first(d, "contraindications")
    alerts = allergy_alerts(name, of.get("substance_name", []) + of.get("generic_name", []), classes, allergies,
                            contraindications)
    return {
        "name": name, "available": True,
        "generic_name": (of.get("generic_name") or [None])[0],
        "classes": classes[:4],
        "boxed_warning": _first(d, "boxed_warning", n=500),
        "contraindications": contraindications,
        "warnings": _first(d, "warnings_and_cautions", "warnings"),
        "interactions": _first(d, "drug_interactions", n=500),
        "allergy_alerts": alerts,
        "source": "openFDA drug label", "label_id": d.get("id"),
    }


# Labels do not always carry a pharmacologic class, so common cross-reactive families are listed explicitly.
CLASS_HINTS: dict[str, tuple[str, ...]] = {
    "penicillin": ("amoxicillin", "ampicillin", "penicillin", "piperacillin", "dicloxacillin", "flucloxacillin",
                   "oxacillin", "nafcillin", "cloxacillin"),
    "cephalosporin": ("cefalexin", "cephalexin", "cefuroxime", "ceftriaxone", "cefixime", "cefadroxil", "cefdinir",
                      "cefpodoxime", "cefazolin"),
    "sulfa": ("sulfamethoxazole", "sulfasalazine", "sulfadiazine"),
    "nsaid": ("ibuprofen", "naproxen", "diclofenac", "aspirin", "ketorolac", "indomethacin", "celecoxib",
              "mefenamic"),
    "aspirin": ("aspirin", "acetylsalicylic"),
    "macrolide": ("azithromycin", "clarithromycin", "erythromycin"),
}
ALIASES = {"nsaids": "nsaid", "penicillins": "penicillin", "sulpha": "sulfa", "sulfonamide": "sulfa",
           "cephalosporins": "cephalosporin", "macrolides": "macrolide"}


def allergy_alerts(name: str, substances: list[str], classes: list[str], allergies: str | None,
                   contraindications: str | None = None) -> list[str]:
    if not allergies:
        return []
    words = {ALIASES.get(w, w) for w in re.findall(r"[a-z]{4,}", allergies.lower())}
    words -= {"allergy", "allergic", "none", "known", "drugs", "drug"}
    hay = " ".join([name, *substances, *classes]).lower()
    alerts = []
    for w in sorted(words):
        stem = w[:-1] if w.endswith("s") else w
        if stem in hay or any(m in hay for m in CLASS_HINTS.get(stem, ())):
            alerts.append(f"Patient allergy '{w}' matches {name}")
        elif contraindications and re.search(rf"\b{re.escape(stem)}", contraindications.lower()):
            alerts.append(f"The label lists {stem} hypersensitivity among the contraindications for {name}")
    return alerts
