"""
[GEN-A2] Amendement A2 du générateur v3, POSTÉRIEUR aux résultats de l'étape A et de l'amendement A1 (décision
A1 : `tpool` retenu, seule configuration éligible). Ce n'est pas une règle prévue à l'avance.

[GEN-A2-2] Sélection de l'époque en fin de cycle de β (protocole `cycle_end_v1`), qui remplace l'arrêt précoce
par époque pour les runs de `runs_cyc/` :
  - entraînement sur les 4 cycles complets (150 époques), calendrier de β du code inchangé, aucun arrêt par époque ;
  - un candidat par cycle : le plateau du cycle (époques où β = β_max ; au moins 3, sinon les 3 dernières époques
    du cycle) ; score = moyenne de `val_nelbo` sur le plateau ; poids = ceux de la dernière époque du plateau ;
  - choix : candidat de score minimal (strict) ;
  - E* (étape C) = médiane, sur les 3 graines, des époques de fin de plateau retenues ; l'entraînement final suit le
    même calendrier (max_epochs = 150, non étiré) et s'arrête à E*.
Le taux d'apprentissage (AdamW, 5e-4) est constant : il ne dépend pas de max_epochs.

A2.0 : `amendment_A1.json` est relu et son hash vérifié ; `runs/` et `amendA1/` ne doivent pas changer.
"""
import hashlib
import json
from pathlib import Path

from generator_v3.config import DEFAULTS, sha256_json, write_json
from generator_v3.losses import beta_schedule

PROTOCOL = "cycle_end_v1"
CYC_DIR = "runs_cyc"
SMOKE_DIR = "runs_cyc/_smoke"
A2_DIR = "amendA2"
EXPECTED_A1_SHA = "a67f0c30066da705afbd2d79d967d314359ca50a8e410bb327b5ef0799b2845c"  # amendA1/amendment_A1.json (Drive)
MIN_PLATEAU = 3
PLAN_A2 = {"head": "tpool", "B": {"losses": ["legacy", "l1", "sigma", "sigma_ms", "sigma_ms_fb"], "seed": 42},
           "C": {"seeds": [42, 43, 44]}, "modes": ["interp", "prior"]}


class A2Error(RuntimeError):
    """Arrêt de l'amendement A2 (hash, fichier manquant, fichier des étapes précédentes modifié…)."""


# ------------------------------------------------------------------------------------------------------------
# A2.0 — lecture de A1, intégrité des étapes précédentes
# ------------------------------------------------------------------------------------------------------------
def load_amendment_A1(out_root) -> dict:
    """Relit `amendA1/amendment_A1.json`, vérifie son hash (contenu et valeur attendue) et ses paramètres."""
    from generator_v3.audit import A1_PARAMS
    path = Path(out_root) / "amendA1" / "amendment_A1.json"
    if not path.exists():
        raise A2Error(f"[A2] {path} absent : amendement A1 non trouvé")
    doc = json.loads(path.read_text(encoding="utf-8"))
    h = sha256_json({k: v for k, v in doc.items() if k != "sha256"})
    if h != doc.get("sha256") or h != EXPECTED_A1_SHA:
        raise A2Error(f"[A2] {path} : hash {h} ≠ {doc.get('sha256')} / attendu {EXPECTED_A1_SHA}")
    if doc["params"] != A1_PARAMS:
        raise A2Error("[A2] paramètres de amendment_A1.json différents de A1_PARAMS")
    return doc


def tree_hash(root) -> str:
    """Empreinte d'un dossier (chemins relatifs + contenu de chaque fichier) ; 'absent' s'il n'existe pas."""
    root = Path(root)
    if not root.exists():
        return "absent"
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def protected_hashes(out_root) -> dict:
    """Fichiers des étapes précédentes, qui ne doivent jamais changer."""
    out_root = Path(out_root)
    out = {"runs/": tree_hash(out_root / "runs"), "amendA1/": tree_hash(out_root / "amendA1")}
    for f in ("decision_A.json", "ablation_report.md"):
        p = out_root / f
        out[f] = tree_hash(p) if p.is_dir() else (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "absent")
    return out


def check_protected(before: dict, out_root) -> None:
    after = protected_hashes(out_root)
    changed = [k for k in before if before[k] != after[k]]
    if changed:
        raise A2Error(f"[A2] fichiers des étapes précédentes modifiés : {changed}")


# ------------------------------------------------------------------------------------------------------------
# A2.1 — calendrier, plateaux, sélection
# ------------------------------------------------------------------------------------------------------------
def cycle_index(epoch: int, max_epochs: int, cycles: int) -> int:
    """Numéro de cycle (1..cycles) d'une époque comptée à partir de 1, selon la formule de `beta_schedule`."""
    return min(int(((epoch - 1) / max(max_epochs - 1, 1)) * cycles) + 1, cycles)


def cycle_plateaus(max_epochs: int = DEFAULTS["train"]["max_epochs"], cycles: int = DEFAULTS["train"]["kl_cycles"],
                   ramp: float = DEFAULTS["train"]["kl_ramp_ratio"]) -> dict:
    """{cycle: [époques du plateau]} : époques (comptées à partir de 1) où β = β_max ; si un cycle en a moins de
    3, ses 3 dernières époques."""
    by_cycle = {}
    for e in range(1, max_epochs + 1):
        by_cycle.setdefault(cycle_index(e, max_epochs, cycles), []).append(e)
    out = {}
    for c, eps in sorted(by_cycle.items()):
        plat = [e for e in eps if beta_schedule(e - 1, 1.0, max_epochs, cycles, ramp) == 1.0]
        out[c] = plat if len(plat) >= MIN_PLATEAU else eps[-MIN_PLATEAU:]
    return out


def plateau_scores(val_by_epoch: dict, plateaus: dict) -> dict:
    """{cycle: moyenne de val_nelbo sur les époques du plateau} (cycles dont le plateau est complet)."""
    return {c: sum(val_by_epoch[e] for e in eps) / len(eps) for c, eps in plateaus.items()
            if all(e in val_by_epoch for e in eps)}


def select_cycle_end(scores: dict) -> int:
    """Cycle de score minimal (strict ; en cas d'égalité exacte, le premier cycle)."""
    if not scores:
        raise A2Error("[A2] aucun candidat de fin de cycle")
    return min(sorted(scores), key=lambda c: scores[c])


def beta_trajectory(cfg: dict, n_epochs: int) -> list:
    """β de chaque époque (1..n_epochs) pour une configuration : calendrier sur max_epochs = 150, jamais étiré."""
    pt, pl = cfg["params"]["train"], cfg["params"]["loss"]
    beta_max = pl["legacy_beta_max"] if cfg["loss"] in ("legacy", "l1") else pl["sigma_beta_max"]
    return [beta_schedule(e - 1, beta_max, pt["max_epochs"], pt["kl_cycles"], pt["kl_ramp_ratio"])
            for e in range(1, n_epochs + 1)]


# ------------------------------------------------------------------------------------------------------------
# Amendement A2 (texte et hash) et configuration des runs `runs_cyc/`
# ------------------------------------------------------------------------------------------------------------
RULE_TEXT_A2 = (
    "Amendement A2, postérieur aux résultats de l'étape A et de l'amendement A1. (1) Le critère A1 est obligatoire "
    "dans les étapes B et C : audit_null_<run>.json calculé après chaque entraînement sur le point de contrôle "
    "retenu, avec les paramètres de amendment_A1.json ; la décision refuse de s'exécuter si un audit manque ou si "
    "son ckpt_sha256 ne correspond pas ; near_copy_rate <= 0,15 n'est plus utilisé (rapporté en nc_orig). "
    "(2) Protocole cycle_end_v1 : 150 époques sans arrêt par époque, calendrier de beta inchangé ; un candidat par "
    "cycle (plateau beta = beta_max, au moins 3 époques, sinon les 3 dernières du cycle) ; score = moyenne de "
    "val_nelbo sur le plateau ; poids de la dernière époque du plateau ; choix du score minimal strict ; "
    "E* = médiane des fins de plateau retenues sur 3 graines ; entraînement final sur le même calendrier arrêté "
    "à E*. Plan : tête tpool ; B : legacy, l1, sigma, sigma_ms, sigma_ms_fb (graine 42), legacy ré-entraîné ; "
    "arrêt si legacy n'est pas éligible ; C : graines 42 (reprise de B), 43, 44 ; modes interp et prior. "
    "Seuils inchangés : AU >= 10, aucun NaN, plancher sigma_min <= 5 %, A1 (0,15 ; 0,85 ; 30), parcimonie 1 %.")


def amendment_A2_content(a1_sha: str, pre_hash: str) -> dict:
    pt = DEFAULTS["train"]
    return {"id": "A2", "date": "2026-11-04", "protocol": PROTOCOL,
            "posterior_to": "étape A et amendement A1 (decision_A_amended.json : tpool retenu)",
            "rule": RULE_TEXT_A2, "schedule": {"max_epochs": pt["max_epochs"], "cycles": pt["kl_cycles"],
                                               "ramp": pt["kl_ramp_ratio"], "min_plateau": MIN_PLATEAU},
            "plateaus": {str(c): v for c, v in cycle_plateaus().items()},
            "score": "moyenne de val_nelbo (sigma_c = 0,05, reconstruction par mu, KL vraie) sur le plateau",
            "checkpoint": "poids de la dernière époque du plateau", "selection": "score minimal strict",
            "plan": PLAN_A2, "eligibility_unchanged": DEFAULTS["eligibility"],
            "amendment_A1_sha256": a1_sha, "preprocess_full_hash": pre_hash}


def write_amendment_A2(out_root, a1_sha: str, pre_hash: str) -> dict:
    """`amendA2/amendment_A2.json` ; s'il existe, il doit être identique (jamais réécrit après coup)."""
    content = amendment_A2_content(a1_sha, pre_hash)
    doc = {**content, "sha256": sha256_json(content)}
    path = Path(out_root) / A2_DIR / "amendment_A2.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != json.loads(json.dumps(doc)):
            raise A2Error(f"[A2] {path} existe avec un autre contenu : la règle n'est pas réécrite")
        return old
    write_json(doc, path)
    return doc


def run_config_cyc(arch: str, loss: str, seed: int, amendments: dict, split_seed: int = 42,
                   purpose: str = "ablation", fixed_epochs=None, pre_hash=None) -> dict:
    """Configuration hachée d'un run `runs_cyc/` : celle du générateur v3 + `protocol` + hashs de A1 et A2."""
    from generator_v3.config import run_config
    cfg = run_config(arch, loss, seed, split_seed=split_seed, purpose=purpose, fixed_epochs=fixed_epochs,
                     pre_hash=pre_hash)
    cfg.pop("config_hash")
    cfg["protocol"] = PROTOCOL
    cfg["amendments"] = dict(amendments)
    cfg["config_hash"] = sha256_json(cfg)
    return cfg
