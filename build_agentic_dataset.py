#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build isolated Experience 3 synthetic/mixed CSVs from agentic generations."""
import argparse
import ast
import json
import os
import re
import hashlib
import pandas as pd

from InstructABSA.data_prep import DatasetLoader


def norm_key(s):
    s = str(s).lower().replace("’", "'")
    return re.sub(r"[\s.!?;,]+$", "", re.sub(r"\s+", " ", s).strip())


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_csv_with_repo_loader(path, expected_rows):
    df = pd.read_csv(path)
    if len(df) != expected_rows:
        raise ValueError(f"{path}: {expected_rows} lignes attendues, {len(df)} trouvées")
    converted = DatasetLoader().create_data_in_ate_format(
        df.copy(), "term", "raw_text", "aspectTerms", "", ""
    )
    if len(converted) != expected_rows:
        raise ValueError(f"DatasetLoader a changé le nombre de lignes pour {path}")
    if converted["labels"].isna().any():
        raise ValueError(f"Labels ATE manquants dans {path}")
    return converted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agentic-accepted", required=True, help="accepted_agentic.jsonl (jamais accepted.jsonl direct)")
    ap.add_argument("--train-csv", default=os.path.join("Dataset", "SemEval14", "Train", "Restaurants_Train.csv"))
    ap.add_argument("--out-dir", default=os.path.join("Output", "rest14_agentic"))
    ap.add_argument("--n-target", type=int, default=500)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    synth_path = os.path.join(args.out_dir, "rest14_agentic_synthetic_500.csv")
    mixed_path = os.path.join(args.out_dir, "rest14_agentic_mixed_3541.csv")
    manifest_path = os.path.join(args.out_dir, "dataset_manifest.json")

    for path in (synth_path, mixed_path, manifest_path):
        if os.path.exists(path) and not args.overwrite:
            raise FileExistsError(f"{path} existe déjà. Utilise --overwrite seulement si tu veux le remplacer.")

    agentic = read_jsonl(args.agentic_accepted)
    if len(agentic) != args.n_target:
        raise ValueError(f"Il faut exactement {args.n_target} avis agentiques acceptés; trouvé: {len(agentic)}")
    policy_indices = [int(x["policy_index"]) for x in agentic]
    if len(set(policy_indices)) != args.n_target:
        raise ValueError("Chaque consigne doit produire exactement une phrase agentique unique.")
    if any("verifier" not in x for x in agentic):
        raise ValueError("Au moins un avis n'a pas de trace de vérification agentique.")
    if any(x.get("verifier", {}).get("pass") is not True for x in agentic):
        raise ValueError("Un avis agentique n'a pas été approuvé par le vérificateur.")

    real = pd.read_csv(args.train_csv)
    if len(real) != 3041:
        raise ValueError(f"Le train Rest14 doit contenir 3041 lignes, trouvé: {len(real)}")
    required_cols = {"sentenceId", "raw_text", "aspectTerms", "aspectCategories"}
    if not required_cols.issubset(real.columns):
        raise ValueError(f"Colonnes du train absentes: {required_cols - set(real.columns)}")

    real_texts = {norm_key(x) for x in real["raw_text"].astype(str)}
    rows = []
    for i, record in enumerate(sorted(agentic, key=lambda x: int(x["policy_index"])), 1):
        sentence = str(record["raw_text"]).strip()
        if not sentence or norm_key(sentence) in real_texts:
            raise ValueError(f"Avis agentique vide ou déjà présent dans le train: policy {record['policy_index']}")
        style = record.get("style_sentence", "")
        if style and norm_key(sentence) == norm_key(style):
            raise ValueError(f"Avis agentique identique à sa phrase de style: policy {record['policy_index']}")
        aspects = record.get("aspectTerms")
        if not isinstance(aspects, list) or not aspects:
            raise ValueError(f"aspectTerms invalide pour policy {record['policy_index']}")
        requested_terms = record.get("requested_terms", [])
        requested_pols = record.get("requested_polarities", [])
        if len(aspects) != len(requested_terms) or len(aspects) != len(requested_pols):
            raise ValueError(f"Nombre d'aspects incohérent pour policy {record['policy_index']}")
        for aspect, term, polarity in zip(aspects, requested_terms, requested_pols):
            if str(aspect.get("term", "")).casefold() != str(term).casefold():
                # Case differences are allowed; lexical changes are not.
                raise ValueError(f"Aspect différent de la consigne pour policy {record['policy_index']}: {aspect} vs {term}")
            if str(aspect.get("polarity", "")).lower() != str(polarity).lower():
                raise ValueError(f"Polarité différente de la consigne pour policy {record['policy_index']}")
        rows.append({
            "sentenceId": f"synth_agentic_{i:04d}",
            "raw_text": sentence,
            # Python repr matches the repository CSV convention used by the direct experiment.
            "aspectTerms": str(aspects),
            "aspectCategories": "[]",
        })

    synth = pd.DataFrame(rows, columns=["sentenceId", "raw_text", "aspectTerms", "aspectCategories"])
    mixed = pd.concat([real, synth], ignore_index=True)
    if len(synth) != 500 or len(mixed) != 3541:
        raise AssertionError("Dimensions finales inattendues.")

    # Check no overlap between synthetic and real rows.
    if set(norm_key(x) for x in synth["raw_text"]) & real_texts:
        raise ValueError("Chevauchement texte synthétique/train détecté.")

    # Validate labels through the repository's actual CSV loader before saving.
    synth.to_csv(synth_path, index=False)
    mixed.to_csv(mixed_path, index=False)
    validate_csv_with_repo_loader(synth_path, 500)
    validate_csv_with_repo_loader(mixed_path, 3541)

    manifest = {
        "experiment": "rest14_agentic_500",
        "source_agentic_accepted": os.path.abspath(args.agentic_accepted),
        "source_agentic_accepted_sha256": sha256_file(args.agentic_accepted),
        "real_train_csv": os.path.abspath(args.train_csv),
        "real_train_csv_sha256": sha256_file(args.train_csv),
        "real_train_rows": len(real),
        "agentic_synthetic_rows": len(synth),
        "mixed_train_rows": len(mixed),
        "synthetic_csv": os.path.abspath(synth_path),
        "mixed_csv": os.path.abspath(mixed_path),
        "source_note": "Only raw_text/aspectTerms from accepted_agentic.jsonl are used. Experience 2 generated raw_text values are not copied."
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("CSV synthétique :", synth_path, "(500 lignes)")
    print("CSV mixte       :", mixed_path, "(3541 lignes)")
    print("Contrôle DatasetLoader ATE : OK")
    print("Manifest        :", manifest_path)


if __name__ == "__main__":
    main()
