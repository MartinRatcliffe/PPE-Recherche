#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experience 3 (agentic) — generate new Rest14 review sentences from the
500 policies in the Experience 2 accepted.jsonl.

IMPORTANT:
- The source accepted.jsonl is read ONLY for policy fields.
- Its raw_text is NEVER copied into the synthetic training set.
- Outputs go to a dedicated agentic directory.
- Generator and verifier are two separate Ollama API calls.
"""
import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import pandas as pd
import requests

from InstructABSA.data_prep import DatasetLoader

ALLOWED_POLARITIES = {"positive", "negative", "neutral"}


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: JSON invalide: {exc}") from exc
    return rows


def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def norm_key(s):
    s = str(s).lower().replace("’", "'")
    return re.sub(r"[\s.!?;,]+$", "", re.sub(r"\s+", " ", s).strip())


def exact_term_span(sentence, term):
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", sentence, flags=re.I)


def parse_list(value):
    value = value.strip()
    try:
        parsed = ast.literal_eval(value)
    except Exception as exc:
        raise ValueError("format:list_not_python_literal") from exc
    if isinstance(parsed, (list, tuple)):
        return [str(x).strip() for x in parsed]
    raise ValueError("format:list_not_list")


def parse_generation(raw):
    lines = [line.strip() for line in raw.replace("\r", "").split("\n") if line.strip()]
    term_idx = [i for i, line in enumerate(lines) if re.match(r"^terms\s*=", line, re.I)]
    pol_idx = [i for i, line in enumerate(lines) if re.match(r"^polarit(?:y|ies)\s*=", line, re.I)]
    if len(term_idx) != 1 or len(pol_idx) != 1 or term_idx[0] == pol_idx[0]:
        raise ValueError("format:terms_or_polarity_line_count")
    sentence_lines = lines[:min(term_idx[0], pol_idx[0])]
    if len(sentence_lines) != 1:
        raise ValueError("format:expected_one_sentence_line")
    # No extra prose after the two structured lines.
    if max(term_idx[0], pol_idx[0]) != len(lines) - 1:
        raise ValueError("format:unexpected_trailing_text")
    sentence = sentence_lines[0].strip().strip('"').strip()
    if len(sentence.split()) < 2:
        raise ValueError("format:sentence_too_short")
    terms = parse_list(lines[term_idx[0]].split("=", 1)[1])
    polarities = [p.lower() for p in parse_list(lines[pol_idx[0]].split("=", 1)[1])]
    return sentence, terms, polarities


def call_ollama(url, model, prompt, seed, temperature, num_predict, timeout):
    response = requests.post(
        url.rstrip("/") + "/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "seed": int(seed),
                "temperature": float(temperature),
                "num_predict": int(num_predict),
            },
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("response", "").strip(), payload


def parse_verifier_json(raw):
    # Accept a plain JSON object or one wrapped in a Markdown code fence.
    candidate = raw.strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.I)
    candidate = re.sub(r"\s*```$", "", candidate)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.S)
        if not match:
            raise ValueError("verifier:invalid_json")
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError("verifier:invalid_json") from exc
    if not isinstance(obj, dict):
        raise ValueError("verifier:json_not_object")
    return obj


def build_generation_prompt(policy):
    terms = policy["requested_terms"]
    polarities = policy["requested_polarities"]
    style = policy["style_sentence"]
    return f"""You generate ONE original, natural English restaurant-review sentence for an aspect-based sentiment dataset.

Use the style reference ONLY as a guide to tone, grammar and approximate length. Do not copy or paraphrase its wording.
Style reference (do not reproduce): {style}

Required aspect terms, in this exact order: {json.dumps(terms, ensure_ascii=False)}
Required polarity for each term, in the same order: {json.dumps(polarities)}

Requirements:
- Every required term must be used as an actual opinion target/aspect in the sentence.
- Express the requested sentiment for each corresponding aspect.
- Do not introduce any other aspect target.
- Do not add, remove, rename, inflect, or reorder the required aspect terms.
- The sentence must be new and must not reproduce the style reference.
- Output exactly three lines: the sentence, Terms=[...], Polarity=[...].
- Output no explanation and no Markdown."""


def build_verifier_prompt(sentence, terms, polarities):
    return f"""You are a strict independent annotation auditor for aspect-term extraction in restaurant reviews.

Review the sentence and its proposed complete aspect annotation.
Sentence: {json.dumps(sentence, ensure_ascii=False)}
Required aspect terms in order: {json.dumps(terms, ensure_ascii=False)}
Required polarities in order: {json.dumps(polarities, ensure_ascii=False)}

Check all of the following:
1. Every required term is used as an actual aspect/opinion target in the sentence, not merely mentioned.
2. Each required aspect expresses the requested polarity in context.
3. There is no additional aspect/opinion target expressed in the sentence that is missing from the required list.
4. The sentence is coherent and genuinely about a restaurant experience.

Return ONLY one valid JSON object with exactly these fields:
{{
  "pass": true,
  "all_required_aspects_present": true,
  "polarities_correct": true,
  "extra_unannotated_aspects": [],
  "reason": "brief explanation"
}}
Use false if uncertain. extra_unannotated_aspects must be a JSON array of strings."""


def validate_deterministic(raw, policy, train_keys, style_keys, synthetic_keys):
    sentence, terms, polarities = parse_generation(raw)
    req_terms = policy["requested_terms"]
    req_pols = policy["requested_polarities"]

    if len(terms) != len(req_terms) or [t.casefold() for t in terms] != [t.casefold() for t in req_terms]:
        raise ValueError("format:terms_not_identical_to_policy_in_order")
    if len(polarities) != len(req_pols):
        raise ValueError("format:polarity_count_mismatch")
    if any(p not in ALLOWED_POLARITIES for p in polarities):
        raise ValueError("format:unsupported_polarity")
    if [p.lower() for p in polarities] != [p.lower() for p in req_pols]:
        raise ValueError("format:polarity_not_identical_to_policy")

    aspect_terms = []
    for term, polarity in zip(req_terms, req_pols):
        match = exact_term_span(sentence, term)
        if not match:
            raise ValueError("presence:required_term_missing_or_modified")
        aspect_terms.append({"term": match.group(0), "polarity": polarity.lower()})

    key = norm_key(sentence)
    if key in train_keys:
        raise ValueError("duplicate:real_training_sentence")
    if key in style_keys:
        raise ValueError("duplicate:style_reference")
    if key in synthetic_keys:
        raise ValueError("duplicate:agentic_synthetic_sentence")

    # Round-trip through the repository's actual ATE loader using the in-memory
    # list representation. This validates the label format used by run_model.py.
    row = pd.DataFrame({
        "raw_text": [sentence],
        "aspectTerms": [aspect_terms],
    })
    loaded = DatasetLoader().create_data_in_ate_format(
        row, "term", "raw_text", "aspectTerms", "", ""
    )
    expected = ", ".join(item["term"] for item in aspect_terms)
    if loaded["labels"].iloc[0] != expected:
        raise ValueError("loader:ATE_roundtrip_failed")
    return sentence, aspect_terms


def main():
    parser = argparse.ArgumentParser(description="Generate the 500 agentic Rest14 ATE examples.")
    parser.add_argument("--policies", required=True, help="Experience 2 accepted.jsonl (policies only)")
    parser.add_argument("--source-config", required=True, help="Experience 2 run_config.json (provenance)")
    parser.add_argument("--train-csv", default=os.path.join("Dataset", "SemEval14", "Train", "Restaurants_Train.csv"))
    parser.add_argument("--out-dir", default=os.path.join("Output", "synthetic", "rest14_agentic_qwen2.5-7b"))
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--n-target", type=int, default=500)
    parser.add_argument("--seed", type=int, default=202603)
    parser.add_argument("--num-predict", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-retries-per-policy", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    attempts_path = os.path.join(args.out_dir, "attempts_agentic.jsonl")
    accepted_path = os.path.join(args.out_dir, "accepted_agentic.jsonl")
    config_path = os.path.join(args.out_dir, "run_config_agentic.json")

    policies = read_jsonl(args.policies)
    if len(policies) < args.n_target:
        raise ValueError(f"Il faut {args.n_target} consignes; fichier trouvé: {len(policies)}")
    policies = policies[:args.n_target]

    normalized_policies = []
    for i, source in enumerate(policies, 1):
        terms = source.get("requested_terms") or source.get("terms")
        polarities = source.get("requested_polarities") or source.get("polarities")
        style = source.get("style_sentence")
        if not terms or not polarities or len(terms) != len(polarities) or not style:
            raise ValueError(f"Consigne {i} invalide ou incomplète: champs attendus terms/polarities/style_sentence")
        if any(str(p).lower() not in ALLOWED_POLARITIES for p in polarities):
            raise ValueError(f"Consigne {i}: polarité non prise en charge: {polarities}")
        normalized_policies.append({
            "policy_index": i,
            "source_policy_id": source.get("id"),
            "requested_terms": [str(t) for t in terms],
            "requested_polarities": [str(p).lower() for p in polarities],
            "style_sentence": str(style),
            "source_call_seed": source.get("call_seed"),
        })

    train_df = pd.read_csv(args.train_csv)
    if len(train_df) != 3041:
        raise ValueError(f"Train Rest14 attendu: 3041 avis, trouvé: {len(train_df)}")
    train_keys = {norm_key(x) for x in train_df["raw_text"].astype(str)}
    style_keys = {norm_key(p["style_sentence"]) for p in normalized_policies}

    accepted = read_jsonl(accepted_path) if os.path.exists(accepted_path) else []
    attempts = read_jsonl(attempts_path) if os.path.exists(attempts_path) else []
    accepted_by_policy = {}
    for row in accepted:
        idx = int(row["policy_index"])
        if idx in accepted_by_policy:
            raise ValueError(f"accepted_agentic.jsonl contient deux lignes pour policy_index={idx}")
        accepted_by_policy[idx] = row
    synthetic_keys = {norm_key(r["raw_text"]) for r in accepted}
    attempts_by_policy = Counter(int(a["policy_index"]) for a in attempts)

    # Verify Ollama endpoint and exact model lineage before starting hundreds of calls.
    try:
        tags = requests.get(args.ollama_url.rstrip("/") + "/api/tags", timeout=10)
        tags.raise_for_status()
        with open(args.source_config, encoding="utf-8") as f:
            source_config = json.load(f)
        expected_model = source_config.get("model")
        if expected_model and expected_model != args.model:
            raise ValueError(
                f"Modèle différent de l'expérience 2: source={expected_model}, demandé={args.model}"
            )
        show_response = requests.post(
            args.ollama_url.rstrip("/") + "/api/show",
            json={"model": args.model},
            timeout=60,
        )
        show_response.raise_for_status()
        ollama_show = show_response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama inaccessible à {args.ollama_url}. Lance 'ollama serve' et vérifie le modèle.") from exc

    expected_details = source_config.get("model_details") or {}
    actual_details = ollama_show.get("details") or {}
    expected_quant = expected_details.get("quantization_level")
    actual_quant = actual_details.get("quantization_level")
    if expected_quant and actual_quant and expected_quant != actual_quant:
        raise ValueError(
            f"Quantification Qwen différente: expérience 2={expected_quant}, session actuelle={actual_quant}"
        )

    source_hash = sha256_file(args.policies)
    source_config_hash = sha256_file(args.source_config)
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            prior_config = json.load(f)
        if prior_config.get("policies_source_sha256") != source_hash:
            raise ValueError("Le fichier de consignes a changé depuis le début de cette génération.")
        if prior_config.get("source_run_config_sha256") != source_config_hash:
            raise ValueError("run_config.json a changé depuis le début de cette génération.")
        if prior_config.get("generator_model") != args.model:
            raise ValueError("Le modèle ne correspond pas à la configuration de la génération déjà commencée.")
    else:
        config = {
            "experiment": "rest14_agentic_500_20ep",
            "created_utc": utc_now(),
            "generator_model": args.model,
            "verifier_model": args.model,
            "generator_and_verifier_are_same_model": True,
            "ollama_url": args.ollama_url,
            "ollama_model_show": ollama_show,
            "model_details_expected_from_experience2": expected_details,
            "model_details_current": actual_details,
            "seed": args.seed,
            "num_predict": args.num_predict,
            "temperature": args.temperature,
            "max_retries_per_policy": args.max_retries_per_policy,
            "n_target": args.n_target,
            "policies_source": os.path.abspath(args.policies),
            "policies_source_sha256": source_hash,
            "source_run_config_sha256": source_config_hash,
            "train_csv": os.path.abspath(args.train_csv),
            "train_csv_sha256": sha256_file(args.train_csv),
            "source_direct_run_config": source_config,
            "method_note": "New sentence generated per policy; a second, separate Ollama call audits aspects, polarity and unannotated extra aspects."
        }
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"Consignes: {len(normalized_policies)} | déjà acceptées: {len(accepted)}")
    total_attempts = len(attempts)
    for policy in normalized_policies:
        idx = policy["policy_index"]
        if idx in accepted_by_policy:
            continue
        while attempts_by_policy[idx] < args.max_retries_per_policy:
            retry = attempts_by_policy[idx]
            base_seed = int(args.seed + idx * 1009 + retry * 17)
            attempt_record = {
                "policy_index": idx,
                "retry_index": retry,
                "policy": policy,
                "created_utc": utc_now(),
            }
            try:
                gen_prompt = build_generation_prompt(policy)
                gen_raw, gen_payload = call_ollama(
                    args.ollama_url, args.model, gen_prompt,
                    base_seed, args.temperature, args.num_predict, args.timeout
                )
                attempt_record["generation_raw"] = gen_raw
                sentence, aspect_terms = validate_deterministic(
                    gen_raw, policy, train_keys, style_keys, synthetic_keys
                )

                # A separate second model call audits semantic correctness.
                audit_raw, audit_payload = call_ollama(
                    args.ollama_url, args.model,
                    build_verifier_prompt(sentence, policy["requested_terms"], policy["requested_polarities"]),
                    base_seed + 1, 0.0, 180, args.timeout
                )
                attempt_record["verifier_raw"] = audit_raw
                audit = parse_verifier_json(audit_raw)
                attempt_record["verifier"] = audit

                extras = audit.get("extra_unannotated_aspects")
                if not (
                    audit.get("pass") is True
                    and audit.get("all_required_aspects_present") is True
                    and audit.get("polarities_correct") is True
                    and isinstance(extras, list)
                    and len(extras) == 0
                ):
                    raise ValueError("verifier:rejected:" + str(audit.get("reason", "checks_failed")))

                new_row = {
                    "id": f"synth_agentic_{len(accepted_by_policy) + 1:04d}",
                    "policy_index": idx,
                    "source_policy_id": policy["source_policy_id"],
                    "raw_text": sentence,
                    "aspectTerms": aspect_terms,
                    "requested_terms": policy["requested_terms"],
                    "requested_polarities": policy["requested_polarities"],
                    "style_sentence": policy["style_sentence"],
                    "generation_raw": gen_raw,
                    "verifier": audit,
                    "generator_model": args.model,
                    "verifier_model": args.model,
                    "generation_seed": base_seed,
                    "verifier_seed": base_seed + 1,
                    "created_utc": utc_now(),
                }
                attempt_record["status"] = "accepted"
                attempt_record["reason"] = None
                append_jsonl(attempts_path, attempt_record)
                append_jsonl(accepted_path, new_row)
                accepted_by_policy[idx] = new_row
                synthetic_keys.add(norm_key(sentence))
                total_attempts += 1
                print(f"[{idx}/{args.n_target}] accepté — {len(accepted_by_policy)}/{args.n_target}")
                break

            except (ValueError, requests.RequestException, KeyError, TypeError) as exc:
                attempt_record["status"] = "rejected"
                attempt_record["reason"] = str(exc)
                append_jsonl(attempts_path, attempt_record)
                total_attempts += 1
                attempts_by_policy[idx] += 1
                print(f"[{idx}/{args.n_target}] essai {retry + 1}/{args.max_retries_per_policy} rejeté: {exc}")
                if isinstance(exc, requests.RequestException):
                    print("Erreur réseau Ollama : arrêt pour permettre une reprise sans perdre les journaux.")
                    raise

        if idx % 10 == 0:
            print(f"Progression: {idx}/{args.n_target} consignes; {len(accepted_by_policy)} acceptées.")

    missing = [p["policy_index"] for p in normalized_policies if p["policy_index"] not in accepted_by_policy]
    print(f"\nTotal accepté: {len(accepted_by_policy)}/{args.n_target}")
    print(f"Tentatives enregistrées dans: {attempts_path}")
    print(f"Consignes acceptées dans: {accepted_path}")
    if missing:
        print("Consignes non satisfaites:", missing)
        raise SystemExit("Génération incomplète. Examine attempts_agentic.jsonl, puis relance avec --max-retries-per-policy plus élevé.")
    print("Génération agentique terminée.")


if __name__ == "__main__":
    main()
