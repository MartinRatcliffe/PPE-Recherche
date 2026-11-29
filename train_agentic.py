#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train and evaluate the Experience 3 ATE model using the repository's run_model.py.

Training is deliberately launched WITHOUT an id_te_data_path argument:
the 800 test reviews are not loaded during training. Evaluation is a separate
process after the fresh t5-base checkpoint has been saved.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd


def run_and_log(command, log_path, cwd):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    print("\nCommande:", subprocess.list2cmdline(command))
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("COMMAND: " + subprocess.list2cmdline(command) + "\n\n")
        log.flush()
        completed = subprocess.run(
            command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, text=True
        )
    if completed.returncode != 0:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            tail = "".join(f.readlines()[-60:])
        raise RuntimeError(f"Commande échouée ({completed.returncode}). Log: {log_path}\n{tail}")
    with open(log_path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    print("".join(lines[-18:]))
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixed-csv", required=True)
    ap.add_argument("--test-csv", default=os.path.join("Dataset", "SemEval14", "Test", "Restaurants_Test.csv"))
    ap.add_argument("--output-root", default=os.path.join("Output", "rest14_agentic", "checkpoints"))
    ap.add_argument("--prediction-dir", default=os.path.join("Output", "rest14_agentic", "predictions"))
    ap.add_argument("--log-dir", default=os.path.join("Output", "rest14_agentic", "logs"))
    ap.add_argument("--mode", choices=["train", "eval", "both"], default="both")
    ap.add_argument("--overwrite-checkpoint", action="store_true")
    args = ap.parse_args()

    repo_dir = os.path.abspath(os.path.dirname(__file__))
    # Resolve relative paths against the repository root so the script behaves
    # identically whether launched from the repo root or another working folder.
    def repo_path(value):
        return os.path.abspath(value if os.path.isabs(value) else os.path.join(repo_dir, value))
    args.mixed_csv = repo_path(args.mixed_csv)
    args.test_csv = repo_path(args.test_csv)
    args.output_root = repo_path(args.output_root)
    args.prediction_dir = repo_path(args.prediction_dir)
    args.log_dir = repo_path(args.log_dir)
    run_model = os.path.join(repo_dir, "run_model.py")
    if not os.path.isfile(run_model):
        raise FileNotFoundError(f"run_model.py introuvable dans {repo_dir}")
    if not os.path.isfile(args.mixed_csv):
        raise FileNotFoundError(f"CSV mixte introuvable: {args.mixed_csv}")
    if not os.path.isfile(args.test_csv):
        raise FileNotFoundError(f"CSV test introuvable: {args.test_csv}")

    mixed = pd.read_csv(args.mixed_csv)
    test = pd.read_csv(args.test_csv)
    if len(mixed) != 3541:
        raise ValueError(f"Le CSV mixte doit contenir 3541 avis, trouvé: {len(mixed)}")
    if len(test) != 800:
        raise ValueError(f"Le CSV test doit contenir exactement 800 avis, trouvé: {len(test)}")
    if not {"raw_text", "aspectTerms"}.issubset(mixed.columns):
        raise ValueError("Le CSV mixte n'a pas les colonnes ATE requises.")
    if not {"raw_text", "aspectTerms"}.issubset(test.columns):
        raise ValueError("Le CSV test n'a pas les colonnes ATE requises.")

    train_texts = set(mixed["raw_text"].astype(str))
    test_texts = set(test["raw_text"].astype(str))
    overlap = train_texts & test_texts
    if overlap:
        raise ValueError(f"Fuite potentielle: {len(overlap)} textes test apparaissent dans le train.")

    experiment_name = "rest14-agentic-500-20ep"
    checkpoint = os.path.join(
        args.output_root, "ate", "t5-base-" + experiment_name
    )
    os.makedirs(args.output_root, exist_ok=True)
    os.makedirs(args.prediction_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # These settings match the repository Config defaults and the direct run's
    # 4,440 steps on 3,541 rows x 20 epochs (ceil(3541/16) * 20).
    train_settings = {
        "model_checkpoint": "t5-base",
        "inst_type": 2,
        "set_instruction_key": 1,
        "num_train_epochs": 20,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 16,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "evaluation_strategy": "no",
        "save_strategy": "no",
    }

    if args.mode in ("train", "both"):
        if os.path.exists(checkpoint):
            if not args.overwrite_checkpoint:
                raise FileExistsError(
                    f"Le checkpoint cible existe déjà: {checkpoint}\n"
                    "Pour éviter de réutiliser un ancien modèle, déplace/supprime ce dossier "
                    "ou relance explicitement avec --overwrite-checkpoint."
                )
            import shutil
            shutil.rmtree(checkpoint)

        train_cmd = [
            sys.executable, run_model,
            "-mode", "train",
            "-task", "ate",
            "-model_checkpoint", "t5-base",
            "-inst_type", "2",
            "-experiment_name", experiment_name,
            "-output_dir", args.output_root,
            "-id_tr_data_path", os.path.abspath(args.mixed_csv),
            # Intentionally NO -id_te_data_path: test is not loaded in training.
            "-set_instruction_key", "1",
            "-num_train_epochs", "20",
            "-per_device_train_batch_size", "16",
            "-per_device_eval_batch_size", "16",
            "-learning_rate", "5e-5",
            "-weight_decay", "0.01",
            "-warmup_ratio", "0.1",
            "-evaluation_strategy", "no",
            "-save_strategy", "no",
        ]
        train_log = os.path.join(args.log_dir, "train_agentic_20ep.log")
        train_text = run_and_log(train_cmd, train_log, repo_dir)
        if not os.path.isdir(checkpoint):
            raise FileNotFoundError(
                f"run_model.py n'a pas créé le checkpoint attendu: {checkpoint}"
            )
        print("Checkpoint fraîchement entraîné:", checkpoint)
    else:
        if not os.path.isdir(checkpoint):
            raise FileNotFoundError(
                f"Checkpoint agentique absent: {checkpoint}. Lance d'abord --mode train."
            )
        train_text = ""

    if args.mode in ("eval", "both"):
        # The test set is read only in this separate evaluation invocation.
        eval_cmd = [
            sys.executable, run_model,
            "-mode", "eval",
            "-task", "ate",
            "-model_checkpoint", checkpoint,
            "-inst_type", "2",
            "-experiment_name", "rest14-agentic-500-20ep",
            "-id_te_data_path", os.path.abspath(args.test_csv),
            "-output_path", args.prediction_dir,
            "-set_instruction_key", "1",
            "-per_device_eval_batch_size", "16",
        ]
        eval_log = os.path.join(args.log_dir, "eval_agentic_test.log")
        eval_text = run_and_log(eval_cmd, eval_log, repo_dir)

        metric_pattern = {
            "precision": r"Precision:\s*([0-9.]+)",
            "recall": r"Recall:\s*([0-9.]+)",
            "f1": r"F1-Score:\s*([0-9.]+)",
        }
        metrics = {}
        for key, pattern in metric_pattern.items():
            found = re.findall(pattern, eval_text)
            if not found:
                raise ValueError(f"Métrique {key} introuvable dans {eval_log}")
            metrics[key] = float(found[-1])

        prediction_file = os.path.join(
            args.prediction_dir, "rest14-agentic-500-20ep_id_test.csv"
        )
        if not os.path.isfile(prediction_file):
            candidates = [
                os.path.join(args.prediction_dir, name)
                for name in os.listdir(args.prediction_dir)
                if name.endswith("_id_test.csv")
            ]
            if len(candidates) != 1:
                raise FileNotFoundError(
                    "Impossible d'identifier le CSV de prédictions agentiques: "
                    + repr(candidates)
                )
            prediction_file = candidates[0]
        predictions = pd.read_csv(prediction_file)
        if len(predictions) != 800:
            raise ValueError(f"Le fichier de prédictions doit avoir 800 lignes, trouvé: {len(predictions)}")

        result = {
            "experiment": experiment_name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metrics": metrics,
            "test_rows": len(test),
            "prediction_rows": len(predictions),
            "mixed_train_csv": os.path.abspath(args.mixed_csv),
            "test_csv": os.path.abspath(args.test_csv),
            "checkpoint": os.path.abspath(checkpoint),
            "prediction_csv": os.path.abspath(prediction_file),
            "training_settings": train_settings,
            "training_test_separation": "Training command did not receive -id_te_data_path; evaluation was a separate run.",
        }
        result_path = os.path.join(args.log_dir, "results_agentic.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("\nRésultats agentiques:")
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
