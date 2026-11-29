# Patch — Expérience 3 agentique (Rest14 ATE)

Ce patch ajoute une implémentation séparée de la troisième expérience au dépôt `PPE-Recherche`.

## Fichiers à copier à la racine du dépôt

- `generate_agentic.py` : génération des nouvelles phrases avec Qwen2.5-7B + second appel de vérification.
- `build_agentic_dataset.py` : construction et validation des CSV 500/3 541.
- `train_agentic.py` : entraînement T5-Base depuis le checkpoint public `t5-base`, puis évaluation séparée sur les 800 avis.
- `Experience3_Agentique_Colab.ipynb` : notebook Colab qui orchestre les scripts.

Aucun fichier de l'expérience 2 n'est modifié.

## Protocole anti-confusion avec l'expérience 2

**Réutilisé exclusivement comme consigne :**
- `Output/synthetic/rest14_direct_qwen2.5-7b/accepted.jsonl`
- `Output/synthetic/rest14_direct_qwen2.5-7b/run_config.json`

Les champs réutilisés dans `accepted.jsonl` sont `requested_terms`, `requested_polarities` et `style_sentence` (ou les champs équivalents). Le champ `raw_text` des phrases directes n'est jamais utilisé comme phrase d'entraînement.

**Généré à nouveau :**
- `accepted_agentic.jsonl` : 500 nouvelles phrases acceptées.
- `attempts_agentic.jsonl` : toutes les tentatives, réponses brutes, vérifications et rejets.
- `run_config_agentic.json` : configuration et empreintes des fichiers source.
- `rest14_agentic_synthetic_500.csv` : 500 nouvelles phrases.
- `rest14_agentic_mixed_3541.csv` : 3 041 avis réels + 500 nouvelles phrases.
- nouveau checkpoint : `t5-base-rest14-agentic-500-20ep`.
- prédictions et métriques agentiques.

**Interdit comme source d'entraînement de l'expérience 3 :**
- `Output/rest14_direct_synthetic_500.csv`
- `Output/rest14_direct_mixed_3541.csv`
- `Output/rest14-direct-500-20ep_id_test.csv`
- le checkpoint `t5-base-rest14-direct-500-20ep`.

## Ordre d'exécution sur un PC (PowerShell)

Depuis la racine du dépôt, dans PowerShell, avec Ollama démarré dans un autre terminal :

```powershell
$PY = ".\.venv\Scripts\python.exe"
ollama pull qwen2.5:7b

$source = "Output\synthetic\rest14_direct_qwen2.5-7b"
$agentic = "Output\synthetic\rest14_agentic_qwen2.5-7b"
$data = "Output\rest14_agentic\data"

& $PY generate_agentic.py `
  --policies "$source\accepted.jsonl" `
  --source-config "$source\run_config.json" `
  --train-csv "Dataset\SemEval14\Train\Restaurants_Train.csv" `
  --out-dir "$agentic" `
  --model "qwen2.5:7b" `
  --n-target 500 `
  --max-retries-per-policy 5

& $PY build_agentic_dataset.py `
  --agentic-accepted "$agentic\accepted_agentic.jsonl" `
  --train-csv "Dataset\SemEval14\Train\Restaurants_Train.csv" `
  --out-dir "$data"

& $PY train_agentic.py `
  --mixed-csv "$data\rest14_agentic_mixed_3541.csv" `
  --test-csv "Dataset\SemEval14\Test\Restaurants_Test.csv" `
  --output-root "Output\rest14_agentic\checkpoints" `
  --prediction-dir "Output\rest14_agentic\predictions" `
  --log-dir "Output\rest14_agentic\logs" `
  --mode both
```

Le générateur vérifie également que le tag Qwen et, lorsque l'API Ollama l'expose, la quantification correspondent à ceux consignés dans `run_config.json` de l'expérience 2.

La génération est reprenable : les tentatives et avis acceptés sont ajoutés progressivement. Si une consigne a déjà atteint le nombre maximal de tentatives, augmente explicitement `--max-retries-per-policy` pour poursuivre. Ne supprime pas les fichiers JSONL de suivi.

Le script de construction refuse d'écraser les CSV existants, sauf si `--overwrite` est fourni. Le script d'entraînement refuse de réutiliser un checkpoint agentique déjà présent, sauf si `--overwrite-checkpoint` est fourni. Ces protections évitent les mélanges silencieux entre essais.

## Entraînement et test

`train_agentic.py` lance deux commandes distinctes :
1. entraînement avec `-model_checkpoint t5-base` et le CSV mixte uniquement ;
2. évaluation avec le checkpoint agentique et le CSV test de 800 avis.

Le chemin du test n'est volontairement pas transmis à `run_model.py` pendant l'entraînement.

Les paramètres appliqués sont : 20 époques, batch train 16, batch évaluation 16, learning rate `5e-5`, weight decay `0.01`, warmup ratio `0.1`, `inst_type=2`, `set_instruction_key=1`. Le batch 16 est cohérent avec les 4 440 étapes visibles dans le log direct : `ceil(3541 / 16) × 20 = 4440`. Les autres valeurs correspondent aux valeurs par défaut de `InstructABSA/config.py`. Le ZIP ne conserve pas la commande PowerShell initiale complète ; si le lancement exact de la baseline avait des paramètres différents, il faut corriger la configuration pour garantir une comparaison strictement identique.

## Résultats attendus

Le fichier `Output/rest14_agentic/logs/results_agentic.json` contient précision, rappel et F1 (calculés par le `T5Generator.get_metrics` du dépôt) ainsi que le chemin du checkpoint et du CSV de prédictions.

## Méthodologie à mentionner dans le rapport

- Générateur et vérificateur : deux appels séparés, mais même modèle Qwen2.5-7B.
- Le vérificateur est un filtre automatisé et non une annotation humaine garantie.
- Conserver le nombre total de tentatives, les motifs de rejet et les consignes éventuellement non satisfaites.
- Faire une relecture humaine d'un échantillon avant de présenter la qualité des annotations.
- Un seul run par condition ne permet pas de conclure qu'une petite différence de F1 est statistiquement robuste.

## Ignorer les résultats locaux dans Git

Ajoute ces lignes à la fin du `.gitignore` du dépôt afin de ne pas pousser les poids ou les données générées :

```gitignore
# Experience 3 — generated artifacts and model weights
Output/rest14_agentic/
Output/synthetic/rest14_agentic_qwen2.5-7b/
```

Ne pousse pas les poids T5 ni les grands journaux de génération dans GitHub. Versionne les scripts, le notebook, le protocole et les petits fichiers de configuration ; partage les données et checkpoints via Drive ou un stockage d'équipe.
