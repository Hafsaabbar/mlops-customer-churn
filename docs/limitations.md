# Limites connues du projet

Ce document recense les limites verifiables dans le depot. Les pistes proposees ne sont pas realisees dans ce livrable.

## ChurnHighLatencyP95 valide en test de regles seulement

**Constat** : La regle `ChurnHighLatencyP95` est definie dans Prometheus et couverte par des scenarios de test de regles. La preuve disponible porte sur le test Prometheus versionne; elle ne demontre pas une validation sous trafic reel ou une mesure de disponibilite en production.

**Impact** : Le comportement de l'alerte peut etre correct dans les scenarios synthetiques sans garantir une detection fiable des latences reelles.

**Fichier qui le prouve** : `monitoring/prometheus/alerts.yml`, `monitoring/prometheus/alerts_test.yml`, `.github/workflows/ci.yml`.

**Piste d'amelioration** : Ajouter une validation d'integration avec trafic representatif et une observation de l'alerte dans un environnement de deploiement.

## Reference de derive approximative

**Constat** : `data/splits/train/X_train.csv` est utilise comme reference, alors que le champion v2 a ete reentraine sur `train + stream`. La reference ne represente donc pas toute la population d'entrainement du modele servi.

**Impact** : Les mesures de derive peuvent comparer le flux a une population partielle et mal representer le changement par rapport au modele actif.

**Fichier qui le prouve** : `docs/drift.md`, `src/lifecycle/feedback.py`, `data/splits/train/X_train.csv`.

**Piste d'amelioration** : Construire et versionner une reference alignee sur la population exacte utilisee par le modele actif.

## Derive sur peu de variables non detectee

**Constat** : Avec un seuil global de `0.20` et `19` variables, une derive portant sur moins de `4` variables n'est pas detectee par la politique globale.

**Impact** : Une derive reelle mais concentree sur un petit nombre de variables peut rester invisible dans le signal global de derive.

**Fichier qui le prouve** : `docs/drift.md`, section 4.

**Piste d'amelioration** : Ajouter une alerte complementaire fondee sur le nombre ou l'importance des variables en derive.

## Identifiant client hache sans sel

**Constat** : L'identifiant client est pseudonymise par SHA-256 tronque sans sel.

**Impact** : Un identifiant peut etre retrouve par attaque par dictionnaire, ce qui limite la protection apportee par la pseudonymisation.

**Fichier qui le prouve** : `src/api/main.py`, `docs/drift.md`.

**Piste d'amelioration** : Utiliser un HMAC avec un secret gere hors du depot et definir une politique de rotation.

## Metriques du stream optimistes

**Constat** : Le rapport du stream affiche une ROC-AUC de 0.9347, tandis que les metriques du modele dans `artifacts/model_metadata.json` affichent une ROC-AUC de 0.8416. Le champion v2 est reentraine sur `train + stream`, ce qui rend la comparaison du stream potentiellement optimiste.

**Impact** : Les performances rapportees peuvent surestimer la performance attendue sur un flux de production independant.

**Fichier qui le prouve** : `reports/training/stream_feedback_report.md`, `src/lifecycle/feedback.py`, `artifacts/model_metadata.json`.

**Piste d'amelioration** : Evaluer le modele sur un jeu temporel ou un flux de production gele, non utilise pour le reentrainement.

## Seuil de decision incoherent dans la documentation

**Constat** : `docs/HANDOFF.md` cite `0.20`, alors que la valeur de reference dans `artifacts/model_metadata.json` est `0.38`.

**Impact** : Un lecteur peut appliquer un seuil different de celui du modele actif et obtenir des decisions et des metriques incoherentes.

**Fichier qui le prouve** : `docs/HANDOFF.md`, `artifacts/model_metadata.json`.

**Piste d'amelioration** : Lire le seuil depuis les metadonnees dans les exemples et verifier automatiquement la coherence documentaire.

## Rollback de la partie A sans reecriture des artefacts

**Constat** : Le rollback echange les alias `champion` et `previous` dans le registre MLflow, mais ne reecrit pas `artifacts/champion_model.joblib` ni `artifacts/model_metadata.json`.

**Impact** : Le registre et les artefacts locaux peuvent pointer vers des versions differentes apres un rollback.

**Fichier qui le prouve** : `src/lifecycle/registry.py`, `docs/deployment_strategy.md`.

**Piste d'amelioration** : Exporter la version restauree vers `artifacts/`, mettre a jour les metadonnees, puis reconstruire et verifier l'image servie.

## Licence des donnees incoherente

**Constat** : `docs/cadrage.md` parle d'une licence d'usage educatif ou d'un echantillon demonstratif, tandis que `docs/data_dictionary.md` mentionne `CC0 / Apache 2.0 IBM Samples`. `docs/data_dictionary.md` exclut le fichier brut de la redistribution, alors que les splits derives sont versionnes.

**Impact** : La base juridique de redistribution et de reutilisation des donnees n'est pas clairement et uniformement documentee.

**Fichier qui le prouve** : `docs/cadrage.md`, `docs/data_dictionary.md`.

**Piste d'amelioration** : Verifier la licence aupres de la source officielle et conserver une formulation unique avec sa preuve.

## Splits versionnes avec customerID en clair

**Constat** : Les fichiers `X_train.csv`, `X_test.csv` et `X_stream.csv` versionnes contiennent la colonne `customerID` et des valeurs d'identifiants en clair. Ils proviennent de l'echantillon public IBM Telco.

**Impact** : La diffusion du depot expose des identifiants et facilite les recoupements avec une source externe.

**Fichier qui le prouve** : `data/splits/train/X_train.csv`, `data/splits/test/X_test.csv`, `data/splits/stream/X_stream.csv`.

**Piste d'amelioration** : Exclure les identifiants des splits distribues ou les remplacer par une pseudonymisation adaptee avant versionnement.

## Faux positifs de derive mesures sur des sous-ensembles de la reference

**Constat** : Les faux positifs sont mesures sur des sous-ensembles de la reference qui ne sont pas independants de cette population.

**Impact** : La frequence de faux positifs peut etre biaisee et ne pas refleter un comportement sur une reference independante.

**Fichier qui le prouve** : `docs/drift.md`.

**Piste d'amelioration** : Constituer des echantillons independants et predefinir une evaluation statistique separee de la reference.

## Comparaisons aux seuils non uniformes

**Constat** : Dans `src/monitoring/drift.py`, `decide()` utilise la comparaison `>=` pour la part de derive. La ligne brute est : `return "ANALYSER" if share >= threshold else "SURVEILLER"`. La comparaison des scores de variables utilise `>`. Les comparaisons `>=` ou `<=` concernent certains tests statistiques de la bibliotheque Evidently documentes dans `docs/drift.md`, et non les tests du depot.

**Impact** : Un cas exactement sur une borne peut produire des resultats differents selon le chemin de calcul ou le test utilise.

**Fichier qui le prouve** : `src/monitoring/drift.py`, `tests/drift/test_drift_policy.py`, `docs/drift.md`.

**Piste d'amelioration** : Definir une convention unique pour les bornes et la couvrir par des tests de frontiere coherents.

## Concept drift non mesure et labels de production absents

**Constat** : Le monitoring mesure la derive des variables, mais aucun label de production n'est disponible dans ce chemin et le concept drift n'est pas mesure.

**Impact** : Une derive d'entree ne prouve pas une degradation du modele, et une degradation de la relation entre variables et cible peut rester invisible.

**Fichier qui le prouve** : `docs/drift.md`.

**Piste d'amelioration** : Collecter les labels de production avec leur delai, puis suivre la performance et la stabilite de la relation entre variables et cible.

## Production simulee avec Docker Compose sans Alertmanager

**Constat** : Le deploiement est une simulation locale avec Docker Compose. Prometheus et Grafana sont presents, mais aucun service Alertmanager n'est deploye.

**Impact** : Les alertes sont visibles dans les interfaces locales, mais elles ne declenchent pas de notifications externes telles qu'un courriel, Slack ou PagerDuty.

**Fichier qui le prouve** : `docs/deployment_strategy.md`, `docs/monitoring.md`, `docker-compose.yml`.

**Piste d'amelioration** : Deployer Alertmanager, configurer ses routes et verifier les notifications dans un environnement cible.
