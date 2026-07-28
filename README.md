# AT&T Spam Detector

## Contexte

AT&T souhaite détecter automatiquement les SMS de spam à partir du seul contenu du texte, pour protéger ses utilisateurs. Projet de certification (Jedha) : entraîner et comparer plusieurs modèles de deep learning sur cette tâche de classification binaire (ham/spam).

## Dataset

`data/spam.csv` — SMS Spam Collection (UCI), 5169 messages uniques après nettoyage (suppression des doublons et fusion des colonnes mal parsées du CSV d'origine). Classes déséquilibrées : ~87% ham / 13% spam.

## Démarche

1. **Analyse exploratoire** (`eda.ipynb`) : distribution de la longueur des textes par classe (le spam est plus long et plus concentré, proche de la limite SMS de 160 caractères), vocabulaire discriminant ham/spam, vérification des valeurs extrêmes.
2. **Prétraitement** (`spam-detector.ipynb`) : tokenisation (tiktoken `cl100k_base`), longueur de padding choisie à partir du taux de troncature par classe (75 tokens — ne tronque aucun spam), split stratifié train/val/test (70/15/15).
3. **Trois modèles**, du plus simple au plus sophistiqué, entraînés et évalués sur le même split :
   - **Embedding entraîné + max pooling** — couche d'embedding apprise from scratch ; max pooling plutôt que la moyenne, car le signal spam tient souvent en quelques mots-clés plutôt que dans le sens global du message.
   - **CNN 1D** — filtres convolutifs de tailles 2 à 5 (bi- à 5-grammes) en parallèle, pour capter des motifs locaux ("call now", "win a prize") sans dépendance séquentielle longue.
   - **Transfer learning** — embeddings gelés issus de `sentence-transformers` (`all-MiniLM-L6-v2`) + tête de classification entraînée dessus.
4. **Suivi des expériences** via MLflow (loss, précision/rappel/F1, backend SQLite local `mlflow.db`).

## Résultats (test set, classe spam)

| Modèle | Précision | Rappel | F1 |
|---|---|---|---|
| Embedding + max pooling | 0.97 | 0.91 | 0.94 |
| CNN 1D | 0.96 | 0.90 | 0.93 |
| Sentence-transformers | 1.00 | 0.94 | 0.97 |

## Conclusion

Les trois modèles dépassent largement une baseline "toujours ham" (87% d'accuracy) et progressent chacun sur le F1 spam. Le modèle par transfer learning est le plus performant, avec en particulier **0 faux positif** sur le test set — un point important ici puisqu'un ham classé à tort comme spam coûte plus cher à l'utilisateur (message légitime manqué) qu'un spam non détecté (simplement à supprimer). Le CNN, plus simple et rapide à entraîner que l'embedding seul, reste compétitif et confirme l'hypothèse de départ : le spam se détecte surtout par des motifs locaux plutôt que par une compréhension globale de la phrase.
