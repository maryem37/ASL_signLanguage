# Reconnaissance de signes ASL

Ce projet est un prototype Python qui reconnaît, à partir d'une webcam, des configurations statiques de la main correspondant aux chiffres **0 à 9** et aux lettres **A à Z** de l'alphabet ASL (American Sign Language).

MediaPipe extrait les points de repère de la main, puis un classificateur Random Forest prédit le signe. Il s'agit d'une reconnaissance de signes isolés : le projet ne traduit pas des phrases et ne reconnaît pas les signes qui dépendent du mouvement ou du contexte.

## Fonctionnement

1. **Collecte des images** — capture des images de la main pour chacune des 36 classes.
2. **Préparation des données** — détection des repères de la main et extraction de leurs coordonnées avec MediaPipe.
3. **Entraînement** — création d'un jeu de données et entraînement du Random Forest.
4. **Prédiction en direct** — détection d'une main dans le flux webcam et affichage du signe prédit.

## Structure du dépôt

```text
Sign-Language-And-Gesture-Detector-main/
├── collect_imgs.py             # collecte des images avec la webcam
├── create_dataset.py           # extraction des repères et création du dataset
├── train_classifier.py         # entraînement et sauvegarde du modèle
├── inference_classifier.py     # reconnaissance en temps réel
├── requirements.txt            # dépendances Python
├── data.pickle                 # dataset sérialisé fourni
└── model.p                      # modèle entraîné fourni
```

Les scripts et les fichiers du projet sont dans le sous-dossier `Sign-Language-And-Gesture-Detector-main`.

## Prérequis

- Python 3.10 recommandé
- Une webcam
- Un environnement graphique pour afficher la fenêtre OpenCV

## Installation

Depuis la racine du dépôt, créez un environnement virtuel et installez les dépendances :

```bash
python -m venv .venv
```

Activez-le, puis installez les paquets :

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install --upgrade pip
python -m pip install -r Sign-Language-And-Gesture-Detector-main/requirements.txt
```

## Utilisation

Avant le premier lancement, adaptez les chemins absolus définis dans les scripts à votre ordinateur :

- `collect_imgs.py` et `create_dataset.py` : `DATA_DIR`
- `train_classifier.py` : chemin de `data.pickle`
- `inference_classifier.py` : `model_path`

Les chemins présents dans le code pointent actuellement vers des emplacements propres à l'ordinateur de développement. Exécutez ensuite les commandes depuis le dossier du projet :

```bash
cd Sign-Language-And-Gesture-Detector-main
python collect_imgs.py
python create_dataset.py
python train_classifier.py
python inference_classifier.py
```

La collecte crée 100 images par classe. Pour chaque classe, appuyez sur **Q** lorsque la fenêtre de capture vous invite à commencer. Une fois la reconnaissance en direct ouverte, appuyez sur **Q** pour quitter.

Les fichiers `data.pickle` et `model.p` fournis permettent de démarrer avec les données et le modèle déjà présents. Si vous recréez le dataset ou réentraînez le modèle, vérifiez que les chemins de sortie et d'entrée des scripts correspondent entre eux.

## Dépendances

Les versions utilisées sont listées dans [`requirements.txt`](Sign-Language-And-Gesture-Detector-main/requirements.txt) : OpenCV, MediaPipe, scikit-learn et NumPy.
