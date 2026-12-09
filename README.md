# Reconnaissance de formes sur la base SharvitB2

Classification des 216 formes de la base **SharvitB2** (18 classes × 12 formes), décrites par **5 descripteurs** (ART, Zernike, GFD, Yang, signature angulaire).
Trois approches sont comparées : **kNN** et **vote majoritaire** (supervisés), **k-means** (non supervisé).
L'évaluation utilise plusieurs protocoles (leave-one-out, validation croisée, holdout), la matrice de confusion, la F-mesure et les courbes précision/rappel avec leur AUC.

Projet du cours *Introduction à la reconnaissance des formes*, M1 Informatique parcours VMI, Université Paris Cité, année 2026-2027.
Code en C++17, sans dépendance externe. Figures en Python (facultatif).

## Sommaire

1. [Prérequis](#prérequis)
2. [Récupérer le projet](#récupérer-le-projet)
3. [Structure du dépôt](#structure-du-dépôt)
4. [Compiler](#compiler)
5. [Lancer les tests](#lancer-les-tests)
6. [Lancer les expériences](#lancer-les-expériences)
7. [Générer les figures](#générer-les-figures)
8. [Données](#données)
9. [Méthodes en bref](#méthodes-en-bref)
10. [Principaux résultats](#principaux-résultats)
11. [Reproductibilité](#reproductibilité)
12. [Dépannage](#dépannage)
13. [Auteurs](#auteurs)

## Prérequis

| Outil | Version minimale | Usage |
|---|---|---|
| Compilateur C++17 | g++ 9 ou clang récent | compiler le code |
| CMake | 3.16 (3.20 pour `ctest --test-dir`) | configurer le projet |
| Python 3 + pandas + matplotlib | Python 3.8 ou plus | **seulement** pour les figures |

Le projet a été développé et testé avec g++ 16.2.0 (MSYS2), CMake 4.4.4 et Python 3.11.

### Windows

1. Installer **MSYS2** depuis [msys2.org](https://www.msys2.org/) (dossier par défaut : `C:\msys64`).
2. Ouvrir le terminal **MSYS2 MINGW64** et installer le compilateur et `make` :

   ```bash
   pacman -S mingw-w64-x86_64-gcc mingw-w64-x86_64-make
   ```

3. Installer **CMake** avec l'installeur officiel de [cmake.org](https://cmake.org/download/), en cochant l'ajout au PATH.
   Autre possibilité, depuis le terminal MSYS2 MINGW64 : `pacman -S mingw-w64-x86_64-cmake`.
4. Ajouter `C:\msys64\mingw64\bin` au **PATH** de Windows (Paramètres > Système > Informations système > Paramètres avancés du système > Variables d'environnement > `Path` > Nouveau).
   Adapter le chemin si MSYS2 est installé ailleurs (par exemple `E:\msys64\mingw64\bin`).
   Fermer puis rouvrir le terminal.
5. Vérifier, dans un **nouveau** terminal :

   ```powershell
   # PowerShell : écrire where.exe (where seul est un autre alias en PowerShell)
   where.exe g++
   g++ --version
   mingw32-make --version
   cmake --version
   ```

   ```bat
   :: cmd
   where g++
   g++ --version
   ```

   `where` doit afficher `C:\msys64\mingw64\bin\g++.exe`.

Sous Windows, on utilise le générateur CMake **`"MinGW Makefiles"`** (voir [Compiler](#compiler)).

### macOS

```bash
xcode-select --install        # outils en ligne de commande d'Apple (clang, make)
# Homebrew, s'il n'est pas déjà installé : voir https://brew.sh
brew install cmake
c++ --version
cmake --version
```

Le compilateur `c++` d'Apple (clang) convient : il gère le C++17. Il n'est pas nécessaire d'installer g++.

### Linux (Debian, Ubuntu)

```bash
sudo apt update
sudo apt install build-essential cmake
g++ --version
cmake --version
```

## Récupérer le projet

```bash
git clone https://github.com/GhilesDjennad/sharvit-shape-recognition.git
cd sharvit-shape-recognition
```

**Toutes les commandes qui suivent se lancent depuis la racine du dépôt.** Les programmes cherchent `data/` et écrivent dans `results/` par rapport au dossier courant.

## Structure du dépôt

```text
sharvit-shape-recognition/
├── CMakeLists.txt            configuration : bibliothèque rf, un exécutable par app et par test
├── data/                     descripteurs : ART/ ZRK/ GFD/ YNG/ SA/ (216 fichiers chacun)
├── src/                      code des algorithmes (bibliothèque rf, namespace rf)
│   ├── common/               lecture des données (dataset), distances L1/L2/Lp, normalisation z-score
│   ├── knn/                  classifieur kNN et classement complet de la base
│   ├── vote/                 vote majoritaire des 5 kNN, fusion de Borda
│   ├── kmeans/               k-means, initialisation k-means++, pureté
│   └── evaluation/           découpages (split), matrice de confusion et F-mesure (metrics),
│                             courbe précision/rappel et AUC (pr_curve)
├── apps/                     programmes d'expériences : run_knn, run_vote, run_kmeans
├── tests/                    un test par module + test_framework.hpp (mini-framework maison)
├── results/                  CSV produits par les apps (versionnés)
├── scripts/plot_results.py   figures du rapport à partir de results/
└── figures/                  figures PDF produites par le script
```

`CMakeLists.txt` repère automatiquement les fichiers. Tout `.cpp` ajouté dans `src/`, `apps/` ou `tests/` (sous le nom `test_*.cpp`) est compilé sans modifier ce fichier.

## Compiler

Le projet se configure une seule fois, puis se compile autant de fois que nécessaire.
CMake compile en mode **Release** par défaut, avec les avertissements `-Wall -Wextra -pedantic`.

**Windows** (PowerShell ou cmd) :

```powershell
cmake -S . -B build -G "MinGW Makefiles"
cmake --build build
```

**macOS et Linux** :

```bash
cmake -S . -B build
cmake --build build
```

La compilation produit, dans `build/`, la bibliothèque `rf`, trois programmes d'expériences (`run_knn`, `run_vote`, `run_kmeans`) et neuf programmes de tests (`test_*`).
Sous Windows, ces programmes portent l'extension `.exe`.

Pour compiler une seule cible : `cmake --build build --target run_knn`.

### Repartir d'un dossier `build` propre

Utile après un changement de générateur ou de compilateur. On supprime `build/`, puis on reconfigure.

```powershell
# PowerShell
Remove-Item -Recurse -Force build
```

```bat
:: cmd
rmdir /s /q build
```

```bash
# macOS et Linux
rm -rf build
```

## Lancer les tests

```bash
ctest --test-dir build --output-on-failure
```

Avec CMake < 3.20 (option `--test-dir` absente) : `cd build`, puis `ctest --output-on-failure`, puis `cd ..`.

Résultat attendu, en quelques secondes :

```text
100% tests passed out of 9
```

Les 9 tests (`tests/test_*.cpp`) couvrent la lecture des données, les distances, la normalisation, le kNN, le vote, les découpages, les métriques, les courbes précision/rappel et le k-means.
Ils utilisent un mini-framework maison (`tests/test_framework.hpp`) et de petits exemples dont le résultat est connu à la main.

## Lancer les expériences

Les trois programmes prennent les mêmes deux premiers arguments :

- `<dossier_data>` : le dossier des descripteurs, ici `data` ;
- `<nbClasses>` : le nombre de classes utilisées, **6, 12 ou 18** (les C premières classes de la base).

Les fichiers produits portent le suffixe `_<C>c` (par exemple `_6c`), où C est le nombre de classes. Un lancement en 18 classes n'écrase donc pas les résultats en 6 classes.
`run_knn` et `run_vote` créent leur dossier de sortie s'il n'existe pas. `run_kmeans` écrit toujours dans `results/`, qui est fourni dans le dépôt.

Selon le système, on écrit le programme ainsi :

| Système | Exemple |
|---|---|
| Windows, PowerShell | `.\build\run_knn.exe data 6` |
| Windows, cmd | `build\run_knn.exe data 6` |
| macOS, Linux | `./build/run_knn data 6` |

Chaque programme s'exécute en quelques secondes au plus.

### `run_knn` : kNN (sujet 2.a)

```text
run_knn <dossier_data> <nbClasses> [dossier_resultats]
```

Pour chaque descripteur, le programme évalue toutes les configurations suivantes :
- distance L1 ou L2 ;
- k = 1, 3, 5, 7 ou 9 ;
- données brutes ou normalisées (z-score) ;
- protocole leave-one-out, 4-fold stratifié ou holdout 50/50 répété 10 fois.

La meilleure configuration est choisie sur le taux en leave-one-out.
Le troisième argument, facultatif, change le dossier de sortie (`results` par défaut). Le dossier est créé s'il n'existe pas.

| Fichier produit | Contenu |
|---|---|
| `knn_scores_<C>c.csv` | une ligne par configuration et protocole : `method,distance,k,normalized,protocol,nbClasses,accuracy,macroF,auc` |
| `knn_confusion_<M>_<C>c.csv` | matrice de confusion de la meilleure configuration du descripteur M (leave-one-out) |
| `knn_pr_<M>_<C>c.csv` | courbe précision/rappel de cette configuration, rangs 1 à 12 : `rank,recall,precision` |

M vaut `ART`, `ZRK`, `GFD`, `YNG` ou `SA`.

### `run_vote` : vote majoritaire (sujet 2.c)

```text
run_vote <dossier_data> <nbClasses> [dossier_resultats]
```

Le programme fait voter un kNN par descripteur, avec la même configuration pour tous :
- distance L1 ou L2 ;
- k = 1 ou 3 ;
- données brutes ou normalisées ;
- mêmes trois protocoles que `run_knn`.

Trois **jurys** sont testés :
- `toutes` : les 5 descripteurs, c'est le vote demandé par le sujet ;
- `sansSA` : tous les descripteurs sauf SA ;
- `top3` : ART, ZRK et GFD.

Les jurys `sansSA` et `top3` sont une analyse exploratoire.

| Fichier produit | Contenu |
|---|---|
| `vote_scores_<C>c.csv` | une ligne par jury, configuration et protocole : `jury,distance,k,normalized,protocol,nbClasses,accuracy,macroF,auc` |
| `vote_confusion_<C>c.csv` | matrice de confusion du vote à 5 descripteurs, meilleure configuration (leave-one-out) |
| `vote_pr_<C>c.csv` | courbe précision/rappel du vote, construite sur le classement fusionné de Borda |

### `run_kmeans` : k-means (sujet 2.b)

```text
run_kmeans <dossier_data> <nbClasses>
```

Pour chaque descripteur, le programme lance un k-means avec k = nbClasses, dans les configurations suivantes :
- initialisation aléatoire ou k-means++ ;
- données brutes ou normalisées (z-score) ;
- meilleur de 10 lancements, au sens du critère J_e.

Il n'y a pas de découpage apprentissage/test : le k-means n'utilise pas les labels pour apprendre. Les labels ne servent qu'à l'évaluation (pureté).
Ce programme écrit toujours dans `results/`, il n'a pas de troisième argument.

| Fichier produit | Contenu |
|---|---|
| `kmeans_scores_<C>c.csv` | une ligne par descripteur, initialisation et normalisation : `method,init,normalized,nbClasses,sse,purity,accuracy` |
| `kmeans_confusion_<M>_<raw\|zscore>_<C>c.csv` | matrice de confusion (initialisation k-means++), chaque cluster prenant la classe majoritaire de ses membres |

Avec cette association majoritaire, le taux de reconnaissance est égal à la pureté. Les colonnes `purity` et `accuracy` sont donc identiques.

### Tout lancer en 6, 12 et 18 classes

```powershell
# PowerShell
foreach ($c in 6, 12, 18) { .\build\run_knn.exe data $c; .\build\run_vote.exe data $c; .\build\run_kmeans.exe data $c }
```

```bat
:: cmd (dans un fichier .bat, écrire %%c au lieu de %c)
for %c in (6 12 18) do (build\run_knn.exe data %c & build\run_vote.exe data %c & build\run_kmeans.exe data %c)
```

```bash
# macOS et Linux
for c in 6 12 18; do ./build/run_knn data $c; ./build/run_vote data $c; ./build/run_kmeans data $c; done
```

Remarque : le dépôt versionne les résultats du kNN et du vote en 6, 12 et 18 classes, mais ceux du k-means **en 6 classes seulement**, comme le demande le sujet.
La boucle ci-dessus crée en plus `kmeans_*_12c.csv` et `kmeans_*_18c.csv`.

## Générer les figures

Le script `scripts/plot_results.py` lit les CSV de `results/` et écrit 11 figures PDF dans `figures/`.
Il demande `pandas` et `matplotlib`. Un environnement virtuel est conseillé ; on le crée une fois, à la racine du dépôt.

**Windows, PowerShell** :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pandas matplotlib
python scripts\plot_results.py
```

Si PowerShell refuse d'exécuter `Activate.ps1`, lancer d'abord `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. Ce réglage ne vaut que pour la fenêtre en cours.

**Windows, cmd** :

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install pandas matplotlib
python scripts\plot_results.py
```

**macOS et Linux** :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas matplotlib
python scripts/plot_results.py
```

Pour quitter l'environnement virtuel : `deactivate`. Le dossier `.venv/` n'est pas à commiter.

Options du script : `--results` (dossier des CSV, `results` par défaut) et `--out` (dossier des PDF, `figures` par défaut).

| Figure (`figures/`) | Contenu |
|---|---|
| `knn_taux_selon_k.pdf` | taux du kNN selon k (L2, données brutes, leave-one-out), 6, 12 et 18 classes |
| `knn_distance_normalisation_18c.pdf` | effet de la distance (L1, L2) et de la normalisation (k = 1, 18 classes) |
| `courbes_pr_6c.pdf`, `courbes_pr_12c.pdf`, `courbes_pr_18c.pdf` | courbes précision/rappel (K = 12) des 5 descripteurs et du vote, avec leur AUC |
| `taux_selon_nb_classes.pdf` | meilleur taux en leave-one-out selon le nombre de classes |
| `taux_selon_protocole_18c.pdf` | taux selon le protocole (kNN, L2, k = 1, 18 classes) |
| `vote_jurys.pdf` | vote selon le jury, comparé au meilleur descripteur seul |
| `kmeans_purete_6c.pdf` | pureté du k-means (6 classes) selon l'initialisation et la normalisation |
| `confusion_vote_18c.pdf` | matrice de confusion du vote, 18 classes |
| `confusion_knn_GFD_18c.pdf` | matrice de confusion du kNN sur GFD, 18 classes |

Les figures fournies dans le dépôt ont été produites à partir des CSV de `results/`.

## Données

Le dossier `data/` contient les descripteurs fournis par l'enseignant, rangés **un dossier par descripteur**.
Chaque dossier contient 216 fichiers, un par forme. Les images des formes (`.pgm`) ne sont pas dans le dépôt.

| Dossier | Extension | Valeurs par fichier |
|---|---|---|
| `data/ART/` | `.art` | 36 |
| `data/ZRK/` | `.zrk.txt` | 18 |
| `data/GFD/` | `.gfd` | 100 |
| `data/YNG/` | `.yng` | 29 |
| `data/SA/` | `.sa` | 20 |

- **Noms des fichiers** : `sCCnNNN.<ext>`, en minuscules. CC est la classe (01 à 18) et NNN le numéro de la forme (001 à 012).
  Exemple : `data/GFD/s03n007.gfd` est la 7ᵉ forme de la classe 3. La casse compte sous macOS et Linux.
- **Format** : fichier texte, un nombre décimal par ligne, sans en-tête.
- **Renommage** : dans l'archive d'origine, le fichier Zernike de la forme `s05n011` s'appelait `s05n011.zrkt.txt`, ce qui est une faute de frappe.
  Il a été renommé en `data/ZRK/s05n011.zrk.txt`, comme les 215 autres. Son contenu n'a pas changé.
- **Remarques** :
  - la dernière composante d'ART vaut 0 pour toutes les formes ;
  - la première composante de SA est quasi constante (proche de 1) ;
  - les valeurs de ZRK vont jusqu'à environ 13 000, alors que les autres descripteurs restent de l'ordre de 0 à 1.
  
  Ces différences d'échelle expliquent l'intérêt de tester la normalisation.

Avec `<nbClasses>` = C, les programmes chargent les classes 1 à C, soit 12 × C formes.

## Méthodes en bref

### Les 5 descripteurs

| Code | Descripteur | Type | Dimension |
|---|---|---|---|
| ART | Angular Radial Transform (MPEG-7) | région | 36 |
| ZRK | moments de Zernike | région | 18 |
| GFD | Generic Fourier Descriptor (MPEG-7) | région | 100 |
| YNG | signature de Yang, structurelle (squelette) | structure | 29 |
| SA | signature angulaire : distance barycentre-contour, puis FFT | contour | 20 |

### Classifieurs

- **kNN** : une forme reçoit la classe majoritaire de ses k plus proches voisins, avec une distance de Minkowski L1 ou L2.
  En cas d'égalité, on prend la classe du voisin le plus proche.
- **Vote majoritaire** : un kNN par descripteur, puis chaque kNN vote. La classe qui reçoit le plus de voix l'emporte.
  - Une égalité est départagée par le classement fusionné de **Borda**. Chaque descripteur classe toute la base, et une forme reçoit (n − rang) points par descripteur.
  - Ce même classement sert à tracer la courbe précision/rappel du vote.
- **k-means** (nuées dynamiques, annexe du sujet) : il minimise J_e = Σᵢ Σ_{x∈Dᵢ} ‖x − mᵢ‖², avec la distance euclidienne.
  - Initialisation aléatoire ou **k-means++** ; on garde le meilleur de 10 lancements au sens de J_e (critère qui n'utilise pas les labels).
  - Un cluster vide voit son centre replacé sur la forme la plus éloignée.
  - Pour l'évaluation, chaque cluster prend la classe majoritaire de ses membres.
- **Normalisation z-score** : chaque composante devient (x − μ) / σ.
  - μ et σ sont appris **sur la base d'apprentissage seule**, pour éviter une fuite de données.
  - Une composante quasi constante (σ < 10⁻⁴) est mise à 0.

### Protocoles de test

| Protocole | Nom dans les CSV | Principe |
|---|---|---|
| Leave-one-out | `loo` | chaque forme est testée contre un système appris sur toutes les autres. **Protocole principal** : déterministe, il maximise l'apprentissage sur une petite base. |
| 4-fold stratifié | `kfold4` | 4 paquets ; chaque paquet contient 3 formes de chaque classe et sert une fois de test. |
| Holdout 50/50 répété | `holdout50x10` | 6 formes par classe en apprentissage, 6 en test, répété avec 10 graines ; le taux est cumulé sur les 10 tirages. |

Les découpages sont des listes d'indices : le même découpage s'applique aux 5 descripteurs.

### Métriques

- **Matrice de confusion** : lignes = vraie classe, colonnes = classe prédite.
- **Taux de reconnaissance** : somme de la diagonale / N.
- **Précision, rappel, F1 par classe**, et **F-mesure macro** (moyenne des F1 de toutes les classes).
  Un rapport non défini (par exemple une classe jamais prédite) vaut 0.
- **Courbe précision/rappel avec K = 12** :
  - pour chaque requête, précision et rappel sont calculés aux rangs 1 à 12 du classement ;
  - la courbe est ensuite moyennée rang par rang ;
  - l'**AUC** est l'aire sous cette courbe, calculée par la méthode des trapèzes à partir du point (rappel 0, précision 1).
  
  En leave-one-out, la requête est retirée de la base : il reste 11 formes de sa classe à retrouver.
- **k-means** : J_e (colonne `sse`) et **pureté** = (1/N) Σ_clusters (effectif de la classe majoritaire du cluster).

## Principaux résultats

Les chiffres ci-dessous sont lus dans les CSV de `results/`. Les apps les reproduisent à l'identique (voir [Reproductibilité](#reproductibilité)).

### kNN et vote : meilleur taux de reconnaissance en leave-one-out

Meilleure valeur de `accuracy` avec `protocol = loo`, sur toutes les configurations testées.
Sources : `results/knn_scores_<C>c.csv` et `results/vote_scores_<C>c.csv` (jury `toutes`).

| | 6 classes | 12 classes | 18 classes |
|---|---|---|---|
| kNN ART | 100,0 % | 97,9 % | 94,4 % |
| kNN ZRK | 100,0 % | 97,2 % | 93,1 % |
| kNN GFD | 100,0 % | 97,2 % | 97,2 % |
| kNN YNG | 98,6 % | 93,8 % | 88,0 % |
| kNN SA | 83,3 % | 77,1 % | 67,6 % |
| **Vote (5 descripteurs)** | **100,0 %** | **98,6 %** | **98,1 %** |

### AUC des courbes précision/rappel (K = 12, leave-one-out)

AUC par trapèzes de la meilleure configuration, calculée à partir de `results/knn_pr_<M>_<C>c.csv` et `results/vote_pr_<C>c.csv`. C'est la valeur affichée dans la légende de `figures/courbes_pr_<C>c.pdf`.

| | 6 classes | 12 classes | 18 classes |
|---|---|---|---|
| ART | 0,939 | 0,778 | 0,657 |
| ZRK | 0,926 | 0,785 | 0,701 |
| GFD | 0,896 | 0,805 | 0,762 |
| YNG | 0,856 | 0,623 | 0,459 |
| SA | 0,481 | 0,447 | 0,277 |
| Vote (Borda) | 0,914 | 0,747 | 0,673 |

### k-means : pureté en 6 classes

Source : `results/kmeans_scores_6c.csv` (k = 6, meilleur J_e sur 10 lancements).

| | Brutes, aléatoire | Brutes, k-means++ | z-score, aléatoire | z-score, k-means++ |
|---|---|---|---|---|
| ART | 0,986 | 0,986 | 0,986 | 0,806 |
| ZRK | 0,917 | 0,972 | 0,986 | 0,958 |
| GFD | 0,972 | 0,972 | 0,819 | 0,667 |
| YNG | 0,792 | 0,792 | 0,958 | 0,958 |
| SA | 0,653 | 0,542 | 0,625 | 0,486 |

### Ce qu'il faut retenir

- Le vote à 5 descripteurs est le plus stable quand le nombre de classes augmente : 98,1 % en 18 classes, contre 97,2 % pour le meilleur descripteur seul (GFD).
- SA est nettement le descripteur le moins discriminant, pour tous les classifieurs.
- Le z-score n'aide pas toujours. Pour le k-means, il améliore YNG (0,792 → 0,958) mais dégrade GFD (0,972 → 0,819 au mieux).
- Un J_e plus faible ne garantit pas une meilleure pureté : J_e ne regarde pas les classes.

La comparaison complète des protocoles se lit dans les colonnes `protocol` de `knn_scores_<C>c.csv` et `vote_scores_<C>c.csv`, et dans `figures/taux_selon_protocole_18c.pdf`.

## Reproductibilité

- Tout tirage aléatoire reçoit une **graine fixe**, passée en paramètre, et utilise `std::mt19937` :
  - découpages k-fold et holdout : graine 42 (holdout : 42 à 51) dans `run_knn` et `run_vote` ;
  - k-means : graines 0 à 9 dans `run_kmeans`.
- Le leave-one-out ne dépend d'aucun hasard.
- Le générateur `std::mt19937` est entièrement défini par la norme C++. En revanche, l'algorithme de `std::shuffle` et celui des distributions aléatoires dépendent de la bibliothèque standard.
  Les résultats sont donc identiques **avec le même compilateur et la même bibliothèque standard** (g++ / libstdc++).
  Avec un autre compilateur (clang / libc++ sous macOS, MSVC), les découpages aléatoires et les initialisations du k-means peuvent changer. Les résultats restent alors statistiquement équivalents, mais pas identiques à la décimale près. Le leave-one-out reste identique.
- Les CSV de `results/` ont été obtenus avec g++ 16.2.0 (MSYS2, Windows). Une recompilation suivie des boucles de [Tout lancer](#tout-lancer-en-6-12-et-18-classes) les redonne **octet pour octet**.

## Dépannage

| Problème | Cause | Solution |
|---|---|---|
| `g++` introuvable, ou `'g++' n'est pas reconnu…` | `mingw64\bin` n'est pas dans le PATH | Ajouter `C:\msys64\mingw64\bin` au PATH (voir [Windows](#windows)), puis **rouvrir** le terminal. Vérifier avec `where.exe g++` (PowerShell) ou `where g++` (cmd). |
| `where g++` n'affiche rien dans PowerShell | `where` est un alias de `Where-Object` en PowerShell | Écrire `where.exe g++`. |
| CMake choisit Visual Studio ou NMake, ou signale `CMAKE_CXX_COMPILER not set` | générateur par défaut inadapté sous Windows | Configurer avec `-G "MinGW Makefiles"`. Vérifier que `mingw32-make` est installé (`pacman -S mingw-w64-x86_64-make`). |
| `Error: generator : MinGW Makefiles … Does not match the generator used previously` | `build/` a été créé avec un autre générateur | Supprimer `build/` (voir [Repartir d'un dossier build propre](#repartir-dun-dossier-build-propre)), puis reconfigurer. |
| `undefined reference to 'main'` ou `WinMain` à l'édition de liens | un fichier de `apps/` ou `tests/` ne contient pas de fonction `main` (fichier vide) | Chaque `.cpp` de `apps/` et chaque `tests/test_*.cpp` devient un exécutable : il doit avoir un `main`. Pour un fichier encore vide, écrire un `main` minimal. |
| `undefined reference to 'rf::…'` | une fonction est déclarée dans un `.hpp` mais pas encore définie | Ne pas appeler une fonction qui n'est pas encore codée, ou la définir dans le `.cpp` correspondant. |
| `Erreur : readFeatureFile : impossible d'ouvrir data/ART/s01n001.art` | programme lancé hors de la racine du dépôt, ou mauvais `<dossier_data>` | Se placer à la racine du dépôt et passer `data`. Sous Linux et macOS, les noms de fichiers sont en minuscules et la casse compte. |
| `impossible d'ouvrir results/kmeans_scores_6c.csv` (`run_kmeans`) | le dossier `results/` n'existe pas dans le dossier courant | Lancer depuis la racine du dépôt (le dossier y est fourni), ou le créer : `mkdir results`. `run_knn` et `run_vote` créent eux-mêmes leur dossier de sortie. |
| `ModuleNotFoundError: No module named 'pandas'` (ou `'matplotlib'`) | dépendances Python absentes, ou environnement virtuel non activé | Activer `.venv`, puis `python -m pip install pandas matplotlib` (voir [Générer les figures](#générer-les-figures)). |
| `python` introuvable sous macOS ou Linux | la commande s'appelle `python3` | Utiliser `python3` pour créer le venv ; une fois le venv activé, `python` fonctionne. |
| `Activate.ps1 … l'exécution de scripts est désactivée` | politique d'exécution de PowerShell | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, puis relancer l'activation. |
| Accents mal affichés dans PowerShell (`d'├®crire` au lieu de `d'écrire`) | la console n'est pas en UTF-8 | `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8`, puis relancer le programme. Ce réglage ne vaut que pour la fenêtre en cours. |

## Auteurs

| Auteur | Partie |
|---|---|
| **Ghiles Djennad** | Bloc A : lecture des données, distances, normalisation, kNN, vote majoritaire, apps `run_knn` et `run_vote`, script de figures |
| **Ales Ferhani** | Bloc B : découpages (leave-one-out, k-fold stratifié, holdout), métriques (matrice de confusion, F-mesure), courbes précision/rappel et AUC, k-means, app `run_kmeans` |

Enseignant : **Laurent Wendling**, cours *Introduction à la reconnaissance des formes*, M1 Informatique VMI, Université Paris Cité.
