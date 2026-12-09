"""Figures du rapport, tracées à partir des CSV de results/.

Dernier maillon de la chaîne : lecture -> normalisation -> découpage -> classifieur
-> métriques -> CSV de results/ (écrits par run_knn, run_vote et run_kmeans) -> figures.
Questions du sujet illustrées : 2.a (choix de k, distance, normalisation), 2.b (pureté
du k-means), 3.b (matrices de confusion), 3.c (courbes P/R et AUC, K = 12),
4.a (protocoles), 4.b (6 / 12 / 18 classes) et 4.c (jurys du vote).
Dépendances : pandas, matplotlib, numpy ; aucune dépendance au code C++.
Auteur : Ghiles Djennad.

Usage (depuis la racine du dépôt) :
    python scripts/plot_results.py
    python scripts/plot_results.py --results results --out figures

Prérequis : pip install pandas matplotlib
Chaque figure est enregistrée en PDF (vectoriel, net à toutes les tailles dans LaTeX).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on écrit seulement des fichiers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MultipleLocator

# ---------------------------------------------------------------------------
# Style commun
# ---------------------------------------------------------------------------
METHODES = ["ART", "ZRK", "GFD", "YNG", "SA"]
NOMS_LONGS = {"ART": "ART", "ZRK": "Zernike", "GFD": "GFD", "YNG": "Yang", "SA": "SA"}

# Une couleur et un marqueur par méthode, TOUJOURS les mêmes dans toutes les figures
# (palette catégorielle validée pour les daltoniens ; ordre fixe, jamais réattribué).
COULEURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
COULEUR = dict(zip(METHODES + ["Vote"], COULEURS))
MARQUEUR = {"ART": "o", "ZRK": "s", "GFD": "^", "YNG": "D", "SA": "v", "Vote": "P"}
CLASSES = [6, 12, 18]
ENCRE, ENCRE_2, GRILLE = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": ENCRE_2,
    "axes.labelcolor": ENCRE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRILLE,
    "grid.linewidth": 0.8,
    "xtick.color": ENCRE_2,
    "ytick.color": ENCRE_2,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "lines.markersize": 6,
    "pdf.fonttype": 42,  # polices intégrées proprement dans le PDF
})
POURCENT = FuncFormatter(lambda v, _: f"{v:.0f} %")
LARGEUR_PAGE = 6.3  # pouces : largeur de texte d'une page A4 avec marges de 2,5 cm


def virgule(x, decimales=2):
    """Nombre au format français : 0.66 -> '0,66'."""
    return f"{x:.{decimales}f}".replace(".", ",")


def enregistrer(fig, dossier, nom):
    chemin = dossier / f"{nom}.pdf"
    fig.savefig(chemin, bbox_inches="tight")
    plt.close(fig)
    print(f"  {chemin}")


def barres_groupees(ax, groupes, series, valeurs, couleurs, hachures=None):
    """Barres groupées : un groupe par élément de `groupes`, une barre par série.
    valeurs[s][g] = hauteur de la barre de la série s dans le groupe g."""
    n = len(series)
    largeur = 0.8 / n
    x = np.arange(len(groupes))
    for i, serie in enumerate(series):
        ax.bar(x + (i - (n - 1) / 2) * largeur, valeurs[i], width=largeur * 0.9,
               color=couleurs[i], label=serie, edgecolor="white", linewidth=0.6,
               hatch=hachures[i] if hachures else None, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(groupes)


# ---------------------------------------------------------------------------
# Lecture des CSV
# ---------------------------------------------------------------------------
def lire_scores(dossier, prefixe):
    """Concatène <prefixe>_scores_6c/12c/18c.csv ; accuracy convertie en %."""
    tables = []
    for c in CLASSES:
        chemin = dossier / f"{prefixe}_scores_{c}c.csv"
        if chemin.exists():
            tables.append(pd.read_csv(chemin))
        else:
            print(f"  (absent : {chemin.name})")
    df = pd.concat(tables, ignore_index=True)
    df["taux"] = df["accuracy"] * 100
    return df


def lire_courbe_pr(chemin):
    """Courbe P/R ; on ajoute le point de départ (rappel 0, précision 1),
    convention utilisée pour l'AUC dans pr_curve.cpp."""
    df = pd.read_csv(chemin)
    rappel = np.concatenate([[0.0], df["recall"].to_numpy()])
    precision = np.concatenate([[1.0], df["precision"].to_numpy()])
    return rappel, precision


def aire_sous_courbe(rappel, precision):
    """Méthode des trapèzes, identique à areaUnderCurve() en C++."""
    return float(np.sum(np.diff(rappel) * (precision[1:] + precision[:-1]) / 2))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_knn_taux_selon_k(knn, dossier):
    """2.a – choix de k : taux en leave-one-out (L2, sans normalisation)."""
    fig, axes = plt.subplots(1, 3, figsize=(LARGEUR_PAGE, 2.5), sharey=True)
    for ax, c in zip(axes, CLASSES):
        d = knn[(knn.nbClasses == c) & (knn.protocol == "loo")
                & (knn.distance == "L2") & (knn.normalized == "non")]
        for m in METHODES:
            dm = d[d.method == m].sort_values("k")
            ax.plot(dm.k, dm.taux, color=COULEUR[m], marker=MARQUEUR[m], label=NOMS_LONGS[m])
        ax.set_title(f"{c} classes", color=ENCRE)
        ax.set_xlabel("k")
        ax.set_xticks(sorted(d.k.unique()))
    axes[0].set_ylabel("Taux de reconnaissance")
    axes[0].yaxis.set_major_formatter(POURCENT)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    enregistrer(fig, dossier, "knn_taux_selon_k")


def fig_knn_distance_normalisation(knn, dossier, c=18):
    """2.a – choix de la distance et effet de la normalisation (k = 1, LOO)."""
    d = knn[(knn.nbClasses == c) & (knn.protocol == "loo") & (knn.k == 1)]
    configs = [("L1", "non", "L1, données brutes"), ("L2", "non", "L2, données brutes"),
               ("L1", "oui", "L1, normalisées"), ("L2", "oui", "L2, normalisées")]
    valeurs = [[d[(d.method == m) & (d.distance == dist) & (d.normalized == norm)].taux.iloc[0]
                for m in METHODES] for dist, norm, _ in configs]
    fig, ax = plt.subplots(figsize=(LARGEUR_PAGE, 2.6))
    barres_groupees(ax, [NOMS_LONGS[m] for m in METHODES], [lib for *_, lib in configs],
                    valeurs, COULEURS[:4], hachures=[None, None, "////", "////"])
    ax.set_ylabel("Taux de reconnaissance")
    ax.yaxis.set_major_formatter(POURCENT)
    ax.set_ylim(0, 100)
    ax.set_title(f"kNN, k = 1, leave-one-out, {c} classes", color=ENCRE)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    enregistrer(fig, dossier, f"knn_distance_normalisation_{c}c")


def fig_courbes_pr(dossier_res, dossier, c):
    """3.c – courbes précision/rappel (K = 12) : meilleure config de chaque méthode + vote."""
    fig, ax = plt.subplots(figsize=(LARGEUR_PAGE * 0.62, 3.2))
    # Les CSV *_pr_* viennent du leave-one-out (N_u = 11) : le rappel avance par pas
    # de 1/11 et la précision au rang 12 vaut au mieux 11/12.
    courbes = [(m, dossier_res / f"knn_pr_{m}_{c}c.csv") for m in METHODES]
    courbes.append(("Vote", dossier_res / f"vote_pr_{c}c.csv"))
    for nom, chemin in courbes:
        if not chemin.exists():
            print(f"  (absent : {chemin.name})")
            continue
        rappel, precision = lire_courbe_pr(chemin)
        auc = aire_sous_courbe(rappel, precision)
        libelle = f"{NOMS_LONGS.get(nom, 'Vote (Borda)')}  (AUC {virgule(auc)})"
        ax.plot(rappel, precision, color=COULEUR[nom], marker=MARQUEUR[nom],
                markevery=(1, 2), label=libelle)
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="both")
    ax.set_title(f"Courbes précision/rappel, K = 12, {c} classes", color=ENCRE)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    enregistrer(fig, dossier, f"courbes_pr_{c}c")


def courbes_selon_classes(ax, series):
    """Une courbe par série, en fonction du nombre de classes (6, 12, 18).
    Les points de chaque série sont légèrement décalés en x pour que les valeurs
    identiques (souvent 100 % à 6 classes) restent toutes visibles.
    series = liste de (libellé, valeurs, couleur, marqueur, remplissage)."""
    n = len(series)
    for i, (libelle, valeurs, couleur, marqueur, plein) in enumerate(series):
        x = np.arange(len(CLASSES)) + (i - (n - 1) / 2) * 0.05
        ax.plot(x, valeurs, color=couleur, marker=marqueur, label=libelle,
                markerfacecolor=couleur if plein else "white")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels([f"{c} classes" for c in CLASSES])
    ax.set_xlim(-0.4, len(CLASSES) - 0.6)
    ax.yaxis.set_major_formatter(POURCENT)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))


def fig_taux_selon_nb_classes(knn, vote, dossier):
    """4.b – meilleur taux en leave-one-out selon le nombre de classes."""
    series = []
    for m in METHODES:
        valeurs = [knn[(knn.nbClasses == c) & (knn.protocol == "loo") & (knn.method == m)].taux.max()
                   for c in CLASSES]
        series.append((NOMS_LONGS[m], valeurs, COULEUR[m], MARQUEUR[m], True))
    valeurs = [vote[(vote.nbClasses == c) & (vote.protocol == "loo") & (vote.jury == "toutes")].taux.max()
               for c in CLASSES]
    series.append(("Vote", valeurs, COULEUR["Vote"], MARQUEUR["Vote"], True))
    fig, ax = plt.subplots(figsize=(LARGEUR_PAGE * 0.75, 2.6))
    courbes_selon_classes(ax, series)
    ax.set_ylabel("Meilleur taux (leave-one-out)")
    enregistrer(fig, dossier, "taux_selon_nb_classes")


def fig_taux_selon_protocole(knn, dossier, c=18):
    """4.a – comportement selon le protocole (kNN, L2, k = 1, sans normalisation)."""
    d = knn[(knn.nbClasses == c) & (knn.distance == "L2") & (knn.k == 1) & (knn.normalized == "non")]
    protocoles = [("loo", "Leave-one-out"), ("kfold4", "4-fold stratifié"),
                  ("holdout50x10", "Holdout 50/50 (x10)")]
    valeurs = [[d[(d.method == m) & (d.protocol == p)].taux.iloc[0] for m in METHODES]
               for p, _ in protocoles]
    fig, ax = plt.subplots(figsize=(LARGEUR_PAGE, 2.6))
    barres_groupees(ax, [NOMS_LONGS[m] for m in METHODES], [lib for _, lib in protocoles],
                    valeurs, COULEURS[:3])
    ax.set_ylabel("Taux de reconnaissance")
    ax.yaxis.set_major_formatter(POURCENT)
    ax.set_ylim(0, 100)
    ax.set_title(f"kNN, L2, k = 1, {c} classes", color=ENCRE)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    enregistrer(fig, dossier, f"taux_selon_protocole_{c}c")


def fig_vote_jurys(knn, vote, dossier):
    """4.c – le vote selon le jury, comparé à la meilleure méthode seule."""
    def meilleur_vote(jury):
        return [vote[(vote.nbClasses == c) & (vote.protocol == "loo") & (vote.jury == jury)].taux.max()
                for c in CLASSES]
    seule = [knn[(knn.nbClasses == c) & (knn.protocol == "loo")].taux.max() for c in CLASSES]
    series = [
        ("Vote, 5 méthodes", meilleur_vote("toutes"), COULEUR["Vote"], MARQUEUR["Vote"], True),
        ("Vote sans SA", meilleur_vote("sansSA"), "#6a4ce2", "X", True),
        ("Vote ART + Zernike + GFD", meilleur_vote("top3"), "#ec4647", "o", True),
        # Référence : gris neutre et marqueur creux, pour la distinguer des votes
        ("Meilleure méthode seule (kNN)", seule, ENCRE_2, "s", False),
    ]
    fig, ax = plt.subplots(figsize=(LARGEUR_PAGE * 0.75, 2.6))
    courbes_selon_classes(ax, series)
    ax.yaxis.set_major_locator(MultipleLocator(1))  # une graduation par point de %
    ax.set_ylabel("Meilleur taux (leave-one-out)")
    enregistrer(fig, dossier, "vote_jurys")


def fig_kmeans_purete(dossier_res, dossier):
    """2.b – pureté du k-means (6 classes) selon l'initialisation et la normalisation."""
    chemin = dossier_res / "kmeans_scores_6c.csv"
    if not chemin.exists():
        chemin = dossier_res / "kmeans_scores.csv"  # ancien nom, sans le suffixe _6c
    if not chemin.exists():
        print("  (absent : kmeans_scores_6c.csv)")
        return
    km = pd.read_csv(chemin)
    configs = [("raw", "random", "Brutes, init. aléatoire"), ("raw", "kmeans++", "Brutes, k-means++"),
               ("zscore", "random", "Normalisées, init. aléatoire"),
               ("zscore", "kmeans++", "Normalisées, k-means++")]
    valeurs = [[km[(km.method == m) & (km.normalized == n) & (km.init == i)].purity.iloc[0] * 100
                for m in METHODES] for n, i, _ in configs]
    fig, ax = plt.subplots(figsize=(LARGEUR_PAGE, 2.6))
    barres_groupees(ax, [NOMS_LONGS[m] for m in METHODES], [lib for *_, lib in configs],
                    valeurs, COULEURS[:4], hachures=[None, None, "////", "////"])
    ax.set_ylabel("Pureté")
    ax.yaxis.set_major_formatter(POURCENT)
    ax.set_ylim(0, 100)
    ax.set_title("k-means, k = 6, meilleur de 10 lancements", color=ENCRE)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    enregistrer(fig, dossier, "kmeans_purete_6c")


def fig_matrice_confusion(chemin, dossier, nom, titre):
    """3.b – matrice de confusion : une seule teinte, du blanc (0) au bleu foncé."""
    if not chemin.exists():
        print(f"  (absent : {chemin.name})")
        return
    mat = pd.read_csv(chemin, index_col=0).to_numpy()
    n = mat.shape[0]
    rampe = LinearSegmentedColormap.from_list(
        "bleu", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    taille = 3.4 if n > 6 else 2.6
    fig, ax = plt.subplots(figsize=(taille + 0.6, taille))
    im = ax.imshow(mat, cmap=rampe, vmin=0, vmax=mat.max())
    for i in range(n):
        for j in range(n):
            if mat[i, j] > 0:  # on n'écrit que les cases non nulles
                clair = mat[i, j] > 0.55 * mat.max()
                ax.text(j, i, int(mat[i, j]), ha="center", va="center",
                        fontsize=6 if n > 6 else 8, color="white" if clair else ENCRE)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(range(1, n + 1), fontsize=6 if n > 6 else 8)
    ax.set_yticklabels(range(1, n + 1), fontsize=6 if n > 6 else 8)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.grid(False)
    for cote in ax.spines.values():
        cote.set_visible(False)
    ax.set_title(titre, color=ENCRE)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).outline.set_visible(False)
    enregistrer(fig, dossier, nom)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Figures du rapport à partir de results/")
    parser.add_argument("--results", default="results", help="dossier des CSV")
    parser.add_argument("--out", default="figures", help="dossier où écrire les PDF")
    args = parser.parse_args()

    dossier_res = Path(args.results)
    dossier = Path(args.out)
    dossier.mkdir(parents=True, exist_ok=True)

    knn = lire_scores(dossier_res, "knn")
    vote = lire_scores(dossier_res, "vote")

    print("Figures écrites :")
    fig_knn_taux_selon_k(knn, dossier)
    fig_knn_distance_normalisation(knn, dossier)
    for c in CLASSES:
        fig_courbes_pr(dossier_res, dossier, c)
    fig_taux_selon_nb_classes(knn, vote, dossier)
    fig_taux_selon_protocole(knn, dossier)
    fig_vote_jurys(knn, vote, dossier)
    fig_kmeans_purete(dossier_res, dossier)
    fig_matrice_confusion(dossier_res / "vote_confusion_18c.csv", dossier,
                          "confusion_vote_18c", "Vote majoritaire, 18 classes")
    fig_matrice_confusion(dossier_res / "knn_confusion_GFD_18c.csv", dossier,
                          "confusion_knn_GFD_18c", "kNN sur GFD, 18 classes")


if __name__ == "__main__":
    main()