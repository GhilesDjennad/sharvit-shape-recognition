// src/kmeans/kmeans.hpp
// k-means / nuées dynamiques (sujet 2.b, annexe de l'énoncé), approche non
// supervisée : regroupe les formes en k clusters sans utiliser les labels, puis
// évaluation a posteriori avec les labels (classe majoritaire, pureté).
// Maillon "classifieur" de la chaîne pour run_kmeans ; pas de découpage
// apprentissage / test.
// Dépendances : common/dataset.hpp.
// Auteur : Ales Ferhani.

#pragma once
#include <vector>
#include "common/dataset.hpp"

namespace rf {

// Choix des centres de départ : k formes tirées au hasard, ou k-means++
// (centres écartés, tirage proportionnel à D(x)^2 ; complément hors cours).
enum class KMeansInit { RandomSamples, KMeansPlusPlus };

// Résultat d'un lancement. Aucun cluster n'est vide (réparation dans kmeans()).
struct KMeansResult {
    std::vector<int> assignment;      // assignment[i] = cluster de l'échantillon i
    std::vector<Features> centroids;  // centroids[c] = centre du cluster c
    double sse = 0.0;                 // J_e = somme des ||x - m_i||^2 (critère de l'annexe)
    int iterations = 0;               // nombre de tours affectation / recalcul effectués
};

// Un lancement de k-means (étapes 1 à 4 de l'annexe). N'utilise PAS les labels.
// Même graine -> même résultat. Lève std::invalid_argument si data est vide,
// si k n'est pas dans [1, n], si maxIterations <= 0 ou si les dimensions diffèrent.
KMeansResult kmeans(const Dataset& data, int k, int maxIterations, unsigned seed,
                    KMeansInit init = KMeansInit::RandomSamples);

// nbRuns lancements avec les graines seed, seed + 1, ..., seed + nbRuns - 1 ;
// garde celui de plus petit SSE (J_e), le premier en cas d'égalité.
// Lève std::invalid_argument si nbRuns <= 0 (et les erreurs de kmeans()).
KMeansResult bestOfRuns(const Dataset& data, int k, int maxIterations, int nbRuns,
                        unsigned seed, KMeansInit init = KMeansInit::RandomSamples);

// Évaluation a posteriori : chaque cluster reçoit la classe majoritaire de ses membres
// (renvoie clusterClass[c] = classe associée au cluster c ; égalité -> plus petite
// classe ; cluster vide -> -1). Deux clusters peuvent recevoir la même classe.
// Lève std::invalid_argument / std::out_of_range si nbClasses <= 0, si l'affectation
// ne correspond pas au dataset, ou si un cluster ou un label est hors bornes.
std::vector<int> clusterToClass(const KMeansResult& result, const Dataset& data,
                                int nbClasses);

// Pureté = proportion d'échantillons dont la classe est la classe majoritaire de leur cluster
// = (1/N) somme sur les clusters de max_j |c ∩ classe_j|. Avec l'association
// majoritaire, c'est aussi le taux de reconnaissance. Mêmes exceptions que clusterToClass.
double purity(const KMeansResult& result, const Dataset& data, int nbClasses);

}  // namespace rf