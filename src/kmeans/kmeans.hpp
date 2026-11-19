#pragma once
#include <vector>
#include "common/dataset.hpp"

namespace rf {

enum class KMeansInit { RandomSamples, KMeansPlusPlus };

struct KMeansResult {
    std::vector<int> assignment;      // assignment[i] = cluster de l'échantillon i
    std::vector<Features> centroids;  // centroids[c] = centre du cluster c
    double sse = 0.0;                 // somme des erreurs quadratiques (critère du cours)
    int iterations = 0;
};

// Un lancement de k-means (étapes 1 à 4 de l'annexe). N'utilise PAS les labels.
KMeansResult kmeans(const Dataset& data, int k, int maxIterations, unsigned seed,
                    KMeansInit init = KMeansInit::RandomSamples);

// nbRuns lancements avec des graines différentes ; garde celui de plus petit SSE
KMeansResult bestOfRuns(const Dataset& data, int k, int maxIterations, int nbRuns,
                        unsigned seed, KMeansInit init = KMeansInit::RandomSamples);

// Évaluation a posteriori : chaque cluster reçoit la classe majoritaire de ses membres
// (renvoie clusterClass[c] = classe associée au cluster c)
std::vector<int> clusterToClass(const KMeansResult& result, const Dataset& data,
                                int nbClasses);

// Pureté = proportion d'échantillons dont la classe est la classe majoritaire de leur cluster
double purity(const KMeansResult& result, const Dataset& data, int nbClasses);

}  // namespace rf