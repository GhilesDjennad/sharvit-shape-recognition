// src/kmeans/kmeans.cpp
// k-means / nuées dynamiques ("Squared-error partitioning", annexe de l'énoncé).
// Critère minimisé : J_e = somme sur les clusters D_i de somme_{x dans D_i} ||x - m_i||^2
#include "kmeans/kmeans.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace rf {

namespace {

// Distance euclidienne AU CARRÉ : c'est directement le terme ||x - m||^2 de J_e.
// Pas de racine : le centre le plus proche est le même qu'avec la distance L2
// (la racine est croissante), et le calcul est plus rapide.
double squaredDistance(const Features& a, const Features& b) {
    double sum = 0.0;
    for (std::size_t j = 0; j < a.size(); ++j) {
        const double diff = a[j] - b[j];
        sum += diff * diff;
    }
    return sum;
}

// Vérifie les paramètres et que tous les vecteurs ont la même dimension
void checkInput(const Dataset& data, int k, int maxIterations) {
    if (data.empty()) {
        throw std::invalid_argument("kmeans : le dataset est vide");
    }
    if (k <= 0 || k > static_cast<int>(data.size())) {
        throw std::invalid_argument("kmeans : k doit être dans [1, n], k = " +
                                    std::to_string(k));
    }
    if (maxIterations <= 0) {
        throw std::invalid_argument("kmeans : maxIterations doit être > 0");
    }
    const std::size_t dim = data[0].features.size();
    for (const Sample& sample : data) {
        if (sample.features.size() != dim) {
            throw std::invalid_argument("kmeans : vecteurs de dimensions différentes");
        }
    }
}

// Étape 1 (init aléatoire) : k formes DISTINCTES tirées au hasard servent de centres.
// On mélange la liste des indices et on garde les k premiers.
std::vector<Features> initRandomSamples(const Dataset& data, int k, std::mt19937& rng) {
    std::vector<int> indices(data.size());
    std::iota(indices.begin(), indices.end(), 0);  // 0, 1, ..., n-1
    std::shuffle(indices.begin(), indices.end(), rng);

    std::vector<Features> centroids;
    for (int c = 0; c < k; ++c) {
        centroids.push_back(data[indices[c]].features);
    }
    return centroids;
}

// Étape 1 (init k-means++, complément hors cours) : des centres de départ bien écartés.
// 1er centre tiré uniformément ; chaque centre suivant est tiré avec la probabilité
// P(x) = D(x)^2 / somme des D^2, où D(x) = distance de x au centre déjà choisi le plus proche.
std::vector<Features> initKMeansPlusPlus(const Dataset& data, int k, std::mt19937& rng) {
    const int n = static_cast<int>(data.size());
    std::vector<bool> isChosen(n, false);
    std::vector<Features> centroids;

    // 1er centre : une forme au hasard, uniformément
    std::uniform_int_distribution<int> uniformIndex(0, n - 1);
    const int first = uniformIndex(rng);
    isChosen[first] = true;
    centroids.push_back(data[first].features);

    // minD2[i] = D(x_i)^2 : distance au carré au centre choisi le plus proche
    std::vector<double> minD2(n);
    for (int i = 0; i < n; ++i) {
        minD2[i] = squaredDistance(data[i].features, data[first].features);
    }

    while (static_cast<int>(centroids.size()) < k) {
        double total = 0.0;  // somme des D^2
        for (int i = 0; i < n; ++i) {
            total += minD2[i];
        }

        int next = -1;
        if (total > 0.0) {
            // Tirage proportionnel à D^2 : on tire u uniforme dans [0, total[,
            // puis on parcourt les cumuls D^2 jusqu'à dépasser u.
            // Une forme avec D = 0 (déjà centre, ou identique à un centre) n'est jamais tirée.
            std::uniform_real_distribution<double> uniformReal(0.0, total);
            const double u = uniformReal(rng);
            double cumulative = 0.0;
            for (int i = 0; i < n; ++i) {
                cumulative += minD2[i];
                if (minD2[i] > 0.0 && cumulative > u) {
                    next = i;
                    break;
                }
            }
            // Sécurité contre les arrondis (u très proche de total) : dernière forme de poids > 0
            if (next == -1) {
                for (int i = n - 1; i >= 0; --i) {
                    if (minD2[i] > 0.0) {
                        next = i;
                        break;
                    }
                }
            }
        } else {
            // Somme des D^2 nulle : toutes les formes restantes sont identiques aux centres
            // déjà choisis, le tirage proportionnel est impossible.
            // On tire uniformément une forme parmi celles non encore choisies comme centre.
            std::vector<int> candidates;
            for (int i = 0; i < n; ++i) {
                if (!isChosen[i]) {
                    candidates.push_back(i);
                }
            }
            // k <= n garantit qu'il reste au moins un candidat
            std::uniform_int_distribution<int> uniformCandidate(
                0, static_cast<int>(candidates.size()) - 1);
            next = candidates[uniformCandidate(rng)];
        }

        isChosen[next] = true;
        centroids.push_back(data[next].features);
        // Mise à jour de D(x)^2 avec le nouveau centre
        for (int i = 0; i < n; ++i) {
            minD2[i] = std::min(minD2[i], squaredDistance(data[i].features, data[next].features));
        }
    }
    return centroids;
}

// Numéro du centre le plus proche de x.
// En cas d'égalité, on garde le plus petit numéro (inégalité stricte) : règle déterministe.
int nearestCentroid(const Features& x, const std::vector<Features>& centroids) {
    int best = 0;
    double bestDistance = squaredDistance(x, centroids[0]);
    for (int c = 1; c < static_cast<int>(centroids.size()); ++c) {
        const double d = squaredDistance(x, centroids[c]);
        if (d < bestDistance) {
            bestDistance = d;
            best = c;
        }
    }
    return best;
}

// Étape 2 : affecte chaque forme au centre le plus proche.
// Renvoie true si au moins une affectation a changé (sinon : stabilité).
bool assignToNearest(const Dataset& data, const std::vector<Features>& centroids,
                     std::vector<int>& assignment) {
    bool changed = false;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const int c = nearestCentroid(data[i].features, centroids);
        if (c != assignment[i]) {
            assignment[i] = c;
            changed = true;
        }
    }
    return changed;
}

// Étape 3 : m_i = moyenne des formes du cluster D_i ("meilleur représentant" de D_i).
// Un cluster vide garde provisoirement son ancien centre.
void updateCentroids(const Dataset& data, const std::vector<int>& assignment,
                     std::vector<Features>& centroids) {
    const int k = static_cast<int>(centroids.size());
    const std::size_t dim = data[0].features.size();
    std::vector<Features> sums(k, Features(dim, 0.0));
    std::vector<int> sizes(k, 0);  // n_i = taille de D_i

    for (std::size_t i = 0; i < data.size(); ++i) {
        const int c = assignment[i];
        ++sizes[c];
        for (std::size_t j = 0; j < dim; ++j) {
            sums[c][j] += data[i].features[j];
        }
    }
    for (int c = 0; c < k; ++c) {
        if (sizes[c] == 0) {
            continue;  // cluster vide : ancien centre conservé
        }
        for (std::size_t j = 0; j < dim; ++j) {
            centroids[c][j] = sums[c][j] / sizes[c];
        }
    }
}

// J_e = somme des distances au carré de chaque forme au centre de son cluster
double computeSse(const Dataset& data, const std::vector<int>& assignment,
                  const std::vector<Features>& centroids) {
    double sse = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        sse += squaredDistance(data[i].features, centroids[assignment[i]]);
    }
    return sse;
}

}  // namespace

KMeansResult kmeans(const Dataset& data, int k, int maxIterations, unsigned seed,
                    KMeansInit init) {
    checkInput(data, k, maxIterations);
    // Seule source de hasard : le choix des centres initiaux.
    // Même graine -> mêmes centres -> même résultat (le reste est déterministe).
    std::mt19937 rng(seed);

    KMeansResult result;
    // Étape 1 : partition initiale, définie par k centres de départ
    if (init == KMeansInit::RandomSamples) {
        result.centroids = initRandomSamples(data, k, rng);
    } else {
        result.centroids = initKMeansPlusPlus(data, k, rng);
    }

    // -1 = "pas encore affecté" : la première affectation change donc forcément
    result.assignment.assign(data.size(), -1);

    // Étape 4 : répéter 2 et 3 jusqu'à stabilité ou maxIterations
    for (int iteration = 1; iteration <= maxIterations; ++iteration) {
        const bool changed = assignToNearest(data, result.centroids, result.assignment);
        result.iterations = iteration;
        if (!changed) {
            // Stabilité : les centres sont déjà les moyennes de cette partition
            break;
        }
        updateCentroids(data, result.assignment, result.centroids);
    }

    // Les centres sont les moyennes de la partition finale : J_e est cohérent
    result.sse = computeSse(data, result.assignment, result.centroids);
    return result;
}

}  // namespace rf
