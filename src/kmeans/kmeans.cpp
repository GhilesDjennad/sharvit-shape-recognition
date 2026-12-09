// src/kmeans/kmeans.cpp
// k-means / nuées dynamiques ("Squared-error partitioning", annexe de l'énoncé).
// Critère minimisé : J_e = somme sur les clusters D_i de somme_{x dans D_i} ||x - m_i||^2
// Sujet 2.b. Chaque étape (affectation, recalcul des centres) ne peut que faire
// baisser J_e et le nombre de partitions est fini : l'algorithme converge, mais
// vers un minimum LOCAL, d'où bestOfRuns (plusieurs graines, plus petit J_e).
// Dépendances : kmeans/kmeans.hpp (common/dataset).
// Auteur : Ales Ferhani.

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
// Distance euclidienne car le centre est une moyenne : la moyenne minimise la somme
// des distances euclidiennes au carré (avec L1, le meilleur centre serait la médiane).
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

// Numéro du centre le plus proche de x ; current = cluster actuel de x (-1 si aucun).
// Règle d'égalité déterministe : on reste dans le cluster actuel s'il fait partie des
// plus proches, sinon on prend le plus petit numéro (inégalité stricte).
// Rester sur place évite qu'une forme oscille entre deux centres confondus
// (formes identiques), ce qui empêcherait l'algorithme de se stabiliser.
int nearestCentroid(const Features& x, const std::vector<Features>& centroids, int current) {
    int best = (current >= 0) ? current : 0;
    double bestDistance = squaredDistance(x, centroids[best]);
    for (int c = 0; c < static_cast<int>(centroids.size()); ++c) {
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
        const int c = nearestCentroid(data[i].features, centroids, assignment[i]);
        if (c != assignment[i]) {
            assignment[i] = c;
            changed = true;
        }
    }
    return changed;
}

// Cluster vide (aucune forme affectée, par ex. deux centres confondus) :
// on replace son centre sur la forme la plus éloignée de son propre centre,
// choisie dans un cluster d'au moins 2 formes (pour ne pas en vider un autre),
// et on affecte cette forme au cluster vide.
// k <= n garantit qu'un tel cluster existe tant qu'un cluster est vide (principe des tiroirs).
// Renvoie true si au moins un cluster a été réparé.
bool fixEmptyClusters(const Dataset& data, std::vector<Features>& centroids,
                      std::vector<int>& assignment) {
    const int k = static_cast<int>(centroids.size());
    std::vector<int> sizes(k, 0);
    for (int c : assignment) {
        ++sizes[c];
    }

    bool fixed = false;
    for (int empty = 0; empty < k; ++empty) {
        if (sizes[empty] > 0) {
            continue;
        }
        // Forme la plus éloignée de son centre (égalité : plus petit indice)
        int farthest = -1;
        double farthestDistance = -1.0;
        for (std::size_t i = 0; i < data.size(); ++i) {
            const int c = assignment[i];
            if (sizes[c] < 2) {
                continue;  // la retirer viderait son cluster
            }
            const double d = squaredDistance(data[i].features, centroids[c]);
            if (d > farthestDistance) {
                farthestDistance = d;
                farthest = static_cast<int>(i);
            }
        }
        // La forme change de cluster et devient le centre du cluster vide
        --sizes[assignment[farthest]];
        assignment[farthest] = empty;
        sizes[empty] = 1;
        centroids[empty] = data[farthest].features;
        fixed = true;
    }
    return fixed;
}

// Étape 3 : m_i = moyenne des formes du cluster D_i ("meilleur représentant" de D_i).
// Appelée après fixEmptyClusters : aucun cluster n'est vide ici
// (le "continue" n'est qu'une sécurité contre la division par zéro).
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
            continue;
        }
        for (std::size_t j = 0; j < dim; ++j) {
            centroids[c][j] = sums[c][j] / sizes[c];
        }
    }
}

// Table de contingence cluster x classe : counts[c][j] = |cluster c ∩ classe j|.
// C'est ici, et seulement pour l'évaluation, que les labels sont lus.
std::vector<std::vector<int>> clusterClassCounts(const KMeansResult& result,
                                                 const Dataset& data, int nbClasses) {
    if (nbClasses <= 0) {
        throw std::invalid_argument("clusterToClass / purity : nbClasses doit être > 0");
    }
    if (result.assignment.size() != data.size()) {
        throw std::invalid_argument(
            "clusterToClass / purity : l'affectation ne correspond pas au dataset");
    }
    const int k = static_cast<int>(result.centroids.size());
    std::vector<std::vector<int>> counts(k, std::vector<int>(nbClasses, 0));
    for (std::size_t i = 0; i < data.size(); ++i) {
        const int c = result.assignment[i];
        const int label = data[i].label;
        if (c < 0 || c >= k) {
            throw std::out_of_range("clusterToClass / purity : cluster " +
                                    std::to_string(c) + " hors de [0, k[");
        }
        if (label < 0 || label >= nbClasses) {
            throw std::out_of_range("clusterToClass / purity : label " +
                                    std::to_string(label) + " hors de [0, nbClasses[");
        }
        ++counts[c][label];
    }
    return counts;
}

// Classe majoritaire d'une ligne de la table (égalité : plus petite classe ; ligne vide : -1)
int majorityClass(const std::vector<int>& row) {
    int best = -1;
    int bestCount = 0;
    for (int j = 0; j < static_cast<int>(row.size()); ++j) {
        if (row[j] > bestCount) {  // stricte : la plus petite classe gagne les égalités
            bestCount = row[j];
            best = j;
        }
    }
    return best;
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
        // Réparer les clusters vides AVANT de recalculer les centres
        const bool fixed = fixEmptyClusters(data, result.centroids, result.assignment);
        result.iterations = iteration;
        if (!changed && !fixed) {
            // Stabilité : les centres sont déjà les moyennes de cette partition
            break;
        }
        updateCentroids(data, result.assignment, result.centroids);
    }

    // Les centres sont les moyennes de la partition finale : J_e est cohérent
    result.sse = computeSse(data, result.assignment, result.centroids);
    return result;
}

KMeansResult bestOfRuns(const Dataset& data, int k, int maxIterations, int nbRuns,
                        unsigned seed, KMeansInit init) {
    if (nbRuns <= 0) {
        throw std::invalid_argument("bestOfRuns : nbRuns doit être > 0");
    }
    // Le k-means converge vers un minimum LOCAL de J_e, qui dépend des centres de départ.
    // On relance avec les graines seed, seed + 1, ..., seed + nbRuns - 1 et on garde
    // le plus petit J_e. Ce n'est pas tricher : J_e n'utilise pas les labels.
    KMeansResult best = kmeans(data, k, maxIterations, seed, init);
    for (int run = 1; run < nbRuns; ++run) {
        KMeansResult current = kmeans(data, k, maxIterations,
                                      seed + static_cast<unsigned>(run), init);
        // Inégalité stricte : en cas d'égalité, on garde le premier lancement
        if (current.sse < best.sse) {
            best = current;
        }
    }
    return best;
}

std::vector<int> clusterToClass(const KMeansResult& result, const Dataset& data,
                                int nbClasses) {
    // Évaluation a posteriori : chaque cluster reçoit la classe majoritaire de ses membres.
    // Deux clusters peuvent recevoir la même classe (une classe peut alors n'être
    // jamais prédite). Un cluster vide reçoit -1 (n'arrive pas avec kmeans()).
    const std::vector<std::vector<int>> counts = clusterClassCounts(result, data, nbClasses);
    std::vector<int> clusterClass;
    for (const std::vector<int>& row : counts) {
        clusterClass.push_back(majorityClass(row));
    }
    return clusterClass;
}

double purity(const KMeansResult& result, const Dataset& data, int nbClasses) {
    // Pureté = (1/N) somme sur les clusters de max_j |c ∩ classe_j|
    // = proportion de formes appartenant à la classe majoritaire de leur cluster.
    // Avec l'association majoritaire, c'est aussi le taux de reconnaissance.
    const std::vector<std::vector<int>> counts = clusterClassCounts(result, data, nbClasses);
    if (data.empty()) {
        return 0.0;
    }
    int majoritySum = 0;
    for (const std::vector<int>& row : counts) {
        const int j = majorityClass(row);
        if (j >= 0) {
            majoritySum += row[j];
        }
    }
    return static_cast<double>(majoritySum) / data.size();
}

}  // namespace rf
