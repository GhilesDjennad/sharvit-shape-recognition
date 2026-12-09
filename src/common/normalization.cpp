// src/common/normalization.cpp
// Normalisation z-score : apprentissage de mu et sigma (fitNormalizer), puis
// application (normalize). Dans run_knn et run_vote, elle est apprise dans
// CHAQUE découpage sur la seule base d'apprentissage ; dans run_kmeans, sur
// toutes les formes (pas de base de test, labels non utilisés : pas de fuite).
// Dépendances : common/normalization.hpp.
// Auteur : Ghiles Djennad.

#include "common/normalization.hpp"

#include <cmath>
#include <stdexcept>

namespace rf {

// En dessous de cet écart-type, une composante est considérée comme constante.
// Exemple réel : la composante 0 de SA vaut toujours ~1 (écart-type 3.8e-6 sur
// les 18 classes) ; la composante 35 d'ART vaut toujours 0 (écart-type nul).
// Diviser par une valeur aussi petite transformerait des erreurs d'arrondi
// en une composante aussi importante que les autres.
// Les autres composantes ont un écart-type d'au moins ~1.7e-3 (YNG) : elles ne sont pas touchées.
static const double kMinStddev = 1e-4;

Normalizer fitNormalizer(const Dataset& train) {
    if (train.empty()) {
        throw std::invalid_argument("fitNormalizer : base d'apprentissage vide");
    }
    const std::size_t dim = train.front().features.size();
    const double n = static_cast<double>(train.size());

    Normalizer normalizer;
    normalizer.mean.assign(dim, 0.0);
    normalizer.stddev.assign(dim, 0.0);

    // 1er passage : moyenne de chaque composante, mu_j = (1/n) somme des x_j
    for (const Sample& sample : train) {
        for (std::size_t j = 0; j < dim; ++j) {
            normalizer.mean[j] += sample.features[j];
        }
    }
    for (std::size_t j = 0; j < dim; ++j) {
        normalizer.mean[j] /= n;
    }

    // 2e passage : écart-type de chaque composante (autour de la moyenne),
    // sigma_j = racine de (1/n) somme des (x_j - mu_j)^2 (écart-type de population).
    // Deux passages plutôt que la formule E[x^2] - E[x]^2, qui perd en précision.
    for (const Sample& sample : train) {
        for (std::size_t j = 0; j < dim; ++j) {
            const double diff = sample.features[j] - normalizer.mean[j];
            normalizer.stddev[j] += diff * diff;
        }
    }
    for (std::size_t j = 0; j < dim; ++j) {
        normalizer.stddev[j] = std::sqrt(normalizer.stddev[j] / n);
    }
    return normalizer;
}

Dataset normalize(const Dataset& data, const Normalizer& normalizer) {
    Dataset result = data;  // copie : on ne modifie jamais les données d'origine
    for (Sample& sample : result) {
        if (sample.features.size() != normalizer.mean.size()) {
            throw std::invalid_argument("normalize : taille de vecteur incompatible");
        }
        for (std::size_t j = 0; j < sample.features.size(); ++j) {
            if (normalizer.stddev[j] < kMinStddev) {
                sample.features[j] = 0.0;  // composante constante : elle ne discrimine rien
            } else {
                // z-score : z_j = (x_j - mu_j) / sigma_j, avec mu et sigma de l'apprentissage
                sample.features[j] = (sample.features[j] - normalizer.mean[j]) / normalizer.stddev[j];
            }
        }
    }
    return result;
}

}  // namespace rf