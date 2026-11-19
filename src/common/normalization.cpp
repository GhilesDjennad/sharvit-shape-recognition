#include "common/normalization.hpp"

#include <cmath>
#include <stdexcept>

namespace rf {

// En dessous de cet écart-type, une composante est considérée comme constante.
// Exemple réel : la composante 0 de SA vaut toujours ~1 (écart-type 3.8e-6) ;
// diviser par une valeur aussi petite transformerait des erreurs d'arrondi
// en une composante aussi importante que les autres.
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

    // 1er passage : moyenne de chaque composante
    for (const Sample& sample : train) {
        for (std::size_t j = 0; j < dim; ++j) {
            normalizer.mean[j] += sample.features[j];
        }
    }
    for (std::size_t j = 0; j < dim; ++j) {
        normalizer.mean[j] /= n;
    }

    // 2e passage : écart-type de chaque composante (autour de la moyenne)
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
                sample.features[j] = (sample.features[j] - normalizer.mean[j]) / normalizer.stddev[j];
            }
        }
    }
    return result;
}

}  // namespace rf