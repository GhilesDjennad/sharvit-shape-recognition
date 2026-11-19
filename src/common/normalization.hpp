#pragma once
#include "common/dataset.hpp"

namespace rf {

// Paramètres de la normalisation z-score, composante par composante
struct Normalizer {
    Features mean;
    Features stddev;
};

// Apprend moyenne et écart-type SUR L'APPRENTISSAGE UNIQUEMENT
// (sinon le test "fuit" dans l'apprentissage et les résultats sont trop optimistes)
Normalizer fitNormalizer(const Dataset& train);

// Applique (x - mean) / stddev à chaque vecteur.
// Une composante d'écart-type nul est mise à 0 (pas de division par zéro).
Dataset normalize(const Dataset& data, const Normalizer& normalizer);

}  // namespace rf