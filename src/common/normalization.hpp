#pragma once
#include "common/dataset.hpp"

namespace rf {
// Applique (x - mean) / stddev à chaque vecteur.

// Paramètres de la normalisation z-score, composante par composante
struct Normalizer {
    Features mean;
    Features stddev;
};

// Apprend moyenne et écart-type SUR L'APPRENTISSAGE UNIQUEMENT
// (sinon le test "fuit" dans l'apprentissage et les résultats sont trop optimistes)
Normalizer fitNormalizer(const Dataset& train);

// Applique (x - mean) / stddev à chaque vecteur.
// Une composante d'écart-type quasi nul (< 1e-4) est mise à 0 : elle est
// constante, et diviser par un écart-type minuscule amplifierait les arrondis.
Dataset normalize(const Dataset& data, const Normalizer& normalizer);

}  // namespace rf