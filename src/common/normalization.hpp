// src/common/normalization.hpp
// Normalisation z-score des vecteurs, composante par composante :
// z_j = (x_j - mu_j) / sigma_j. Deuxième maillon de la chaîne (après la lecture,
// avant le classifieur). Sert à comparer données brutes et normalisées pour le
// kNN (sujet 2.a), le vote (2.c) et le k-means (2.b) : utile car les échelles
// diffèrent beaucoup (ZRK jusqu'à ~13 000, les autres entre 0 et ~1).
// Dépendances : common/dataset.hpp.
// Auteur : Ghiles Djennad.

#pragma once
#include "common/dataset.hpp"

namespace rf {

// Paramètres de la normalisation z-score, composante par composante :
// mean[j] = mu_j et stddev[j] = sigma_j (écart-type de population, divisé par n).
struct Normalizer {
    Features mean;
    Features stddev;
};

// Apprend moyenne et écart-type SUR L'APPRENTISSAGE UNIQUEMENT
// (sinon le test "fuit" dans l'apprentissage et les résultats sont trop optimistes).
// Lève std::invalid_argument si la base est vide.
Normalizer fitNormalizer(const Dataset& train);

// Renvoie une COPIE de data où chaque composante vaut (x - mean) / stddev ;
// data n'est pas modifié. Labels et numéros sont conservés.
// Une composante d'écart-type quasi nul (< 1e-4) est mise à 0 : elle est
// constante, et diviser par un écart-type minuscule amplifierait les arrondis.
// Lève std::invalid_argument si la taille des vecteurs ne correspond pas au Normalizer.
Dataset normalize(const Dataset& data, const Normalizer& normalizer);

}  // namespace rf