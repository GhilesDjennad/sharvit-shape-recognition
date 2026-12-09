// src/common/distance.hpp
// Distances de Minkowski entre deux vecteurs caractéristiques (annexe du sujet :
// L1 Manhattan, L2 euclidienne, Lp). Utilisées par le kNN (sujet 2.a) et donc
// par le vote (2.c), qui reçoivent la distance en paramètre (DistanceFn).
// Le k-means a sa propre distance au carré, locale à kmeans.cpp.
// Dépendances : common/dataset.hpp (type Features).
// Auteur : Ghiles Djennad.

#pragma once
#include <functional>
#include "common/dataset.hpp"

namespace rf {

// Distance de Manhattan (norme L1) : somme des |a_i - b_i|.
// Lève std::invalid_argument si a et b n'ont pas la même taille.
double manhattan(const Features& a, const Features& b);

// Distance euclidienne (norme L2) : racine de la somme des (a_i - b_i)^2.
// Lève std::invalid_argument si a et b n'ont pas la même taille.
double euclidean(const Features& a, const Features& b);

// Distance de Minkowski (norme Lp) : (somme des |a_i - b_i|^p)^(1/p), p >= 1.
// Lève std::invalid_argument si p < 1 (ce n'est plus une distance)
// ou si a et b n'ont pas la même taille.
double minkowski(const Features& a, const Features& b, double p);

// "N'importe quelle fonction distance" : permet de passer la distance en paramètre
using DistanceFn = std::function<double(const Features&, const Features&)>;

// Fabrique la distance Lp : distanceLp(1) = manhattan, distanceLp(2) = euclidean,
// sinon minkowski avec ce p. Lève std::invalid_argument si p < 1.
DistanceFn distanceLp(double p);

}  // namespace rf