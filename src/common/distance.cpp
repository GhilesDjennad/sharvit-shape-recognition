// src/common/distance.cpp
// Distances L1, L2 et Lp (annexe du sujet), utilisées par le kNN (sujet 2.a)
// et le vote (2.c). Les apps n'utilisent que L1 et L2.
// Dépendances : common/distance.hpp.
// Auteur : Ghiles Djennad.

#include "common/distance.hpp"

#include <cmath>
#include <stdexcept>

namespace rf {

// Deux vecteurs doivent avoir la même taille pour qu'on puisse les comparer.
// Une taille différente signale un bug (mélange de deux méthodes, fichier tronqué...).
static void checkSameSize(const Features& a, const Features& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("distance : vecteurs de tailles différentes");
    }
}

// L1 = somme des |a_i - b_i|
double manhattan(const Features& a, const Features& b) {
    checkSameSize(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += std::fabs(a[i] - b[i]);
    }
    return sum;
}

// L2 = racine de la somme des (a_i - b_i)^2
double euclidean(const Features& a, const Features& b) {
    checkSameSize(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = a[i] - b[i];
        sum += diff * diff;  // plus rapide et plus précis que std::pow(diff, 2)
    }
    return std::sqrt(sum);
}

// Lp = (somme des |a_i - b_i|^p)^(1/p). Pour p < 1, l'inégalité triangulaire
// n'est plus vérifiée : ce n'est plus une distance, d'où l'exception.
double minkowski(const Features& a, const Features& b, double p) {
    if (p < 1.0) {
        throw std::invalid_argument("minkowski : p doit être >= 1");
    }
    checkSameSize(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += std::pow(std::fabs(a[i] - b[i]), p);
    }
    return std::pow(sum, 1.0 / p);
}

DistanceFn distanceLp(double p) {
    // Cas particuliers : on renvoie les versions dédiées, plus rapides
    // (comparaison exacte voulue : seules les valeurs exactes 1 et 2 prennent ce raccourci,
    // toute autre valeur passe par minkowski, qui donne le même résultat en plus lent)
    if (p == 1.0) return manhattan;
    if (p == 2.0) return euclidean;

    if (p < 1.0) {
        throw std::invalid_argument("distanceLp : p doit être >= 1");
    }
    // Lambda qui "capture" p : elle se souvient de sa valeur pour chaque appel
    return [p](const Features& a, const Features& b) { return minkowski(a, b, p); };
}

}  // namespace rf