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

double manhattan(const Features& a, const Features& b) {
    checkSameSize(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += std::fabs(a[i] - b[i]);
    }
    return sum;
}

double euclidean(const Features& a, const Features& b) {
    checkSameSize(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = a[i] - b[i];
        sum += diff * diff;  // plus rapide et plus précis que std::pow(diff, 2)
    }
    return std::sqrt(sum);
}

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
    if (p == 1.0) return manhattan;
    if (p == 2.0) return euclidean;

    if (p < 1.0) {
        throw std::invalid_argument("distanceLp : p doit être >= 1");
    }
    // Lambda qui "capture" p : elle se souvient de sa valeur pour chaque appel
    return [p](const Features& a, const Features& b) { return minkowski(a, b, p); };
}

}  // namespace rf