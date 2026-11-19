#pragma once
#include <vector>
#include "common/dataset.hpp"

namespace rf {

// Un découpage = indices (dans le dataset) des échantillons d'apprentissage et de test.
// On manipule des INDICES et non des copies pour appliquer exactement le même
// découpage aux 5 méthodes (indispensable pour le vote majoritaire).
struct Split {
    std::vector<int> trainIdx;
    std::vector<int> testIdx;
};

// n découpages : chaque échantillon est testé une fois, appris sur les n - 1 autres
std::vector<Split> leaveOneOut(int n);

// nbFolds découpages ; chaque classe est répartie équitablement entre les folds
std::vector<Split> stratifiedKFold(const std::vector<int>& labels, int nbFolds,
                                   unsigned seed);

// Un seul découpage : trainRatio des échantillons de CHAQUE classe en apprentissage
Split stratifiedHoldout(const std::vector<int>& labels, double trainRatio,
                        unsigned seed);

// Extrait les échantillons dont les indices sont dans idx
Dataset subset(const Dataset& data, const std::vector<int>& idx);

}  // namespace rf