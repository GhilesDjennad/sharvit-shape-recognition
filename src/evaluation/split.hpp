// src/evaluation/split.hpp
// Découpages apprentissage / test (sujet 3.a, cours 2 section 2.3) : leave-one-out,
// validation croisée stratifiée en p paquets, holdout stratifié. Maillon
// "découpage" de la chaîne, entre la lecture et le classifieur ; utilisé par
// run_knn et run_vote, et pour comparer les protocoles (sujet 4.a).
// Pas de découpage pour le k-means : il n'utilise pas les labels pour apprendre.
// Dépendances : common/dataset.hpp.
// Auteur : Ales Ferhani.

#pragma once
#include <vector>
#include "common/dataset.hpp"

namespace rf {

// Un découpage = indices (dans le dataset) des échantillons d'apprentissage et de test.
// On manipule des INDICES et non des copies pour appliquer exactement le même
// découpage aux 5 méthodes (indispensable pour le vote majoritaire).
// Les deux listes sont triées et forment une partition de {0, ..., n-1}.
struct Split {
    std::vector<int> trainIdx;
    std::vector<int> testIdx;
};

// n découpages : chaque échantillon est testé une fois, appris sur les n - 1 autres.
// Déterministe (pas de graine). Lève std::invalid_argument si n < 2.
std::vector<Split> leaveOneOut(int n);

// nbFolds (= p) découpages ; chaque classe est répartie équitablement entre les
// paquets (stratification), et chaque forme est testée exactement une fois.
// labels : à partir de 0. Même graine -> même découpage (std::mt19937).
// Lève std::invalid_argument si nbFolds < 2, si labels est vide, si un label est
// négatif ou si une classe présente a moins de nbFolds éléments.
std::vector<Split> stratifiedKFold(const std::vector<int>& labels, int nbFolds,
                                   unsigned seed);

// Un seul découpage : trainRatio des échantillons de CHAQUE classe en apprentissage
// (arrondi, et au moins 1 forme par classe de chaque côté). Même graine -> même
// découpage. Lève std::invalid_argument si trainRatio n'est pas dans ]0, 1[,
// si labels est vide, si un label est négatif ou si une classe a moins de 2 éléments.
Split stratifiedHoldout(const std::vector<int>& labels, double trainRatio,
                        unsigned seed);

// Extrait les échantillons dont les indices sont dans idx, dans l'ordre de idx.
// Lève std::out_of_range si un indice est hors de [0, data.size()[.
Dataset subset(const Dataset& data, const std::vector<int>& idx);

}  // namespace rf