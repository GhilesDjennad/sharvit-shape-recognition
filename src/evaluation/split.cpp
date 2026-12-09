// src/evaluation/split.cpp
// Découpages apprentissage / test (sujet 3.a, cours 2, section 2.3).
// On ne renvoie que des INDICES : le même découpage s'applique aux 5 méthodes.
// Hasard : std::mt19937 initialisé avec la graine reçue, puis std::shuffle.
// mt19937 est fixé par la norme C++, mais pas l'algorithme de std::shuffle :
// même graine -> même découpage avec le même compilateur (g++ / libstdc++ ici),
// découpages différents mais équivalents possibles avec un autre (MSVC, clang).
// Dépendances : evaluation/split.hpp (common/dataset).
// Auteur : Ales Ferhani.

#include "evaluation/split.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

namespace rf {

namespace {

// Regroupe les indices par classe : byClass[c] = indices i tels que labels[i] == c,
// dans l'ordre croissant. Une classe sans élément donne une liste vide.
std::vector<std::vector<int>> indicesByClass(const std::vector<int>& labels) {
    if (labels.empty()) {
        throw std::invalid_argument("split : la liste des labels est vide");
    }
    int maxLabel = 0;
    for (int label : labels) {
        if (label < 0) {
            throw std::invalid_argument("split : label négatif " + std::to_string(label) +
                                        " (les labels commencent à 0)");
        }
        maxLabel = std::max(maxLabel, label);
    }
    std::vector<std::vector<int>> byClass(maxLabel + 1);
    for (int i = 0; i < static_cast<int>(labels.size()); ++i) {
        byClass[labels[i]].push_back(i);
    }
    return byClass;
}

// Construit l'ensemble d'apprentissage : tous les indices de 0 à n-1
// qui ne sont PAS dans le test. isTest[i] = true si i est en test.
std::vector<int> complementOf(const std::vector<bool>& isTest) {
    std::vector<int> train;
    for (int i = 0; i < static_cast<int>(isTest.size()); ++i) {
        if (!isTest[i]) {
            train.push_back(i);
        }
    }
    return train;  // déjà trié par construction
}

}  // namespace

std::vector<Split> leaveOneOut(int n) {
    // Avec n < 2, l'apprentissage serait vide : aucun classifieur possible
    if (n < 2) {
        throw std::invalid_argument("leaveOneOut : il faut au moins 2 échantillons");
    }
    std::vector<Split> splits;
    splits.reserve(n);
    for (int i = 0; i < n; ++i) {
        Split split;
        split.testIdx.push_back(i);      // l'élément i est testé...
        for (int j = 0; j < n; ++j) {    // ...par un système appris sur les n - 1 autres
            if (j != i) {
                split.trainIdx.push_back(j);
            }
        }
        splits.push_back(split);
    }
    return splits;
}

std::vector<Split> stratifiedKFold(const std::vector<int>& labels, int nbFolds,
                                   unsigned seed) {
    if (nbFolds < 2) {
        throw std::invalid_argument("stratifiedKFold : il faut au moins 2 paquets");
    }
    std::vector<std::vector<int>> byClass = indicesByClass(labels);

    // Chaque classe présente doit avoir au moins un élément par paquet,
    // sinon la stratification est impossible : on préfère une erreur claire.
    for (int c = 0; c < static_cast<int>(byClass.size()); ++c) {
        const int size = static_cast<int>(byClass[c].size());
        if (size > 0 && size < nbFolds) {
            throw std::invalid_argument(
                "stratifiedKFold : la classe " + std::to_string(c) + " a " +
                std::to_string(size) + " éléments, moins que " +
                std::to_string(nbFolds) + " paquets");
        }
    }

    // Un seul générateur pour tout l'appel : même graine -> même découpage
    std::mt19937 rng(seed);

    // foldOf[i] = numéro du paquet de l'échantillon i
    std::vector<int> foldOf(labels.size(), 0);
    // Le compteur continue d'une classe à l'autre : si une classe n'est pas
    // divisible par p, son "reste" ne tombe pas toujours dans le paquet 0.
    int next = 0;
    for (std::vector<int>& members : byClass) {
        std::shuffle(members.begin(), members.end(), rng);  // ordre aléatoire dans la classe
        for (int i : members) {
            foldOf[i] = next % nbFolds;  // distribution tour à tour
            ++next;
        }
    }
    // Exemple du projet : 12 formes par classe et p = 4 -> exactement 3 formes de
    // chaque classe par paquet, donc 9 par classe en apprentissage (N_u = 9).

    // Le paquet f sert de test, les p - 1 autres d'apprentissage
    std::vector<Split> splits(nbFolds);
    for (int f = 0; f < nbFolds; ++f) {
        std::vector<bool> isTest(labels.size(), false);
        for (int i = 0; i < static_cast<int>(labels.size()); ++i) {
            if (foldOf[i] == f) {
                isTest[i] = true;
                splits[f].testIdx.push_back(i);  // trié : on parcourt i dans l'ordre
            }
        }
        splits[f].trainIdx = complementOf(isTest);
    }
    return splits;
}

Split stratifiedHoldout(const std::vector<int>& labels, double trainRatio,
                        unsigned seed) {
    if (!(trainRatio > 0.0 && trainRatio < 1.0)) {
        throw std::invalid_argument("stratifiedHoldout : trainRatio doit être dans ]0, 1[");
    }
    std::vector<std::vector<int>> byClass = indicesByClass(labels);

    std::mt19937 rng(seed);
    std::vector<bool> isTest(labels.size(), false);
    Split split;

    for (int c = 0; c < static_cast<int>(byClass.size()); ++c) {
        std::vector<int>& members = byClass[c];
        const int size = static_cast<int>(members.size());
        if (size == 0) {
            continue;  // classe absente des labels
        }
        // Au moins 1 forme de chaque côté : il faut une classe apprise pour la prédire,
        // et testée pour l'évaluer.
        if (size < 2) {
            throw std::invalid_argument("stratifiedHoldout : la classe " + std::to_string(c) +
                                        " a moins de 2 éléments");
        }
        // Arrondi au plus proche (0,5 x 12 = 6 -> 6 / 6 par classe), puis borné à
        // [1, size - 1] pour garder au moins 1 forme de chaque côté.
        int nbTrain = static_cast<int>(std::lround(trainRatio * size));
        nbTrain = std::max(1, std::min(nbTrain, size - 1));

        std::shuffle(members.begin(), members.end(), rng);
        // Les nbTrain premiers (après mélange) en apprentissage, le reste en test
        for (int r = nbTrain; r < size; ++r) {
            isTest[members[r]] = true;
        }
    }

    for (int i = 0; i < static_cast<int>(labels.size()); ++i) {
        if (isTest[i]) {
            split.testIdx.push_back(i);
        }
    }
    split.trainIdx = complementOf(isTest);
    return split;
}

Dataset subset(const Dataset& data, const std::vector<int>& idx) {
    Dataset result;
    result.reserve(idx.size());
    for (int i : idx) {
        if (i < 0 || i >= static_cast<int>(data.size())) {
            throw std::out_of_range("subset : indice " + std::to_string(i) + " hors bornes");
        }
        result.push_back(data[i]);  // on garde l'ordre de idx
    }
    return result;
}

}  // namespace rf
