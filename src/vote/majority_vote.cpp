// src/vote/majority_vote.cpp
// Vote majoritaire (sujet 2.c) : chaque kNN du jury vote, la classe la plus votée
// gagne, les égalités sont départagées par la fusion de Borda. Borda fournit aussi
// le classement utilisé pour la courbe précision/rappel du vote (3.c).
// Dépendances : vote/majority_vote.hpp, knn/knn.hpp.
// Auteur : Ghiles Djennad.

#include "vote/majority_vote.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace rf {

MajorityVoteClassifier::MajorityVoteClassifier(std::vector<KnnClassifier> classifiers)
    : classifiers_(std::move(classifiers)) {
    if (classifiers_.empty()) {
        throw std::invalid_argument("MajorityVoteClassifier : aucun classifieur");
    }
}

void MajorityVoteClassifier::fit(const std::vector<Dataset>& trainByMethod) {
    if (trainByMethod.size() != classifiers_.size()) {
        throw std::invalid_argument("MajorityVoteClassifier::fit : une base par classifieur attendue");
    }
    // Vérification de l'INVARIANT : les bases des différentes méthodes doivent
    // contenir les mêmes formes, dans le même ordre (même classe, même numéro).
    // Sans cela, la forme i d'une méthode ne serait pas la même image que la
    // forme i d'une autre, et le vote mélangerait des formes différentes.
    const Dataset& reference = trainByMethod.front();
    for (const Dataset& train : trainByMethod) {
        if (train.size() != reference.size()) {
            throw std::invalid_argument("MajorityVoteClassifier::fit : bases de tailles différentes");
        }
        for (std::size_t i = 0; i < train.size(); ++i) {
            if (train[i].label != reference[i].label || train[i].index != reference[i].index) {
                throw std::invalid_argument("MajorityVoteClassifier::fit : bases non alignées");
            }
        }
    }

    for (std::size_t m = 0; m < classifiers_.size(); ++m) {
        classifiers_[m].fit(trainByMethod[m]);
    }
    // Labels communs à toutes les méthodes (alignées) : servent à traduire
    // le classement de Borda, qui travaille sur des indices, en labels.
    trainLabels_ = labelsOf(reference);
}

// Vérifie qu'on a bien un vecteur requête par classifieur
static void checkQuerySize(const std::vector<Features>& xByMethod, std::size_t expected) {
    if (xByMethod.size() != expected) {
        throw std::invalid_argument("MajorityVoteClassifier : un vecteur par méthode attendu");
    }
}

std::vector<int> MajorityVoteClassifier::votes(const std::vector<Features>& xByMethod) const {
    checkQuerySize(xByMethod, classifiers_.size());
    std::vector<int> result;
    for (std::size_t m = 0; m < classifiers_.size(); ++m) {
        result.push_back(classifiers_[m].predict(xByMethod[m]));
    }
    return result;
}

// Fusion de Borda : chaque méthode classe toute la base ; une forme reçoit
// (n - rang) points de chaque méthode (n points si elle est 1re, 1 si dernière).
// Avec un rang r compté à partir de 1, c'est le score de Borda N - r + 1
// (ici rank part de 0, d'où n - rank). On trie ensuite par total décroissant.
// Toutes les méthodes pèsent autant, y compris les plus faibles (SA, YNG).
// stable_sort : à total égal, l'ordre de la base est conservé (déterministe).
static std::vector<int> bordaRanking(const std::vector<KnnClassifier>& classifiers,
                                     const std::vector<Features>& xByMethod,
                                     std::size_t n) {
    std::vector<long> points(n, 0);
    for (std::size_t m = 0; m < classifiers.size(); ++m) {
        const std::vector<int> order = classifiers[m].rankIndices(xByMethod[m]);
        for (std::size_t rank = 0; rank < order.size(); ++rank) {
            points[order[rank]] += static_cast<long>(n - rank);
        }
    }
    std::vector<int> fused(n);
    std::iota(fused.begin(), fused.end(), 0);
    std::stable_sort(fused.begin(), fused.end(), [&points](int a, int b) {
        return points[a] > points[b];
    });
    return fused;
}

std::vector<int> MajorityVoteClassifier::rankLabels(const std::vector<Features>& xByMethod) const {
    checkQuerySize(xByMethod, classifiers_.size());
    std::vector<int> labels;
    for (int index : bordaRanking(classifiers_, xByMethod, trainLabels_.size())) {
        labels.push_back(trainLabels_[index]);
    }
    return labels;
}

int MajorityVoteClassifier::predict(const std::vector<Features>& xByMethod) const {
    // 1) Compter les voix de chaque classe
    std::map<int, int> count;
    for (int label : votes(xByMethod)) {
        ++count[label];
    }
    int bestCount = 0;
    for (const auto& [label, n] : count) {
        bestCount = std::max(bestCount, n);
    }
    std::set<int> tied;
    for (const auto& [label, n] : count) {
        if (n == bestCount) tied.insert(label);
    }

    // 2) Une seule classe en tête : c'est la réponse
    if (tied.size() == 1) {
        return *tied.begin();
    }

    // 3) Égalité (ex. 2-2-1) : on départage avec le classement fusionné de Borda.
    //    La première forme du classement dont la classe fait partie des ex aequo gagne.
    //    Choix : pas de rejet d'ambiguïté (cours 1) ; on utilise l'avis combiné
    //    de toutes les méthodes plutôt qu'une règle arbitraire (plus petit label).
    for (int label : rankLabels(xByMethod)) {
        if (tied.count(label) > 0) {
            return label;
        }
    }
    return *tied.begin();  // jamais atteint
}

}  // namespace rf