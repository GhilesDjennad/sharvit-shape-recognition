// tests/test_split.cpp
// Tests des découpages apprentissage / test sur des labels inventés.
// Sujet 3.a. Dépendances : test_framework.hpp, evaluation/split (common/dataset).
// Auteur : Ales Ferhani.

#include "test_framework.hpp"
#include "evaluation/split.hpp"

#include <vector>

namespace {

// Labels "6 classes x 12 échantillons", triés par classe comme le vrai dataset
std::vector<int> makeLabels(int nbClasses, int perClass) {
    std::vector<int> labels;
    for (int c = 0; c < nbClasses; ++c) {
        for (int s = 0; s < perClass; ++s) {
            labels.push_back(c);
        }
    }
    return labels;
}

// Vérifie qu'un découpage est une partition de {0, ..., n-1} :
// chaque indice est dans exactement un des deux ensembles.
bool isPartition(const rf::Split& split, int n) {
    std::vector<int> seen(n, 0);
    for (int i : split.trainIdx) {
        if (i < 0 || i >= n) return false;
        ++seen[i];
    }
    for (int i : split.testIdx) {
        if (i < 0 || i >= n) return false;
        ++seen[i];
    }
    for (int s : seen) {
        if (s != 1) return false;  // absent (0) ou en double / recouvrement (2)
    }
    return true;
}

// Nombre d'indices de idx dont le label vaut c
int countClass(const std::vector<int>& idx, const std::vector<int>& labels, int c) {
    int n = 0;
    for (int i : idx) {
        if (labels[i] == c) ++n;
    }
    return n;
}

// true si les deux découpages ont exactement les mêmes indices
bool sameSplit(const rf::Split& a, const rf::Split& b) {
    return a.trainIdx == b.trainIdx && a.testIdx == b.testIdx;
}

// LOO : n découpages, 1 forme testée chacun, partition de {0..n-1} ; exemple n = 4 fait à la main
void testLeaveOneOut() {
    const int n = 5;
    std::vector<rf::Split> splits = rf::leaveOneOut(n);
    CHECK(splits.size() == 5);
    for (int i = 0; i < n; ++i) {
        CHECK(splits[i].testIdx.size() == 1);
        CHECK(splits[i].testIdx[0] == i);       // le découpage i teste l'élément i
        CHECK(splits[i].trainIdx.size() == 4);  // appris sur les n - 1 autres
        CHECK(isPartition(splits[i], n));
    }
    // Exemple de l'explication : n = 4, découpage 2 -> apprentissage {0, 1, 3}
    std::vector<rf::Split> small = rf::leaveOneOut(4);
    CHECK((small[2].trainIdx == std::vector<int>{0, 1, 3}));

    CHECK_THROWS(rf::leaveOneOut(1));
    CHECK_THROWS(rf::leaveOneOut(0));
}

// 4-fold sur 6 classes x 12 : 18 formes en test par paquet, 3 par classe, chacune testée une fois
void testStratifiedKFold() {
    const std::vector<int> labels = makeLabels(6, 12);  // N = 72
    const int n = static_cast<int>(labels.size());
    std::vector<rf::Split> folds = rf::stratifiedKFold(labels, 4, 42);
    CHECK(folds.size() == 4);

    std::vector<int> timesTested(n, 0);
    for (const rf::Split& fold : folds) {
        CHECK(isPartition(fold, n));
        CHECK(fold.testIdx.size() == 18);   // 72 / 4
        CHECK(fold.trainIdx.size() == 54);
        // Stratification : 12 / 4 = 3 formes de chaque classe par paquet
        for (int c = 0; c < 6; ++c) {
            CHECK(countClass(fold.testIdx, labels, c) == 3);
            CHECK(countClass(fold.trainIdx, labels, c) == 9);
        }
        for (int i : fold.testIdx) ++timesTested[i];
    }
    // Chaque forme sert de test exactement une fois
    for (int t : timesTested) {
        CHECK(t == 1);
    }
}

// Même graine -> même découpage ; graines différentes -> découpages différents
void testStratifiedKFoldSeed() {
    const std::vector<int> labels = makeLabels(6, 12);
    std::vector<rf::Split> a = rf::stratifiedKFold(labels, 4, 7);
    std::vector<rf::Split> b = rf::stratifiedKFold(labels, 4, 7);
    std::vector<rf::Split> c = rf::stratifiedKFold(labels, 4, 8);

    // Même graine -> exactement le même découpage
    bool allSame = true;
    for (int f = 0; f < 4; ++f) {
        if (!sameSplit(a[f], b[f])) allSame = false;
    }
    CHECK(allSame);

    // Graines différentes -> découpage différent
    bool oneDiffers = false;
    for (int f = 0; f < 4; ++f) {
        if (!sameSplit(a[f], c[f])) oneDiffers = true;
    }
    CHECK(oneDiffers);
}

// Classes non divisibles par p (2 x 5, p = 2) : 5 formes par paquet grâce au compteur continu
void testStratifiedKFoldUnevenClasses() {
    // 2 classes de 5 éléments, p = 2 : 10 / 2 = 5 par paquet grâce au compteur continu
    const std::vector<int> labels = makeLabels(2, 5);
    std::vector<rf::Split> folds = rf::stratifiedKFold(labels, 2, 1);
    CHECK(folds[0].testIdx.size() == 5);
    CHECK(folds[1].testIdx.size() == 5);
    for (const rf::Split& fold : folds) {
        CHECK(isPartition(fold, 10));
        // 5 éléments par classe sur 2 paquets : 2 ou 3 par paquet
        for (int c = 0; c < 2; ++c) {
            const int k = countClass(fold.testIdx, labels, c);
            CHECK(k == 2 || k == 3);
        }
    }
}

// Erreurs : p < 2, classe plus petite que p, label négatif, labels vides
void testStratifiedKFoldErrors() {
    const std::vector<int> labels = makeLabels(3, 4);
    CHECK_THROWS(rf::stratifiedKFold(labels, 1, 0));    // au moins 2 paquets
    CHECK_THROWS(rf::stratifiedKFold(labels, 5, 0));    // classe de 4 < 5 paquets
    CHECK_THROWS(rf::stratifiedKFold({0, 0, -1, 1}, 2, 0));  // label négatif
    CHECK_THROWS(rf::stratifiedKFold({}, 2, 0));        // labels vides
}

// Holdout 50/50 : 6 / 6 par classe ; ratio 0,7 sur 12 -> 8 / 4 (arrondi de 8,4) ; reproductibilité
void testStratifiedHoldout() {
    const std::vector<int> labels = makeLabels(6, 12);
    rf::Split split = rf::stratifiedHoldout(labels, 0.5, 3);
    CHECK(isPartition(split, 72));
    CHECK(split.trainIdx.size() == 36);
    CHECK(split.testIdx.size() == 36);
    for (int c = 0; c < 6; ++c) {
        CHECK(countClass(split.trainIdx, labels, c) == 6);
        CHECK(countClass(split.testIdx, labels, c) == 6);
    }

    // Ratio 0,7 sur 12 : 8,4 -> 8 en apprentissage, 4 en test
    rf::Split split70 = rf::stratifiedHoldout(labels, 0.7, 3);
    CHECK(countClass(split70.trainIdx, labels, 0) == 8);
    CHECK(countClass(split70.testIdx, labels, 0) == 4);

    // Reproductibilité
    CHECK(sameSplit(rf::stratifiedHoldout(labels, 0.5, 3),
                    rf::stratifiedHoldout(labels, 0.5, 3)));
    CHECK(!sameSplit(rf::stratifiedHoldout(labels, 0.5, 3),
                     rf::stratifiedHoldout(labels, 0.5, 4)));
}

// Bornes : au moins 1 forme de chaque côté par classe ; ratios et classes invalides refusés
void testStratifiedHoldoutLimits() {
    const std::vector<int> labels = makeLabels(6, 12);
    // Ratio 0,05 : 0,6 -> arrondi à 1, et on garde au moins 1 forme par classe en apprentissage
    rf::Split tiny = rf::stratifiedHoldout(labels, 0.05, 0);
    // Ratio 0,99 : 11,9 -> 12, ramené à 11 pour garder 1 forme en test
    rf::Split huge = rf::stratifiedHoldout(labels, 0.99, 0);
    for (int c = 0; c < 6; ++c) {
        CHECK(countClass(tiny.trainIdx, labels, c) == 1);
        CHECK(countClass(huge.testIdx, labels, c) == 1);
    }
    CHECK_THROWS(rf::stratifiedHoldout(labels, 0.0, 0));
    CHECK_THROWS(rf::stratifiedHoldout(labels, 1.0, 0));
    CHECK_THROWS(rf::stratifiedHoldout({0, 0, 1}, 0.5, 0));  // classe 1 : un seul élément
}

// subset : ordre de idx respecté, liste vide, indices hors bornes refusés
void testSubset() {
    rf::Dataset data;
    for (int i = 0; i < 4; ++i) {
        rf::Sample s;
        s.label = i / 2;              // labels 0, 0, 1, 1
        s.index = i + 1;
        s.features = {static_cast<double>(10 * i)};
        data.push_back(s);
    }
    rf::Dataset part = rf::subset(data, {3, 0});
    CHECK(part.size() == 2);
    CHECK(part[0].label == 1);        // l'ordre de idx est respecté
    CHECK(part[0].index == 4);
    CHECK_NEAR(part[0].features[0], 30.0, 1e-12);
    CHECK(part[1].index == 1);
    CHECK(rf::subset(data, {}).empty());
    CHECK_THROWS(rf::subset(data, {4}));
    CHECK_THROWS(rf::subset(data, {-1}));
}

}  // namespace

int main() {
    testLeaveOneOut();
    testStratifiedKFold();
    testStratifiedKFoldSeed();
    testStratifiedKFoldUnevenClasses();
    testStratifiedKFoldErrors();
    testStratifiedHoldout();
    testStratifiedHoldoutLimits();
    testSubset();
    return testResult();
}
