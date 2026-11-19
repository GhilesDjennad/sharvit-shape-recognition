// apps/run_knn.cpp
// Expériences du kNN (étapes 2.a, 3 et 4 du sujet).
// Usage : run_knn <dossier_data> <nbClasses> [dossier_resultats]
//
// Produit dans le dossier de résultats (par défaut "results") :
//   knn_scores_<C>c.csv           une ligne par configuration testée
//   knn_confusion_<M>_<C>c.csv    matrice de confusion de la meilleure config de la méthode M
//   knn_pr_<M>_<C>c.csv           courbe précision/rappel (K = 12) de cette config
// <C> = nombre de classes, <M> = méthode (ART, ZRK...).
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/normalization.hpp"
#include "evaluation/metrics.hpp"
#include "evaluation/pr_curve.hpp"
#include "evaluation/split.hpp"
#include "knn/knn.hpp"

using namespace rf;

namespace {

// ---- Paramètres des expériences (un seul endroit à modifier) ----
const std::vector<int> kValues = {1, 3, 5, 7, 9};
const std::vector<double> kDistances = {1.0, 2.0};  // L1, L2
const std::vector<bool> kNormalizations = {false, true};
const int kPrK = 12;                // K de la courbe précision/rappel (sujet)
const int kNbFolds = 4;             // k-fold : 9 formes en apprentissage / 3 en test par classe
const double kHoldoutRatio = 0.5;   // holdout : 6 / 6 par classe
const int kHoldoutRepeats = 10;     // holdout répété avec 10 graines, puis moyenné
const unsigned kSeed = 42;

// Une configuration du kNN
struct Config {
    Method method;
    double p;        // distance Lp
    int k;
    bool normalized;
};

// Résultat d'une configuration évaluée avec un protocole
struct Result {
    ConfusionMatrix confusion;
    std::vector<PRPoint> prCurve;   // courbe moyenne sur toutes les requêtes
};

std::string distanceName(double p) {
    return "L" + std::to_string(static_cast<int>(p));
}

// Évalue une configuration sur une liste de découpages.
// Pour chaque découpage : normalisation apprise sur l'apprentissage seul,
// kNN entraîné, puis chaque forme de test est classée et sert de requête P/R.
Result evaluate(const Dataset& data, const Config& config,
                const std::vector<Split>& splits, int nbClasses) {
    Result result{ConfusionMatrix(nbClasses), {}};
    std::vector<std::vector<PRPoint>> curves;

    for (const Split& split : splits) {
        Dataset train = subset(data, split.trainIdx);
        Dataset test = subset(data, split.testIdx);
        if (config.normalized) {
            const Normalizer normalizer = fitNormalizer(train);
            train = normalize(train, normalizer);
            test = normalize(test, normalizer);
        }

        KnnClassifier knn(config.k, distanceLp(config.p));
        knn.fit(train);
        const std::vector<int> trainLabels = labelsOf(train);

        for (const Sample& query : test) {
            result.confusion.add(query.label, knn.predict(query.features));

            // Formes pertinentes = formes de la même classe DANS L'APPRENTISSAGE
            // (11 en leave-one-out, 9 en 4-fold, 6 en holdout 50/50)
            const int nbRelevant = static_cast<int>(
                std::count(trainLabels.begin(), trainLabels.end(), query.label));
            curves.push_back(precisionRecallAtK(knn.rankLabels(query.features),
                                                query.label, nbRelevant, kPrK));
        }
    }
    result.prCurve = averageCurve(curves);
    return result;
}

// Les protocoles de test : nom -> liste de découpages
std::vector<std::pair<std::string, std::vector<Split>>> makeProtocols(const std::vector<int>& labels) {
    std::vector<Split> holdouts;
    for (int r = 0; r < kHoldoutRepeats; ++r) {
        holdouts.push_back(stratifiedHoldout(labels, kHoldoutRatio, kSeed + r));
    }
    return {
        {"loo", leaveOneOut(static_cast<int>(labels.size()))},
        {"kfold4", stratifiedKFold(labels, kNbFolds, kSeed)},
        {"holdout50x10", holdouts},
    };
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage : " << argv[0] << " <dossier_data> <nbClasses> [dossier_resultats]\n";
        return 1;
    }
    const std::string dataDir = argv[1];
    const int nbClasses = std::stoi(argv[2]);
    const std::string outDir = (argc >= 4) ? argv[3] : "results";
    const std::string suffix = "_" + std::to_string(nbClasses) + "c.csv";

    try {
        std::ofstream scores(outDir + "/knn_scores" + suffix);
        if (!scores) {
            throw std::runtime_error("impossible d'écrire dans " + outDir);
        }
        scores << "method,distance,k,normalized,protocol,nbClasses,accuracy,macroF,auc\n";

        for (Method method : kAllMethods) {
            const Dataset data = loadDataset(dataDir, method, nbClasses);
            const auto protocols = makeProtocols(labelsOf(data));

            Config best{method, 2.0, 1, false};
            double bestAccuracy = -1.0;

            for (double p : kDistances) {
                for (int k : kValues) {
                    for (bool normalized : kNormalizations) {
                        const Config config{method, p, k, normalized};
                        for (const auto& [protocolName, splits] : protocols) {
                            const Result r = evaluate(data, config, splits, nbClasses);
                            scores << methodName(method) << ',' << distanceName(p) << ',' << k << ','
                                   << (normalized ? "oui" : "non") << ',' << protocolName << ','
                                   << nbClasses << ',' << r.confusion.accuracy() << ','
                                   << r.confusion.macroFMeasure() << ','
                                   << areaUnderCurve(r.prCurve) << '\n';

                            // Meilleure config = meilleur taux en leave-one-out
                            // (à égalité, on garde la première : la plus simple)
                            if (protocolName == "loo" && r.confusion.accuracy() > bestAccuracy) {
                                bestAccuracy = r.confusion.accuracy();
                                best = config;
                            }
                        }
                    }
                }
            }

            // Détails de la meilleure configuration : matrice de confusion et courbe P/R
            const Result r = evaluate(data, best, protocols.front().second, nbClasses);
            const std::string name = methodName(method);
            r.confusion.writeCsv(outDir + "/knn_confusion_" + name + suffix);
            writeCurveCsv(r.prCurve, outDir + "/knn_pr_" + name + suffix);

            std::cout << name << " : meilleure config " << distanceName(best.p) << ", k = " << best.k
                      << ", normalisation " << (best.normalized ? "oui" : "non")
                      << " -> taux " << bestAccuracy * 100.0 << " %, AUC "
                      << areaUnderCurve(r.prCurve) << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << '\n';
        return 1;
    }
    return 0;
}