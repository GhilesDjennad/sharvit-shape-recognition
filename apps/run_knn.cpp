// apps/run_knn.cpp
// Expériences du kNN (étapes 2.a, 3 et 4 du sujet : choix de k et de la distance,
// protocoles de test 3.a / 4.a, métriques 3.b, courbe P/R 3.c, 6/12/18 classes 4.b).
// Chaîne complète : lecture -> découpage -> normalisation (sur l'apprentissage)
// -> kNN -> matrice de confusion et courbe P/R -> CSV.
// Dépendances : common (dataset, distance, normalization), evaluation
// (split, metrics, pr_curve), knn.
// Auteur : Ghiles Djennad.
// Usage : run_knn <dossier_data> <nbClasses> [dossier_resultats]
//
// Produit dans le dossier de résultats (par défaut "results") :
//   knn_scores_<C>c.csv           une ligne par configuration testée
//                                 (method,distance,k,normalized,protocol,nbClasses,accuracy,macroF,auc)
//   knn_confusion_<M>_<C>c.csv    matrice de confusion de la meilleure config de la méthode M
//   knn_pr_<M>_<C>c.csv           courbe précision/rappel (K = 12) de cette config
// <C> = nombre de classes, <M> = méthode (ART, ZRK...).
// Grille : 2 distances x 5 valeurs de k x 2 normalisations x 3 protocoles
// = 60 lignes par méthode, 300 lignes au total.

#include <algorithm>
#include <filesystem>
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
const int kHoldoutRepeats = 10;     // holdout répété avec 10 graines (kSeed .. kSeed + 9)
const unsigned kSeed = 42;          // graine fixe : découpages reproductibles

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
// UNE matrice de confusion cumulée sur tous les découpages : le taux obtenu est
// celui de toutes les formes de test du protocole (pour le holdout répété, cela
// revient à la moyenne des 10 taux ; aucun écart-type n'est calculé).
Result evaluate(const Dataset& data, const Config& config,
                const std::vector<Split>& splits, int nbClasses) {
    Result result{ConfusionMatrix(nbClasses), {}};
    std::vector<std::vector<PRPoint>> curves;

    for (const Split& split : splits) {
        Dataset train = subset(data, split.trainIdx);
        Dataset test = subset(data, split.testIdx);
        if (config.normalized) {
            // mu et sigma appris sur l'apprentissage SEUL, puis appliqués au test :
            // pas de fuite d'information du test vers l'apprentissage.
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
    // Courbe moyenne rang par rang sur toutes les requêtes du protocole
    result.prCurve = averageCurve(curves);
    return result;
}

// Les protocoles de test : nom -> liste de découpages.
// Mêmes découpages (indices) pour toutes les configurations d'une méthode,
// et les mêmes graines pour toutes les méthodes : comparaisons équitables.
//   loo          : leave-one-out, protocole principal (déterministe)
//   kfold4       : 4 paquets stratifiés, une seule répartition (graine 42)
//   holdout50x10 : holdout 50/50 stratifié, graines 42 à 51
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
    // nbClasses = C : on charge les classes 1 à C (12 formes chacune)
    const int nbClasses = std::stoi(argv[2]);
    const std::string outDir = (argc >= 4) ? argv[3] : "results";
    const std::string suffix = "_" + std::to_string(nbClasses) + "c.csv";

    try {
        std::filesystem::create_directories(outDir);  // crée le dossier de sortie s'il manque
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

            // Grille complète : distance x k x normalisation x protocole.
            // L'ordre des boucles fixe aussi l'ordre des lignes du CSV.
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
                            // (à égalité, on garde la première : la plus simple,
                            // car L1 avant L2, k croissant, sans normalisation d'abord).
                            // Attention : choisir et rapporter le même taux LOO
                            // est légèrement optimiste (pas de validation imbriquée).
                            if (protocolName == "loo" && r.confusion.accuracy() > bestAccuracy) {
                                bestAccuracy = r.confusion.accuracy();
                                best = config;
                            }
                        }
                    }
                }
            }

            // Détails de la meilleure configuration : matrice de confusion et courbe P/R,
            // toujours en leave-one-out (protocols.front()), où N_u = 11 pour toutes
            // les requêtes : les courbes des méthodes sont ainsi comparables.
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