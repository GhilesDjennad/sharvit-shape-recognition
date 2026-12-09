// apps/run_vote.cpp
// Expériences du vote majoritaire (étapes 2.c, 3 et 4 du sujet : vote des méthodes,
// protocoles 3.a / 4.a, métriques 3.b, courbe P/R 3.c, 6/12/18 classes 4.b).
// Chaîne : lecture des 5 méthodes -> même découpage d'indices pour toutes ->
// normalisation par méthode (sur l'apprentissage) -> vote -> métriques -> CSV.
// Dépendances : common (dataset, normalization), evaluation (split, metrics,
// pr_curve), vote (donc knn).
// Auteur : Ghiles Djennad.
// Usage : run_vote <dossier_data> <nbClasses> [dossier_resultats]
//
// Produit dans le dossier de résultats (par défaut "results") :
//   vote_scores_<C>c.csv       une ligne par jury, configuration et protocole
//                              (jury,distance,k,normalized,protocol,nbClasses,accuracy,macroF,auc)
//   vote_confusion_<C>c.csv    matrice de confusion du vote à 5 méthodes (meilleure config)
//   vote_pr_<C>c.csv           courbe précision/rappel (K = 12, classement de Borda)
// Grille : 3 jurys x 2 distances x 2 valeurs de k x 2 normalisations x 3 protocoles
// = 72 lignes.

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
#include "vote/majority_vote.hpp"

using namespace rf;

namespace {

// ---- Paramètres des expériences (un seul endroit à modifier) ----
// Grille plus petite que run_knn : k limité à 1 et 3 (avec le kNN seul, le
// meilleur k est toujours petit, et chaque évaluation fait tourner un kNN par méthode).
// Protocoles, K et graines identiques à run_knn, pour comparer vote et méthodes seules.
const std::vector<int> kValues = {1, 3};
const std::vector<double> kDistances = {1.0, 2.0};  // L1, L2
const std::vector<bool> kNormalizations = {false, true};
const int kPrK = 12;
const int kNbFolds = 4;
const double kHoldoutRatio = 0.5;
const int kHoldoutRepeats = 10;
const unsigned kSeed = 42;

// Un "jury" = un sous-ensemble des 5 méthodes qui votent ensemble.
// "toutes" est le vote demandé par le sujet ; les deux autres sont une
// analyse exploratoire (choisis APRÈS avoir vu les résultats du kNN).
struct Jury {
    std::string name;
    std::vector<Method> methods;
};
const std::vector<Jury> kJuries = {
    {"toutes", {Method::ART, Method::ZRK, Method::GFD, Method::YNG, Method::SA}},
    {"sansSA", {Method::ART, Method::ZRK, Method::GFD, Method::YNG}},
    {"top3", {Method::ART, Method::ZRK, Method::GFD}},
};

// Configuration commune aux kNN du jury
struct Config {
    double p;
    int k;
    bool normalized;
};

struct Result {
    ConfusionMatrix confusion;
    std::vector<PRPoint> prCurve;
};

std::string distanceName(double p) {
    return "L" + std::to_string(static_cast<int>(p));
}

// Évalue un jury avec une configuration sur une liste de découpages.
// dataByMethod[m] = base complète de la m-ième méthode du jury (mêmes formes, même ordre).
// Le MÊME découpage (des indices) est appliqué à toutes les méthodes.
Result evaluate(const std::vector<Dataset>& dataByMethod, const Config& config,
                const std::vector<Split>& splits, int nbClasses) {
    Result result{ConfusionMatrix(nbClasses), {}};
    std::vector<std::vector<PRPoint>> curves;

    for (const Split& split : splits) {
        std::vector<Dataset> trainByMethod;
        std::vector<Dataset> testByMethod;
        for (const Dataset& data : dataByMethod) {
            Dataset train = subset(data, split.trainIdx);
            Dataset test = subset(data, split.testIdx);
            if (config.normalized) {
                // Une normalisation PAR MÉTHODE, apprise sur son apprentissage seul
                const Normalizer normalizer = fitNormalizer(train);
                train = normalize(train, normalizer);
                test = normalize(test, normalizer);
            }
            trainByMethod.push_back(train);
            testByMethod.push_back(test);
        }

        // Un kNN par méthode du jury, tous avec la même configuration (k, distance)
        const std::vector<KnnClassifier> classifiers(
            dataByMethod.size(), KnnClassifier(config.k, distanceLp(config.p)));
        MajorityVoteClassifier vote(classifiers);
        vote.fit(trainByMethod);
        const std::vector<int> trainLabels = labelsOf(trainByMethod.front());

        // La forme de test t est décrite par un vecteur dans chaque méthode
        for (std::size_t t = 0; t < testByMethod.front().size(); ++t) {
            std::vector<Features> query;
            for (const Dataset& test : testByMethod) {
                query.push_back(test[t].features);
            }
            const int trueLabel = testByMethod.front()[t].label;
            result.confusion.add(trueLabel, vote.predict(query));

            // N_u = formes de la classe dans l'apprentissage (11 en LOO, 9 en 4-fold,
            // 6 en holdout) ; le classement est celui de la fusion de Borda
            const int nbRelevant = static_cast<int>(
                std::count(trainLabels.begin(), trainLabels.end(), trueLabel));
            curves.push_back(precisionRecallAtK(vote.rankLabels(query), trueLabel,
                                                nbRelevant, kPrK));
        }
    }
    result.prCurve = averageCurve(curves);
    return result;
}

// Les 3 protocoles, avec les mêmes graines que run_knn : loo, kfold4 (graine 42),
// holdout50x10 (graines 42 à 51). Les labels sont communs aux méthodes alignées.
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
        std::filesystem::create_directories(outDir);  // crée le dossier de sortie s'il manque
        std::ofstream scores(outDir + "/vote_scores" + suffix);
        if (!scores) {
            throw std::runtime_error("impossible d'écrire dans " + outDir);
        }
        scores << "jury,distance,k,normalized,protocol,nbClasses,accuracy,macroF,auc\n";

        for (const Jury& jury : kJuries) {
            std::vector<Dataset> dataByMethod;
            for (Method method : jury.methods) {
                dataByMethod.push_back(loadDataset(dataDir, method, nbClasses));
            }
            const auto protocols = makeProtocols(labelsOf(dataByMethod.front()));

            Config best{2.0, 1, false};
            double bestAccuracy = -1.0;

            for (double p : kDistances) {
                for (int k : kValues) {
                    for (bool normalized : kNormalizations) {
                        const Config config{p, k, normalized};
                        for (const auto& [protocolName, splits] : protocols) {
                            const Result r = evaluate(dataByMethod, config, splits, nbClasses);
                            scores << jury.name << ',' << distanceName(p) << ',' << k << ','
                                   << (normalized ? "oui" : "non") << ',' << protocolName << ','
                                   << nbClasses << ',' << r.confusion.accuracy() << ','
                                   << r.confusion.macroFMeasure() << ','
                                   << areaUnderCurve(r.prCurve) << '\n';

                            // Meilleure config = meilleur taux en leave-one-out ; à égalité,
                            // la première dans l'ordre des boucles (même règle que run_knn)
                            if (protocolName == "loo" && r.confusion.accuracy() > bestAccuracy) {
                                bestAccuracy = r.confusion.accuracy();
                                best = config;
                            }
                        }
                    }
                }
            }

            std::cout << "jury " << jury.name << " : meilleure config " << distanceName(best.p)
                      << ", k = " << best.k << ", normalisation " << (best.normalized ? "oui" : "non")
                      << " -> taux " << bestAccuracy * 100.0 << " %\n";

            // Détails (matrice + courbe) seulement pour le vote officiel à 5 méthodes
            if (jury.name == "toutes") {
                const Result r = evaluate(dataByMethod, best, protocols.front().second, nbClasses);
                r.confusion.writeCsv(outDir + "/vote_confusion" + suffix);
                writeCurveCsv(r.prCurve, outDir + "/vote_pr" + suffix);
                std::cout << "  AUC du vote (Borda, leave-one-out) : " << areaUnderCurve(r.prCurve) << '\n';
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << '\n';
        return 1;
    }
    return 0;
}