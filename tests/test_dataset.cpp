// tests/test_dataset.cpp
// Tests de la lecture des données (common/dataset, sujet étape 1) : noms des
// méthodes, chemins des fichiers, lecture d'un fichier, et chargement des vraies
// données de data/ (le test est lancé depuis la racine du dépôt, voir CMakeLists.txt).
// Dépendances : test_framework.hpp, common/dataset.
// Auteur : Ghiles Djennad.

#include "test_framework.hpp"
#include "common/dataset.hpp"

#include <cstdio>
#include <fstream>
#include <string>

using namespace rf;

// Chaque méthode doit donner le nom de son dossier dans data/
static void testMethodName() {
    CHECK(methodName(Method::ART) == "ART");
    CHECK(methodName(Method::ZRK) == "ZRK");
    CHECK(methodName(Method::GFD) == "GFD");
    CHECK(methodName(Method::YNG) == "YNG");
    CHECK(methodName(Method::SA) == "SA");
}

// Un nom par méthode, sans doublon : chaque méthode a bien son propre dossier
static void testMethodNamesAreDistinct() {
    for (std::size_t i = 0; i < kAllMethods.size(); ++i)
        for (std::size_t j = i + 1; j < kAllMethods.size(); ++j)
            CHECK(methodName(kAllMethods[i]) != methodName(kAllMethods[j]));
}

// Le chemin construit doit correspondre exactement aux fichiers de data/
static void testSampleFilePath() {
    CHECK(sampleFilePath(1, 3, Method::ART) == "ART/s01n003.art");
    CHECK(sampleFilePath(18, 12, Method::GFD) == "GFD/s18n012.gfd");
    CHECK(sampleFilePath(5, 10, Method::ZRK) == "ZRK/s05n010.zrk.txt");
    CHECK(sampleFilePath(2, 7, Method::YNG) == "YNG/s02n007.yng");
    CHECK(sampleFilePath(9, 1, Method::SA) == "SA/s09n001.sa");
}

// Écrit un petit fichier temporaire pour tester la lecture sans dépendre de data/
static std::string writeTempFile(const std::string& name, const std::string& content) {
    std::ofstream file(name);
    file << content;
    return name;
}

// Lecture : une valeur par ligne, fins de ligne CRLF, et 3 erreurs (fichier absent, vide, texte)
static void testReadFeatureFile() {
    // Format des vrais fichiers : une valeur par ligne
    std::string path = writeTempFile("tmp_ok.txt", "0.5\n1.25\n-3\n");
    Features f = readFeatureFile(path);
    CHECK(f.size() == 3);
    CHECK_NEAR(f[0], 0.5, 1e-12);
    CHECK_NEAR(f[2], -3.0, 1e-12);
    std::remove(path.c_str());

    // Fins de ligne Windows (comme les fichiers GFD)
    path = writeTempFile("tmp_crlf.txt", "1.5\r\n2.5\r\n");
    CHECK(readFeatureFile(path).size() == 2);
    std::remove(path.c_str());

    // Cas d'erreur : fichier absent, vide, ou contenant du texte
    CHECK_THROWS(readFeatureFile("fichier_qui_n_existe_pas.txt"));
    path = writeTempFile("tmp_vide.txt", "");
    CHECK_THROWS(readFeatureFile(path));
    std::remove(path.c_str());
    path = writeTempFile("tmp_texte.txt", "0.5\nabc\n");
    CHECK_THROWS(readFeatureFile(path));
    std::remove(path.c_str());
}

// Les tests sont lancés depuis la racine du projet (WORKING_DIRECTORY du CMake)
static const std::string kDataDir = "data";

// Vraies données : dimension de chaque méthode (36, 18, 100, 29, 20) et 72 / 216 formes
static void testLoadDatasetSizes() {
    // Taille attendue de chaque méthode (vérifiée sur les 216 fichiers)
    CHECK(loadDataset(kDataDir, Method::ART, 6).front().features.size() == 36);
    CHECK(loadDataset(kDataDir, Method::ZRK, 6).front().features.size() == 18);
    CHECK(loadDataset(kDataDir, Method::GFD, 6).front().features.size() == 100);
    CHECK(loadDataset(kDataDir, Method::YNG, 6).front().features.size() == 29);
    CHECK(loadDataset(kDataDir, Method::SA, 6).front().features.size() == 20);

    CHECK(loadDataset(kDataDir, Method::ART, 6).size() == 72);
    CHECK(loadDataset(kDataDir, Method::ART, 18).size() == 216);
}

// INVARIANT : formes triées par classe puis par numéro (l'élément 13 est s02n002)
static void testLoadDatasetOrder() {
    Dataset data = loadDataset(kDataDir, Method::ART, 6);
    // Ordre : classe puis échantillon -> l'élément 13 est s02n002
    CHECK(data[0].label == 0 && data[0].index == 1);
    CHECK(data[11].label == 0 && data[11].index == 12);
    CHECK(data[13].label == 1 && data[13].index == 2);
    CHECK(data[71].label == 5 && data[71].index == 12);
}

// labelsOf : 72 labels en 6 classes, de 0 (classe 1) à 5 (classe 6)
static void testLabelsOf() {
    std::vector<int> labels = labelsOf(loadDataset(kDataDir, Method::SA, 6));
    CHECK(labels.size() == 72);
    CHECK(labels.front() == 0);
    CHECK(labels.back() == 5);
}

int main() {
    testMethodName();
    testMethodNamesAreDistinct();
    testSampleFilePath();
    testReadFeatureFile();
    testLoadDatasetSizes();
    testLoadDatasetOrder();
    testLabelsOf();
    return testResult();
}