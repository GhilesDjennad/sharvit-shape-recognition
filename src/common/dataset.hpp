// src/common/dataset.hpp
// Types de base du projet et lecture des descripteurs (sujet, étape 1).
// Premier maillon de la chaîne : lecture -> normalisation -> découpage ->
// classifieur -> métriques -> résultats. Tous les autres modules manipulent
// les types définis ici (Features, Sample, Dataset, Method).
// Données : data/<METHODE>/sCCnNNN.<ext>, un nombre par ligne
// (CC = classe 01..18, NNN = numéro 001..012, ext = art, zrk.txt, gfd, yng, sa).
// Dépendances : bibliothèque standard uniquement.
// Auteur : Ghiles Djennad.

#pragma once
#include <string>
#include <vector>

namespace rf {

// Vecteur caractéristique d'une forme (36 valeurs pour ART, 18 ZRK, 100 GFD,
// 29 YNG, 20 SA).
using Features = std::vector<double>;

// Les 5 méthodes de représentation fournies par le prof.
// kAllMethods les donne dans un ordre fixe, utilisé partout (boucles, vote).
enum class Method { ART, ZRK, GFD, YNG, SA };
inline const std::vector<Method> kAllMethods = {
    Method::ART, Method::ZRK, Method::GFD, Method::YNG, Method::SA};

// Nom court de la méthode, qui est aussi le nom de son dossier dans data/ :
// Method::ART -> "ART". Lève std::invalid_argument pour une valeur inconnue.
std::string methodName(Method method);

// Une forme = un fichier data/<METHODE>/sCCnNNN.<ext>.
struct Sample {
    int label;          // classe, numérotée à partir de 0 : label = CC - 1 (s01 -> 0)
    int index;          // numéro de la forme NNN (1..12) : sert à l'affichage et à vérifier l'alignement des méthodes
    Features features;  // vecteur lu dans le fichier
};

// Une base = une liste de formes, pour UNE méthode.
using Dataset = std::vector<Sample>;

// Chemin relatif au dossier de données : (classe 1, forme 3, ART) -> "ART/s01n003.art".
// Noms en minuscules, classe sur 2 chiffres, numéro sur 3 chiffres.
// Remarque : sampleFileName est déclarée mais n'est ni définie ni utilisée
// (l'appeler provoquerait une erreur d'édition de liens).
std::string sampleFilePath(int classNumber, int sampleNumber, Method method);
std::string sampleFileName(int classNumber, int sampleNumber, Method method);

// Lit toutes les valeurs numériques d'un fichier de descripteur (une par ligne).
// Lève std::runtime_error si le fichier est introuvable, vide, ou contient
// une valeur non numérique.
Features readFeatureFile(const std::string& path);

// Charge les nbClasses premières classes (12 formes chacune) pour une méthode.
// Labels à partir de 0. Lève std::runtime_error si un fichier manque ou si
// deux vecteurs de la même méthode n'ont pas la même taille.
// INVARIANT : formes triées par classe puis par numéro, donc l'élément i
// est la même image dans les 5 datasets (indispensable pour le vote et pour
// appliquer le même découpage d'indices aux 5 méthodes).
Dataset loadDataset(const std::string& dataDir, Method method,
                    int nbClasses = 6, int samplesPerClass = 12);

// Liste des labels d'un dataset, dans le même ordre
// (entrée des découpages et du comptage des formes pertinentes).
std::vector<int> labelsOf(const Dataset& data);

}  // namespace rf