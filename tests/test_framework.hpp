// tests/test_framework.hpp
// Mini-framework de test commun à tous les tests (aucune dépendance externe,
// pas de GoogleTest). Chaque tests/test_xxx.cpp devient un exécutable
// enregistré dans CTest ; son main se termine par return testResult(),
// qui renvoie 0 si toutes les vérifications passent.
// Dépendances : bibliothèque standard uniquement.
// Auteur : Ghiles Djennad.

#pragma once
// Mini-framework de test maison : aucune installation nécessaire.
#include <cmath>
#include <iostream>

// Nombre de vérifications échouées dans l'exécutable de test courant
inline int g_failures = 0;

// Vérifie qu'une condition est vraie ; sinon affiche le fichier, la ligne et la condition
#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ":" << __LINE__                         \
                      << "  ECHEC : " << #condition << '\n';                 \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

// Compare deux réels à epsilon près (jamais de == entre deux double)
#define CHECK_NEAR(a, b, eps) CHECK(std::fabs((a) - (b)) <= (eps))

// Vérifie qu'une expression lève bien une exception
#define CHECK_THROWS(expression)                                             \
    do {                                                                     \
        bool thrown_ = false;                                                \
        try { (void)(expression); } catch (...) { thrown_ = true; }          \
        if (!thrown_) {                                                      \
            std::cerr << __FILE__ << ":" << __LINE__                         \
                      << "  ECHEC : aucune exception levée par "             \
                      << #expression << '\n';                                \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

// À appeler à la fin du main : le code de retour 0 signifie "succès" pour CTest
inline int testResult() {
    if (g_failures == 0) {
        std::cout << "Tous les tests sont passés\n";
        return 0;
    }
    std::cerr << g_failures << " vérification(s) en échec\n";
    return 1;
}