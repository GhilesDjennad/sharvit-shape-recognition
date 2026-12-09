# CMakeLists.txt
# Construction du projet SharvitB2 (C++17) : une bibliothèque "rf" qui contient
# tout le code de src/ (lecture -> normalisation -> découpage -> classifieurs ->
# métriques), un exécutable par app (run_knn, run_vote, run_kmeans) qui produit
# les CSV de results/, et un exécutable par test, lancé par CTest.
# Les fichiers sont trouvés par file(GLOB ...) : ajouter un .cpp dans src/, apps/
# ou tests/ suffit, il n'y a jamais besoin de modifier ce fichier.
# Usage : cmake -S . -B build -G "MinGW Makefiles" ; cmake --build build ;
#         ctest --test-dir build --output-on-failure
# Auteur : Ghiles Djennad.

cmake_minimum_required(VERSION 3.16)
project(ProjetRF LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Release par défaut : les expériences tournent beaucoup plus vite
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Avertissements du compilateur : ils signalent beaucoup de bugs avant l'exécution
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -pedantic)
endif()

# 1) Une bibliothèque "rf" avec tout le code des algorithmes (tous les .cpp de src/)
file(GLOB_RECURSE RF_SOURCES CONFIGURE_DEPENDS src/*.cpp)
add_library(rf STATIC ${RF_SOURCES})
target_include_directories(rf PUBLIC src)

# 2) Un exécutable par fichier de apps/ (run_knn.cpp -> ./build/run_knn)
file(GLOB APP_SOURCES CONFIGURE_DEPENDS apps/*.cpp)
foreach(app_source ${APP_SOURCES})
    get_filename_component(app_name ${app_source} NAME_WE)
    add_executable(${app_name} ${app_source})
    target_link_libraries(${app_name} PRIVATE rf)
endforeach()

# 3) Un exécutable de test par fichier tests/test_*.cpp, enregistré dans CTest
enable_testing()
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS tests/test_*.cpp)
foreach(test_source ${TEST_SOURCES})
    get_filename_component(test_name ${test_source} NAME_WE)
    add_executable(${test_name} ${test_source})
    target_link_libraries(${test_name} PRIVATE rf)
    # Les tests sont lancés depuis la racine du dépôt : test_dataset y trouve data/
    add_test(NAME ${test_name} COMMAND ${test_name} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()