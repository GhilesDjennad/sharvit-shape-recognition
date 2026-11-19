#include <iostream>

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage : " << argv[0] << " <dossier_data> <nbClasses>\n";
        return 1;
    }
    return 0;
}