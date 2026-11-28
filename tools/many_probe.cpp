#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

constexpr int Missing = 40000;
constexpr int Conversion = 100000;

int probe_fen(const std::string& fen, bool conversion, ProbeSession& session) {
    Position position;
    U16 raw;
    U64 flags;
    if (!position.from_fen(fen.c_str()) || !position.is_legal() ||
        position.number[WhitePawn] >= 4 || position.number[BlackPawn] >= 4)
        return Missing;

    if (conversion && probe_egtb(position, false, raw, flags, &session)) {
        int order;
        const int score = decode_root_dtc(raw, flags, order);
        if (!score) return 0;
        const int step = raw & (flags ? 0x1ff : 0x3ff);
        return (score > 0 ? 1 : -1) * (Conversion + order * 2048 + step);
    }
    return probe_egtb(position, true, raw, flags, &session) ? decode_root_dtm(raw) : Missing;
}

int main() {
    init();
    piece_index_init();
    if (!group_init()) return 2;
    std::cout << "ready" << std::endl;
    auto session = std::make_unique<ProbeSession>();
    unsigned probes = 0;
    for (std::string batch; std::getline(std::cin, batch);) {
        std::istringstream input(batch);
        std::string mode;
        std::getline(input, mode, '|');
        std::istringstream header(mode);
        char kind;
        int budget;
        if (!(header >> kind >> budget) || (kind != 'c' && kind != 'm') || budget < 1) return 1;
        const bool conversion = kind == 'c';
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(std::min(budget, conversion ? 75 : 12));
        bool first = true;
        for (std::string fen; std::getline(input, fen, '|');) {
            if (++probes == 256) {
                session = std::make_unique<ProbeSession>();
                probes = 0;
            }
            const int score = std::chrono::steady_clock::now() < deadline
                ? probe_fen(fen, conversion, *session) : Missing;
            if (!first) std::cout << ' ';
            std::cout << score;
            first = false;
        }
        std::cout << std::endl;
    }
}
