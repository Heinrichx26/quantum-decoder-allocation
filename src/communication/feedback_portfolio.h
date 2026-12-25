#pragma once

inline int portfolio_mode(int detectors, int budget) {
    if (detectors <= 100) return budget <= 11 ? 62 : 74;
    if (detectors <= 300) return budget <= 11 ? 73 : (budget <= 22 ? 84 : 81);
    return budget <= 11 ? 73 : (budget <= 22 ? 65 : 84);
}
