#pragma once
#include "trellis.h"

struct Reduction {
    int rounds=0;
    int projected=0;
    int eligible=0;
    int limited=0;
    int64_t updates=0;
};

inline double shorten(Trellis& solver,std::vector<int>& region,const std::vector<uint8_t>& base,
    const std::vector<int>& frequency,int members,int64_t budget,int policy,int bound,Reduction& stats,bool maximize=false) {
    for (;;) {
        double ratio=solver.run(region,base,budget,true,maximize,solver.incremental && stats.rounds>0);
        if (solver.stopped) return NAN;
        if (!std::isnan(ratio)) {
            stats.updates=solver.cells;
            return ratio;
        }
        stats.limited=1;
        if (stats.rounds>=bound) return NAN;
        double best=-1.;
        int cut=-1;
        for (int pos=0;pos<(int)region.size();++pos) {
            int edge=region[pos];
            if (frequency[edge]>0 && frequency[edge]<members) continue;
            int begin=solver.first_touch[pos],end=solver.last_touch[pos];
            if (begin<0) continue;
            double saving=0.5*((solver.prefix[end+1]-solver.prefix[begin])+(solver.prefix[pos+1]-solver.prefix[pos]));
            double factor=base[edge]?-solver.weights[edge]:solver.weights[edge];
            double priority=policy==0?saving:policy==1?factor:std::log(std::max(1.,saving))+factor;
            if (!stats.rounds) ++stats.eligible;
            if (priority>best || cut<0) {
                best=priority;
                cut=pos;
            }
        }
        if (cut<0) return NAN;
        region.erase(region.begin()+cut);
        if (solver.incremental) solver.restrict_zero(cut,region);
        ++stats.rounds;
        stats.projected=region.size();
    }
}
