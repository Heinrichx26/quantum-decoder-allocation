#pragma once
#include "feedback_walk.h"

struct PairReduction {
    std::vector<int> residual;
    double strength[48], next[48], exit_mass[48];
    int partner[48];
    const std::vector<int>& select(const WalkModel& model, const std::vector<int>& active, double margin) {
        int size=active.size();
        if (size<10 || size>48) return active;
        int width=model.count+2;
        std::fill_n(strength,size,0.);
        std::fill_n(next,size,0.);
        std::fill_n(partner,size,-1);
        auto update=[&](int node,int other,double weight) {
            if (weight>strength[node]) {
                next[node]=strength[node];
                strength[node]=weight;
                partner[node]=other;
            } else next[node]=std::max(next[node],weight);
        };
        for (int pos=0;pos<size;++pos) {
            auto row=model.kernel.data()+model.ids[active[pos]]*width;
            exit_mass[pos]=row[model.count]+row[model.count+1];
            for (int dest=pos+1;dest<size;++dest) {
                double weight=row[model.ids[active[dest]]];
                update(pos,dest,weight);
                update(dest,pos,weight);
            }
        }
        residual.clear();
        for (int pos=0;pos<size;++pos) {
            int other=partner[pos];
            if (other>=0 && partner[other]==pos && strength[pos]>margin*std::max({next[pos],next[other],exit_mass[pos]*exit_mass[other]})) continue;
            residual.push_back(active[pos]);
        }
        return residual;
    }
};
