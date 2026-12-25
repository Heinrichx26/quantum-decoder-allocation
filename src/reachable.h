#pragma once
#include <vector>
#include <cstdint>

struct Reachability {
    std::vector<std::vector<int>> adjacent;
    std::vector<unsigned> active;
    std::vector<int> frontier;
    std::vector<uint8_t> exits;
    unsigned instance=0;
    const int *offsets,*rows;

    Reachability(int detectors,int edges,const int* const* params,const int* colors,const int* starts,const int* indices):
        adjacent(detectors),active(detectors),exits(detectors),offsets(starts),rows(indices) {
        for (int edge=0;edge<edges;++edge) if (!colors[edge]) {
            int src=params[0][edge],dest=params[1][edge];
            if (dest==-1) exits[src]|=1<<params[2][edge];
            else {
                adjacent[src].push_back(dest);
                adjacent[dest].push_back(src);
            }
        }
    }
    bool joined(const std::vector<int>& indices) {
        if (!(++instance)) {
            std::fill(active.begin(),active.end(),0);
            ++instance;
        }
        frontier.clear();
        int ends=0;
        for (int edge:indices) for (int item=offsets[edge];item<offsets[edge+1];++item) {
            int node=rows[item];
            if (active[node]==instance) continue;
            active[node]=instance;
            ends|=exits[node];
            if (exits[node]&1) frontier.push_back(node);
        }
        if (ends!=3) return false;
        for (int src:frontier) active[src]=0;
        for (size_t pos=0;pos<frontier.size();++pos) {
            int src=frontier[pos];
            if (exits[src]&2) return true;
            for (int node:adjacent[src]) if (active[node]==instance) {
                active[node]=0;
                frontier.push_back(node);
            }
        }
        return false;
    }
};
