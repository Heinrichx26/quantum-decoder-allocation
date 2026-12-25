#pragma once
#include <algorithm>
#include <vector>
#include <cmath>

class Likelihood {
    const int *offsets,*links,*colors;
    const double *single,*saving;
    std::vector<int> mate,prev;
    std::vector<double> label,link_weight;
public:
    Likelihood(int edges,const int* start,const int* neighbors,const int* side,const double* prior,const double* gains):
        offsets(start),links(neighbors),colors(side),single(prior),saving(gains),mate(edges,-2),prev(edges),label(edges),link_weight(edges) {}

    double evaluate(const std::vector<int>& selected,int* events=nullptr,int* length=nullptr) {
        double cost=0.;
        for (auto edge:selected) {
            cost+=single[edge];
            mate[edge]=-1;
        }
        for (;;) {
            int sink=-1;
            double best=1e-10;
            for (auto edge:selected) label[edge]=colors[edge]==0 && mate[edge]<0?0.:-1e100;
            for (size_t iteration=0;iteration<=selected.size();++iteration) {
                bool changed=false;
                for (auto src:selected) {
                    if (colors[src] || label[src]<-1e90) continue;
                    for (int pos=offsets[src];pos<offsets[src+1];++pos) {
                        int dst=links[pos];
                        if (mate[dst]==-2 || mate[src]==dst || saving[pos]<=0.) continue;
                        double proposed=label[src]+saving[pos];
                        if (proposed<=label[dst]+1e-11) continue;
                        label[dst]=proposed;
                        prev[dst]=src;
                        if (mate[dst]<0) {
                            if (proposed>best) {
                                sink=dst;
                                best=proposed;
                            }
                        } else {
                            label[mate[dst]]=proposed-link_weight[dst];
                            changed=true;
                        }
                    }
                }
                if (!changed) break;
                if (iteration==selected.size()) throw std::runtime_error("positive cycle");
            }
            if (sink<0) break;
            cost-=best;
            while (sink>=0) {
                int src=prev[sink],next=mate[src];
                mate[src]=sink;
                mate[sink]=src;
                link_weight[sink]=label[sink]-label[src];
                sink=next;
            }
        }
        if (events) {
            *length=0;
            for (auto edge:selected) {
                if (mate[edge]<0) events[(*length)++]=edge;
                else if (!colors[edge]) {
                    int index=offsets[edge];
                    while (index<offsets[edge+1] && links[index]!=mate[edge]) ++index;
                    if (index==offsets[edge+1]) throw std::runtime_error("pair missing");
                    events[(*length)++]=-index-1;
                }
            }
        }
        for (auto edge:selected) mate[edge]=-2;
        return cost;
    }
};
