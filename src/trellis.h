#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <chrono>

struct Span {
    std::vector<int> support;
    int logical=0;
    int color=-1;
};

inline std::vector<int> symmetric(const std::vector<int>& left,const std::vector<int>& right) {
    std::vector<int> output;
    output.reserve(left.size()+right.size());
    std::set_symmetric_difference(left.begin(),left.end(),right.begin(),right.end(),std::back_inserter(output));
    return output;
}

struct Trellis {
    const int *offsets,*rows;
    const unsigned char* obs;
    const double* weights;
    std::vector<int> pivot;
    std::vector<std::vector<int>> reduced,relations;
    std::vector<Span> generators;
    std::vector<std::vector<int>> fundamental;
    std::vector<int> parent;
    std::vector<int> first_touch,last_touch;
    std::vector<double> prefix;
    int width=0,odd=0,rank=0;
    int64_t cells=0;
    bool decision_only=false;
    bool incremental=false;
    bool timed=false;
    bool stopped=false;
    std::chrono::steady_clock::time_point cutoff;
    bool expired() {
        if (timed && std::chrono::steady_clock::now()>=cutoff) stopped=true;
        return stopped;
    }
    int64_t executed=0;
    Trellis(int detectors,const int* starts,const int* detector_ids,const unsigned char* logical,const double* nll):
        offsets(starts),rows(detector_ids),obs(logical),weights(nll),pivot(detectors,-1) {}

    int find(int index) {
        while(parent[index]!=index) {
            parent[index]=parent[parent[index]];
            index=parent[index];
        }
        return index;
    }

    void basis(const std::vector<int>& edges) {
        generators.clear();
        fundamental.clear();
        reduced.clear();
        relations.clear();
        std::vector<int> first(edges.size(),-1);
        for (int pos=0;pos<(int)edges.size();++pos) {
            if (timed && !(pos%16) && expired()) break;
            int edge=edges[pos];
            std::vector<int> syndrome(rows+offsets[edge],rows+offsets[edge+1]);
            std::vector<int> combination{pos};
            while (!syndrome.empty() && pivot[syndrome.back()]>=0) {
                int key=pivot[syndrome.back()];
                syndrome=symmetric(syndrome,reduced[key]);
                combination=symmetric(combination,relations[key]);
            }
            if (!syndrome.empty()) {
                pivot[syndrome.back()]=reduced.size();
                reduced.push_back(std::move(syndrome));
                relations.push_back(std::move(combination));
            } else {
                if (incremental) fundamental.push_back(combination);
                while (first[combination.front()]>=0) combination=symmetric(combination,generators[first[combination.front()]].support);
                first[combination.front()]=generators.size();
                int logical=0;
                for (int index:combination) logical^=obs[edges[index]];
                generators.push_back({std::move(combination),logical,-1});
            }
        }
        for (const auto& item:reduced) pivot[item.back()]=-1;
        rank=reduced.size();
    }

    void restrict_zero(int pos,const std::vector<int>& edges) {
        std::vector<int> carry;
        std::vector<int> first(edges.size(),-1);
        int tail=0;
        for (int index=0;index<(int)fundamental.size();++index) {
            auto current=std::move(fundamental[index]);
            if (std::binary_search(current.begin(),current.end(),pos)) {
                if (carry.empty()) {
                    carry=std::move(current);
                    continue;
                }
                current=symmetric(carry,current);
            }
            for (auto& coordinate:current) coordinate-=coordinate>pos;
            fundamental[tail]=current;
            while (first[current.front()]>=0) current=symmetric(current,generators[first[current.front()]].support);
            first[current.front()]=tail;
            int logical=0;
            for (int vertex:current) logical^=obs[edges[vertex]];
            generators[tail++]={std::move(current),logical,-1};
        }
        if (tail+1!=(int)generators.size()) throw std::runtime_error("inactive coordinate");
        generators.resize(tail);
        fundamental.resize(tail);
    }

    double run(const std::vector<int>& edges,const std::vector<uint8_t>& base,int64_t cap,bool profile=false,bool maximize=false,bool reuse=false) {
        width=0;
        cells=0;
        executed=0;
        odd=0;
        if (!reuse) basis(edges);
        if (expired()) return NAN;
        if ((int)edges.size()!=rank+(int)generators.size()) throw std::runtime_error("invalid rank");
        parent.resize(generators.size());
        std::vector<int> component(edges.size(),-1);
        for (int index=0;index<(int)generators.size();++index) {
            parent[index]=index;
            const auto& generator=generators[index];
            odd+=generator.logical;
            for (int pos:generator.support) {
                if (component[pos]>=0) parent[find(component[pos])]=find(index);
                component[pos]=index;
            }
        }
        if (!odd) return std::numeric_limits<double>::infinity();
        std::vector<bool> relevant(generators.size(),false);
        for (int index=0;index<(int)generators.size();++index) if (generators[index].logical) relevant[find(index)]=true;
        std::vector<int> start(edges.size(),-1),finish(edges.size(),-1);
        int final_logical=-1;
        if (profile) {
            first_touch.assign(edges.size(),-1);
            last_touch.assign(edges.size(),edges.size());
            prefix.assign(edges.size()+1,0.);
        }
        for (int index=0;index<(int)generators.size();++index) if (relevant[find(index)]) {
            const auto& support=generators[index].support;
            start[support.front()]=index;
            finish[support.back()]=index;
            if (generators[index].logical) final_logical=std::max(final_logical,support.front());
            if (profile) for (int pos:support) {
                first_touch[pos]=std::max(first_touch[pos],support.front());
                last_touch[pos]=std::min(last_touch[pos],support.back());
            }
        }
        std::vector<uint32_t> mask(edges.size(),0);
        std::vector<int> live;
        for (int pos=0;pos<(int)edges.size();++pos) {
            if (start[pos]>=0) live.push_back(start[pos]);
            width=std::max(width,(int)live.size());
            if (profile) prefix[pos+1]=prefix[pos]+std::ldexp(1.,live.size());
            if (width>23 && !profile) return NAN;
            for (int bit=0;bit<(int)live.size();++bit) {
                if (width>23) break;
                const auto& support=generators[live[bit]].support;
                if (std::binary_search(support.begin(),support.end(),pos)) mask[pos]|=1u<<bit;
            }
            if (mask[pos]) cells+=1LL<<live.size();
            if (finish[pos]>=0) {
                auto found=std::find(live.begin(),live.end(),finish[pos]);
                generators[finish[pos]].color=found-live.begin();
                live.erase(found);
            }
        }
        if (width>23 || cells>cap) return NAN;
        std::vector<double> even(1u<<width),odd_mass(1u<<width);
        even[0]=1.;
        unsigned int size=1;
        for (int pos=0;pos<(int)edges.size();++pos) {
            if (!mask[pos]) continue;
            if (timed && (!(pos%8) || size>=256) && expired()) return NAN;
            if (start[pos]>=0) {
                for (unsigned int state=0;state<size;++state) {
                    bool toggle=generators[start[pos]].logical;
                    even[state+size]=toggle?odd_mass[state]:even[state];
                    odd_mass[state+size]=toggle?even[state]:odd_mass[state];
                }
                size*=2;
            }
            int edge=edges[pos];
            executed+=size;
            double weight=std::exp(-weights[edge]);
            double scale=0.;
            for (unsigned int state=0; state<size;++state) {
                if ((std::popcount(state&mask[pos])&1)^base[edge]) {
                    even[state]*=weight;
                    odd_mass[state]*=weight;
                }
                scale=std::max({scale,even[state],odd_mass[state]});
            }
            if (finish[pos]>=0) {
                unsigned int bit=1u<<generators[finish[pos]].color;
                size/=2;
                for (unsigned int state=0;state<size;++state) {
                    unsigned int lower=(state&(bit-1))+2*(state&~(bit-1));
                    even[state]=maximize?std::max(even[lower],even[lower+bit]):even[lower]+even[lower+bit];
                    odd_mass[state]=maximize?std::max(odd_mass[lower],odd_mass[lower+bit]):odd_mass[lower]+odd_mass[lower+bit];
                }
                if (decision_only && pos>=final_logical && executed<cells) {
                    bool positive=even[0]>odd_mass[0];
                    bool agreed=true;
                    for (unsigned int state=0;state<size;++state) {
                        double margin=positive?even[state]-odd_mass[state]:odd_mass[state]-even[state];
                        if (margin<=1e-10*(even[state]+odd_mass[state])) {
                            agreed=false;
                            break;
                        }
                    }
                    if (agreed) return positive?1.:-1.;
                }
            }
            if (scale<1e-50 || scale>1e50) for (unsigned int state=0;state<size;++state) {
                even[state]/=scale;
                odd_mass[state]/=scale;
            }
        }
        if (size!=1 || even[0]<=0 || odd_mass[0]<=0) throw std::runtime_error("invalid partition");
        return std::log(even[0])-std::log(odd_mass[0]);
    }
};
