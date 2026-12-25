#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <bit>
#include <vector>
#include <stdexcept>
#include "path_table.h"

struct WalkModel {
    struct Move {int left, right; double weight;};
    int count;
    double second;
    std::vector<int> ids;
    std::vector<std::vector<Move>> links;
    std::vector<double> kernel;
    WalkModel(int detectors, int edges, const int* const* params, const int* colors, double mix, double gain):
            count(0), second(mix), ids(detectors,-1), links(edges) {
        const int* left=params[0];
        const int* right=params[1];
        const int* logical=params[2];
        const int* offsets=params[5];
        for (int edge=0;edge<edges;++edge) if (!colors[edge]) {
            for (int node:{left[edge],right[edge]}) if (node>=0 && ids[node]<0) ids[node]=count++;
        }
        int stride=count+2;
        kernel.assign(stride*stride,0.);
        for (int edge=0;edge<edges;++edge) {
            if (colors[edge]) {
                double factor=1.;
                for (int pos=offsets[edge];pos<offsets[edge+1];++pos) factor-=std::exp(-params[7][pos]*1.e-5);
                for (int pos=offsets[edge];pos<offsets[edge+1];++pos) {
                    int target=params[6][pos];
                    if (colors[target] || ids[left[target]]<0) throw std::invalid_argument("invalid conditional link");
                    double boost=std::exp(-params[7][pos]*1.e-5)*gain/std::max(0.05,factor);
                    links[edge].push_back({ids[left[target]],right[target]<0 ? count+logical[target] : ids[right[target]],boost});
                }
            } else {
                double weight=std::exp(-params[3][edge]*1.e-5);
                int start=ids[left[edge]], end=right[edge]<0 ? count+logical[edge] : ids[right[edge]];
                if (logical[edge]<0 || logical[edge]>1 || (end<count && logical[edge]) || kernel[start*stride+end])
                    throw std::invalid_argument("unsupported detector graph");
                kernel[start*stride+end]=weight;
                if (end<count) kernel[end*stride+start]=weight;
            }
        }
        for (int node=0;node<count;++node) {
            double mass=0.;
            for (int dest=0;dest<count;++dest) mass+=kernel[node*stride+dest];
            if (!(mass<1.)) throw std::invalid_argument("noncontractive detector graph");
        }
        for (int pivot=0;pivot<count;++pivot) {
            double* link=kernel.data()+stride*pivot;
            if (link[pivot]>=1.) throw std::runtime_error("Walk series diverges");
            double factor=1./(1.-link[pivot]);
            for (int node=0;node<count;++node) {
                if (node==pivot) continue;
                double* row=kernel.data()+stride*node;
                double scale=row[pivot]*factor;
                for (int dest=0;dest<stride;++dest) if (dest!=pivot) row[dest]+=scale*link[dest];
                row[pivot]=scale;
            }
            for (int dest=0;dest<stride;++dest) link[dest]*=factor;
            link[pivot]=factor;
        }
        kernel[count*stride+count]=kernel[(count+1)*stride+count+1]=1.;
    }
};

struct WalkDecoder {
    static constexpr int maximum=48;
    static constexpr int bins=4096;
    struct Interval {double center, radius, mass;};
    struct Entry {uint64_t mask; Interval value; unsigned stamp;};
    std::vector<Entry> cache;
    int size=0, visits=0, limit=0;
    unsigned round=0;
    int nodes[maximum];
    double value[maximum][maximum+2], scale[maximum], discarded[maximum], boundary[maximum];
    uint64_t allowed[maximum];
    struct Link {int other, owner, next; double weight;};
    std::vector<int> prior;
    std::vector<Link> links;
    Interval estimate{};
    WalkDecoder():cache(bins) {}
    Interval sum(uint64_t mask) {
        if (!mask) return {1.,0.,1.};
        auto& entry=cache[(mask*11400714819323198485ull)>>(64-12)];
        if (entry.stamp==round && entry.mask==mask) return entry.value;
        if (visits>=limit) return {0.,1.,0.};
        ++visits;
        int head=std::countr_zero(mask);
        uint64_t rest=mask&(mask-1);
        auto row=value[head];
        Interval result{0.,discarded[head]};
        auto single=sum(rest);
        result.center=row[head]*single.center;
        result.radius+=std::abs(row[head])*single.radius;
        result.mass=boundary[head]*single.mass;
        for (auto pair=rest&allowed[head];pair;pair&=pair-1) {
            int dest=std::countr_zero(pair);
            auto next=sum(rest^(uint64_t(1)<<dest));
            result.center+=row[dest]*next.center;
            result.radius+=row[dest]*next.radius;
            result.mass+=row[dest]*next.mass;
        }
        entry={mask,result,round};
        return result;
    }
    double contract(double cutoff) {
        if (!++round) {
            for (auto& entry:cache) entry.stamp=0;
            ++round;
        }
        visits=0;
        double reference[maximum];
        for (int pos=0;pos<size;++pos) reference[pos]=std::abs(value[pos][size]-value[pos][size+1]);
        for (int pos=size-1;pos>=0;--pos) {
            double* row=value[pos];
            row[pos]=row[size]-row[size+1];
            double weight=std::abs(row[pos]);
            allowed[pos]=uint64_t(1)<<pos;
            discarded[pos]=0.;
            for (int dest=pos+1;dest<size;++dest) {
                bool keep=row[dest]>=cutoff*reference[pos]*reference[dest];
                row[dest]*=scale[dest];
                weight+=row[dest];
                if (keep) allowed[pos]|=uint64_t(1)<<dest;
                else discarded[pos]+=row[dest];
            }
            scale[pos]=1./std::max(weight,1.e-16);
            boundary[pos]=(row[size]+row[size+1])*scale[pos];
            for (int dest=pos;dest<size;++dest) row[dest]*=scale[pos];
            discarded[pos]*=scale[pos];
        }
        estimate=sum((uint64_t(1)<<size)-1);
        return estimate.center==0. ? NAN : estimate.center;
    }
    double compute(const WalkModel& model, const std::vector<int>& active, const std::vector<int>& auxiliary,
                   int cap, double cutoff) {
        size=int(active.size());
        visits=0;
        limit=cap;
        estimate={0.,1.};
        if (size>maximum) return NAN;
        int stride=model.count+2;
        for (int pos=0;pos<size;++pos) nodes[pos]=model.ids[active[pos]];
        for (int pos=0;pos<size;++pos) {
            auto row=model.kernel.data()+nodes[pos]*stride;
            for (int dest=pos+1;dest<size;++dest) value[pos][dest]=row[nodes[dest]];
            value[pos][size]=row[model.count];
            value[pos][size+1]=row[model.count+1];
        }
        auto update=[&](const WalkModel::Move& move) {
            auto left=model.kernel.data()+move.left*stride;
            auto right=model.kernel.data()+move.right*stride;
            for (int pos=0;pos<size;++pos) {
                double forward=left[nodes[pos]]*move.weight;
                double backward=right[nodes[pos]]*move.weight;
                for (int dest=pos+1;dest<size;++dest) {
                    int node=nodes[dest];
                    value[pos][dest]+=forward*right[node]+backward*left[node];
                }
                value[pos][size]+=forward*right[model.count]+backward*left[model.count];
                value[pos][size+1]+=forward*right[model.count+1]+backward*left[model.count+1];
            }
        };
        if (model.second && !auxiliary.empty()) {
            links.clear();
            prior.assign(model.count,-1);
        }
        for (int edge:auxiliary) for (const auto& move:model.links[edge]) {
            update(move);
            if (!model.second) continue;
            auto append=[&](int pivot, int other) {
                if (pivot>=model.count) return;
                for (int index=prior[pivot];index>=0;index=links[index].next) {
                    auto& last=links[index];
                    if (last.owner==edge || last.other==other) continue;
                    update({other,last.other,last.weight*move.weight*model.second});
                }
                links.push_back({other,edge,prior[pivot],move.weight});
                prior[pivot]=int(links.size())-1;
            };
            append(move.left,move.right);
            append(move.right,move.left);
        }
        return contract(cutoff);
    }
    bool resolved() const {
        return std::abs(estimate.center)>estimate.radius+1.e-10;
    }
    double confidence() const {
        return estimate.mass>0. ? std::min(1.,std::abs(estimate.center)/estimate.mass) : 0.;
    }
    double resume(int cap, double cutoff) {
        for (int pos=0;pos<size;++pos) {
            for (int dest=pos+1;dest<size;++dest) value[pos][dest]/=scale[pos]*scale[dest];
        }
        limit=cap;
        return contract(cutoff);
    }
};
