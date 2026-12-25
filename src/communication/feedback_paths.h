#pragma once
#include "feedback_response.h"
#include <tuple>

inline WalkModel marginal_walks(int detectors,int edges,const int* const* params,const int* colors) {
    std::vector<int> costs(edges);
    for (int edge=0;edge<edges;++edge) {
        double residual=1.;
        for (int index=params[5][edge];index<params[5][edge+1];++index)
            residual-=std::exp(-params[7][index]*1.e-5);
        costs[edge]=params[3][edge]+int(std::lround(1.e5*std::log(std::max(.05,residual))));
    }
    const int* inputs[]={params[0],params[1],params[2],costs.data(),params[4],params[5],params[6],params[7]};
    return WalkModel(detectors,edges,inputs,colors,0.,.85);
}

struct PathPairs {
    struct Link {int owner,endpoint,next; double weight;};
    std::vector<int> first;
    std::vector<Link> links;
    int add(RankedSum& logical,const WalkModel& model,const Marginals& posterior,double minimum,double factor) {
        first.assign(model.count,-1);
        links.clear();
        int terms=0;
        for (int edge:posterior.selected) {
            double probability=posterior.probability[edge];
            if (probability<minimum) continue;
            for (const auto& move:model.links[edge]) {
                double weight=probability*move.weight;
                auto extend=[&](int vertex,int endpoint) {
                    if (vertex>=model.count) return;
                    for (int index=first[vertex];index>=0;index=links[index].next) {
                        const auto& other=links[index];
                        if (other.owner==edge || other.endpoint==endpoint) continue;
                        if (endpoint>=model.count && other.endpoint>=model.count) continue;
                        logical.change(model,endpoint,other.endpoint,factor*weight*other.weight);
                        ++terms;
                    }
                    links.push_back({edge,endpoint,first[vertex],weight});
                    first[vertex]=int(links.size())-1;
                };
                extend(move.left,move.right);
                extend(move.right,move.left);
            }
        }
        return terms;
    }
};

struct PathIndex {
    struct Exit {int left,right; double weight;};
    struct Join {int first,second,left,right; double weight;};
    int edges;
    std::vector<int> offsets;
    std::vector<Exit> exits;
    explicit PathIndex(const WalkModel& model):edges(int(model.links.size())),offsets(edges*edges+1) {
        std::vector<std::vector<PathPairs::Link>> incident(model.count);
        std::vector<Join> products;
        for (int owner=0;owner<edges;++owner) {
            for (const auto& move:model.links[owner]) {
                auto extend=[&](int vertex,int endpoint) {
                    if (vertex>=model.count) return;
                    for (const auto& other:incident[vertex]) {
                        if (owner==other.owner || endpoint==other.endpoint) continue;
                        if (endpoint>=model.count && other.endpoint>=model.count) continue;
                        products.push_back({owner,other.owner,std::min(other.endpoint,endpoint),
                                            std::max(other.endpoint,endpoint),other.weight*move.weight});
                    }
                    incident[vertex].push_back({owner,endpoint,-1,move.weight});
                };
                extend(move.left,move.right);
                extend(move.right,move.left);
            }
        }
        auto key=[](const Join& entry){return std::tie(entry.first,entry.second,entry.left,entry.right);};
        std::sort(products.begin(),products.end(),[&](const Join& left,const Join& right){return key(left)<key(right);});
        int previous=-1;
        for (const auto& product:products) {
            int pair=edges*product.first+product.second;
            if (pair==previous && exits.back().left==product.left && exits.back().right==product.right)
                exits.back().weight+=product.weight;
            else {
                exits.push_back({product.left,product.right,product.weight});
                ++offsets[pair+1];
            }
            previous=pair;
        }
        for (size_t index=1;index<offsets.size();++index) offsets[index]+=offsets[index-1];
    }
    size_t bytes() const {return offsets.capacity()*sizeof(int)+exits.capacity()*sizeof(Exit);}
    int add(RankedSum& logical,const WalkModel& model,const Marginals& posterior,double minimum,double factor,
            std::vector<int>& selected) const {
        selected.clear();
        for (int edge:posterior.selected) if (posterior.probability[edge]>=minimum) selected.push_back(edge);
        int terms=0;
        for (size_t pos=1;pos<selected.size();++pos) {
            int owner=selected[pos];
            for (size_t earlier=0;earlier<pos;++earlier) {
                int other=selected[earlier];
                int pair=edges*std::max(owner,other)+std::min(owner,other);
                int begin=offsets[pair],end=offsets[pair+1];
                if (begin==end) continue;
                double coefficient=factor*posterior.probability[owner]*posterior.probability[other];
                for (int index=begin;index<end;++index) {
                    const auto& term=exits[index];
                    logical.change(model,term.left,term.right,coefficient*term.weight);
                }
                terms+=end-begin;
            }
        }
        return terms;
    }
};
