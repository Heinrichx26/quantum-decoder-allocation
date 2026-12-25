#pragma once
#include "feedback_dual.h"

struct AuxiliaryModel {
    struct Part {int edge; double fraction;};
    struct Route {double weight; int start, stop;};
    std::vector<double> residual;
    std::vector<int> ids;
    std::vector<Part> parts;
    std::vector<Route> routes;
    int count=0;
    AuxiliaryModel(int detectors,int edges,const int* const* params,const int* colors,bool marginal=true) {
        std::vector<int> reverse(edges),neutral(edges,0),cost(edges);
        residual.resize(edges);
        std::vector<int> auxiliary;
        for (int edge=0;edge<edges;++edge) {
            reverse[edge]=1-colors[edge];
            double factor=1.;
            for (int pos=params[5][edge];pos<params[5][edge+1];++pos) factor-=std::exp(-params[7][pos]*1.e-5);
            residual[edge]=std::max(.05,factor);
            cost[edge]=params[3][edge]+(marginal?std::lround(1.e5*std::log(residual[edge])):0);
            if (colors[edge]) auxiliary.push_back(edge);
        }
        const int* reordered[]={params[0],params[1],neutral.data(),cost.data(),params[4],params[5],params[6],params[7]};
        WalkModel model(detectors,edges,reordered,reverse.data(),0.,1.);
        count=model.count;
        ids=model.ids;
        routes.resize(count*(count+1));
        struct Edge {int index,src,dst; double mass;};
        std::vector<Edge> list;
        for (int edge:auxiliary) {
            int src=ids[params[0][edge]], dst=params[1][edge]<0?count:ids[params[1][edge]];
            list.push_back({edge,src,dst,std::exp(-cost[edge]*1.e-5)});
        }
        auto row=[&](int pos) {return model.kernel.data()+pos*(count+2);};
        for (int pos=0;pos<count;++pos) {
            for (int dest=pos+1;dest<=count;++dest) {
                Route path{row(pos)[dest],int(parts.size()),0};
                if (path.weight>0.) {
                    for (const auto& link:list) {
                        double mass=link.mass*(row(pos)[link.src]*row(link.dst)[dest]+row(pos)[link.dst]*row(link.src)[dest]);
                        if (mass>=.01*path.weight) parts.push_back({link.index,mass/path.weight});
                    }
                }
                path.stop=int(parts.size());
                routes[pos*(count+1)+dest]=path;
                if (dest<count) routes[dest*(count+1)+pos]=path;
            }
        }
    }
    const Route& at(int src,int dst) const {return routes[src*(count+1)+dst];}
};

struct Marginals {
    static constexpr int capacity=1024;
    using Mask=RankedSum::Mask;
    struct State {Mask mask; double value, adjoint; int begin,end;};
    struct Branch {int partner,child; double weight;};
    struct Entry {Mask mask; int address; unsigned stamp;};
    std::vector<Entry> cache;
    std::vector<double> probability;
    std::vector<int> touched,selected;
    std::vector<Branch> schedule;
    std::vector<State> states;
    double marginal[RankedSum::width][RankedSum::width];
    int cap=0, visits=0;
    unsigned generation=0;
    Marginals():cache(4096),states(capacity+1) {schedule.reserve(4*capacity);}
    int forward(const RankedSum& source,Mask mask) {
        if (!mask) return 0;
        auto& hit=cache[(mask*11400714819323198485ull)>>(64-12)];
        if (hit.stamp==generation && mask==hit.mask) return hit.address;
        if (visits>=cap) return -1;
        ++visits;
        int pos=std::countr_zero(mask);
        Mask rest=mask&(mask-1), available=rest&source.keep[pos];
        Branch local[RankedSum::width];
        int length=0;
        auto include=[&](int dest) {
            Mask chosen=dest==pos?0:Mask(1)<<dest;
            available^=chosen;
            int child=forward(source,rest^chosen);
            if (child<0) return;
            double weight=dest==pos?source.mass[pos]:source.pair[pos][dest];
            local[length++]={dest,child,weight};
        };
        if ((available>>source.best[pos])&1) include(source.best[pos]);
        include(pos);
        while (available) include(std::countr_zero(available));
        int index=int(states.size());
        int start=int(schedule.size());
        double sum=0.;
        for (int branch=0;branch<length;++branch) {
            sum+=local[branch].weight*states[local[branch].child].value;
            schedule.push_back(local[branch]);
        }
        states.push_back({mask,sum,0.,start,int(schedule.size())});
        hit={mask,index,generation};
        return index;
    }
    void infer(RankedSum& source,const AuxiliaryModel& model,const std::vector<int>& active,int budget,double cutoff) {
        source.size=int(active.size());
        if (source.size>RankedSum::width || budget>capacity || budget<RankedSum::width)
            throw std::invalid_argument("auxiliary capacity");
        for (int pos=0;pos<source.size;++pos) {
            int node=model.ids[active[pos]];
            source.node[pos]=node;
            source.single[pos]=source.mass[pos]=model.at(node,model.count).weight;
            for (int dest=pos+1;dest<source.size;++dest) source.pair[pos][dest]=model.at(node,model.ids[active[dest]]).weight;
            std::fill(marginal[pos]+pos,marginal[pos]+source.size,0.);
        }
        source.screen(cutoff,1);
        schedule.clear();
        states.resize(1);
        states[0]={0,1.,0.,0,0};
        if (!++generation) {
            for (auto& hit:cache) hit.stamp=0;
            ++generation;
        }
        visits=0;
        cap=budget;
        int root=forward(source,(Mask(1)<<source.size)-1);
        if (root<0 || !(states[root].value>0.)) throw std::runtime_error("empty posterior");
        backward(root);
    }
    void backward(int root) {
        states[root].adjoint=1./states[root].value;
        for (int index=root;index>0;--index) {
            auto& state=states[index];
            int pos=std::countr_zero(state.mask);
            for (int item=state.begin;item<state.end;++item) {
                auto& branch=schedule[item];
                auto& child=states[branch.child];
                double amount=state.adjoint*branch.weight;
                child.adjoint+=amount;
                marginal[pos][branch.partner]+=amount*child.value;
            }
        }
    }
    void project(const RankedSum& source,const AuxiliaryModel& model,double threshold,bool adjust) {
        probability.resize(model.residual.size());
        for (int edge:touched) probability[edge]=0.;
        touched.clear();
        selected.clear();
        for (int pos=0;pos<source.size;++pos) {
            for (int dest=pos;dest<source.size;++dest) {
                double amount=marginal[pos][dest];
                if (amount<.01) continue;
                auto& path=model.at(source.node[pos],pos==dest?model.count:source.node[dest]);
                for (int index=path.start;index<path.stop;++index) {
                    auto& part=model.parts[index];
                    if (probability[part.edge]==0.) touched.push_back(part.edge);
                    probability[part.edge]+=amount*part.fraction;
                }
            }
        }
        for (int edge:touched) {
            double weight=std::min(1.,probability[edge]);
            if (weight<threshold) {probability[edge]=0.;continue;}
            if (adjust) {
                double residual=model.residual[edge];
                weight*=residual/(1.-weight+weight*residual);
            }
            probability[edge]=weight;
            selected.push_back(edge);
        }
    }
};
