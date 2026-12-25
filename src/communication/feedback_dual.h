#pragma once
#include "feedback_walk.h"

struct RankedSum {
    static constexpr int width=48;
    static constexpr unsigned bins=4096;
    using Mask=uint64_t;
    struct Value {double center, radius, mass;};
    struct Entry {Mask key; Value answer; unsigned stamp;};
    struct Arc {int endpoint, owner, next; double weight;};
    std::vector<Entry> cache;
    std::vector<Arc> chain;
    std::vector<int> first;
    int node[width], size=0, visited=0, limit=0;
    unsigned generation=0;
    double pair[width][width], single[width], mass[width];
    double dual[width], scale[width], omitted[width];
    Mask keep[width];
    int best[width];
    Value result{};
    RankedSum():cache(bins) {}
    void start(const WalkModel& model,const std::vector<int>& active) {
        size=int(active.size());
        if (size>width) throw std::invalid_argument("too many active events");
        for (int pos=0;pos<size;++pos) node[pos]=model.ids[active[pos]];
        for (int pos=0;pos<size;++pos) {
            const double* row=model.kernel.data()+node[pos]*(model.count+2);
            single[pos]=row[model.count]-row[model.count+1];
            mass[pos]=row[model.count]+row[model.count+1];
            for (int dest=pos+1;dest<size;++dest) pair[pos][dest]=row[node[dest]];
        }
    }
    void change(const WalkModel& model,int src,int dst,double weight) {
        int stride=model.count+2;
        const double* left=model.kernel.data()+src*stride;
        const double* right=model.kernel.data()+dst*stride;
        double positive[width], negative[width];
        for (int pos=0;pos<size;++pos) {
            positive[pos]=left[node[pos]];
            negative[pos]=right[node[pos]];
        }
        for (int pos=0;pos<size;++pos) {
            double forward=positive[pos]*weight, backward=negative[pos]*weight;
            for (int dest=pos+1;dest<size;++dest) pair[pos][dest]+=forward*negative[dest]+backward*positive[dest];
            double even=forward*right[model.count]+backward*left[model.count];
            double odd=forward*right[model.count+1]+backward*left[model.count+1];
            single[pos]+=even-odd;
            mass[pos]+=even+odd;
        }
    }
    void condition(const WalkModel& model,const std::vector<int>& auxiliary,const double* posterior=nullptr) {
        if (model.second) {
            chain.clear();
            first.assign(model.count,-1);
        }
        for (int edge:auxiliary) for (const auto& move:model.links[edge]) {
            double weight=move.weight*(posterior?posterior[edge]:1.);
            change(model,move.left,move.right,weight);
            if (!model.second) continue;
            auto add=[&](int vertex,int end) {
                if (vertex>=model.count) return;
                for (int pos=first[vertex];pos>=0;pos=chain[pos].next) {
                    const auto& other=chain[pos];
                    if (other.owner!=edge && other.endpoint!=end)
                        change(model,end,other.endpoint,other.weight*weight*model.second);
                }
                chain.push_back({end,edge,first[vertex],weight});
                first[vertex]=int(chain.size())-1;
            };
            add(move.left,move.right);
            add(move.right,move.left);
        }
    }
    void balance(int sweeps) {
        double maximum[width]={};
        for (int pos=0;pos<size;++pos) {
            double largest=maximum[pos];
            for (int dest=pos+1;dest<size;++dest) {
                double edge=pair[pos][dest];
                maximum[dest]=std::max(maximum[dest],edge);
                largest=std::max(largest,edge);
            }
            dual[pos]=1./std::max({1.e-16,mass[pos],std::sqrt(largest)});
        }
        for (int sweep=0;sweep<sweeps;++sweep) {
            for (int pos=0;pos<size;++pos) {
                double largest=std::max(1.e-16,mass[pos]);
                for (int src=0;src<pos;++src) largest=std::max(largest,pair[src][pos]*dual[src]);
                for (int dest=pos+1;dest<size;++dest) largest=std::max(largest,pair[pos][dest]*dual[dest]);
                dual[pos]=1./largest;
            }
        }
    }
    void screen(double cutoff,int sweeps,double tie=0.) {
        balance(sweeps);
        for (int pos=size-1;pos>=0;--pos) {
            auto row=pair[pos];
            double largest=mass[pos];
            double threshold=cutoff/dual[pos];
            double total=std::abs(single[pos]);
            double tail=0.;
            Mask selected=0;
            int pivot=pos;
            for (int dest=pos+1;dest<size;++dest) {
                double score=row[dest]*dual[dest];
                double factor=row[dest]*scale[dest];
                total+=factor;
                if (score>largest*(1.+tie)) {largest=score;pivot=dest;}
                if (score>=threshold) selected|=Mask(1)<<dest;
                else tail+=factor;
            }
            if (largest<threshold) pivot=pos;
            keep[pos]=selected;
            best[pos]=pivot;
            scale[pos]=1./std::max(total,1.e-16);
            omitted[pos]=tail*scale[pos];
        }
    }
    Value visit(Mask mask) {
        if (!mask) return {1.,0.,1.};
        auto& entry=cache[(mask*11400714819323198485ull)>>(64-12)];
        if (entry.stamp==generation && entry.key==mask) return entry.answer;
        if (visited>=limit) return {0.,1.,0.};
        ++visited;
        int pos=std::countr_zero(mask);
        Mask rest=mask&(mask-1), available=rest&keep[pos];
        Value answer{0.,omitted[pos],0.};
        auto include=[&](int dest) {
            const Mask bit=Mask(1)<<dest;
            available^=bit;
            double weight=pair[pos][dest]*scale[dest]*scale[pos];
            auto child=visit(rest^bit);
            answer.center+=weight*child.center;
            answer.radius+=weight*child.radius;
            answer.mass+=weight*child.mass;
        };
        if ((available>>best[pos])&1) include(best[pos]);
        auto child=visit(rest);
        answer.center+=single[pos]*scale[pos]*child.center;
        answer.radius+=std::abs(single[pos])*scale[pos]*child.radius;
        answer.mass+=mass[pos]*scale[pos]*child.mass;
        while (available) include(std::countr_zero(available));
        entry={mask,answer,generation};
        return answer;
    }
    int evaluate(int budget,double cutoff,int sweeps=1,double tie=0.) {
        if (!++generation) {
            for (auto& entry:cache) entry.stamp=0;
            ++generation;
        }
        visited=0;
        limit=budget;
        screen(cutoff,sweeps,tie);
        result=visit((Mask(1)<<size)-1);
        return result.center<0.;
    }
    bool stable() const {return std::abs(result.center)>result.radius+1.e-10;}
    double confidence() const {return result.mass>0.? std::min(1.,std::abs(result.center)/result.mass):0.;}
};
