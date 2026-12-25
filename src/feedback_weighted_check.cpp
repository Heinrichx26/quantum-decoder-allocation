#include "feedback_post.h"

struct Completion {
    RankedSum auxiliary, logical;
    Marginals posterior;
    std::vector<double> low, high;
    std::vector<int> selected;
    double residual_mass(int root) {
        std::vector<double> lost(root+1);
        for (int index=1;index<=root;++index) {
            const auto& state=posterior.states[index];
            int pos=std::countr_zero(state.mask);
            uint64_t rest=state.mask&(state.mask-1);
            bool singleton=true;
            double radius=0.;
            for (int item=state.begin;item<state.end;++item) {
                auto& branch=posterior.schedule[item];
                int dest=branch.partner;
                double factor=branch.weight*auxiliary.scale[pos];
                if (dest==pos) singleton=false;
                else {
                    rest^=uint64_t(1)<<dest;
                    factor*=auxiliary.scale[dest];
                }
                radius+=factor*lost[branch.child];
            }
            if (singleton) radius+=auxiliary.mass[pos]*auxiliary.scale[pos];
            for (;rest;rest&=rest-1) {
                int dest=std::countr_zero(rest);
                radius+=auxiliary.pair[pos][dest]*auxiliary.scale[pos]*auxiliary.scale[dest];
            }
            lost[index]=radius;
        }
        double mass=posterior.states[root].value;
        for (int pos=0;pos<auxiliary.size;++pos) mass*=auxiliary.scale[pos];
        return lost[root]/(mass+lost[root]);
    }
    static double boost(double amount,double residual,double floor) {
        if (amount<floor) return 0.;
        amount=std::min(1.,amount);
        return amount*residual/(1.-amount+amount*residual);
    }
    void bracket(const AuxiliaryModel& side,double error,double floor) {
        low.assign(side.residual.size(),0.);
        high.assign(low.size(),0.);
        selected.clear();
        for (int pos=0;pos<auxiliary.size;++pos) {
            for (int dest=pos;dest<auxiliary.size;++dest) {
                double amount=posterior.marginal[pos][dest];
                double minimum=amount*(1.-error), maximum=minimum+error;
                if (maximum<.01) continue;
                const auto& route=side.at(auxiliary.node[pos],dest==pos?side.count:auxiliary.node[dest]);
                for (int item=route.start;item<route.stop;++item) {
                    const auto& part=side.parts[item];
                    if (minimum>=.01) low[part.edge]+=minimum*part.fraction;
                    high[part.edge]+=maximum*part.fraction;
                }
            }
        }
        for (int edge=0;edge<int(low.size());++edge) {
            low[edge]=boost(low[edge],side.residual[edge],floor);
            high[edge]=boost(high[edge],side.residual[edge],floor);
            if (high[edge]>0.) selected.push_back(edge);
        }
    }
    double partition(uint64_t mask,std::vector<double>& memo) {
        if (!mask) return 1.;
        if (std::isfinite(memo[mask])) return memo[mask];
        int pos=std::countr_zero(mask);
        uint64_t rest=mask&(mask-1);
        double result=logical.mass[pos]*partition(rest,memo);
        for (uint64_t tail=rest;tail;tail&=tail-1) {
            int dest=std::countr_zero(tail);
            result+=logical.pair[pos][dest]*partition(rest^(uint64_t(1)<<dest),memo);
        }
        return memo[mask]=result;
    }
    double total(const WalkModel& model,const std::vector<int>& active,const std::vector<double>& weights) {
        logical.start(model,active);
        logical.condition(model,selected,weights.data());
        std::vector<double> memo(1<<active.size(),NAN);
        return partition(memo.size()-1,memo);
    }
    void check(const WalkModel& model,const AuxiliaryModel& side,const std::vector<int>& active,
               const std::vector<int>& other,double* result) {
        posterior.infer(auxiliary,side,other,96,.005);
        double error=residual_mass(int(posterior.states.size())-1);
        bracket(side,error,.16);
        double low_mass=total(model,active,low);
        double high_mass=total(model,active,high);
        posterior.project(auxiliary,side,.16,true);
        logical.start(model,active);
        logical.condition(model,posterior.selected,posterior.probability.data());
        int bit=logical.evaluate(160,.002);
        double scale=1.;
        for (int pos=0;pos<logical.size;++pos) scale*=logical.scale[pos];
        double radius=logical.result.radius+scale*std::max(0.,high_mass-low_mass);
        bool stable=std::abs(logical.result.center)>radius+1.e-10;
        double center=logical.result.center;
        bool fixed=logical.stable();
        auto scaled=posterior.states.back().value;
        posterior.infer(auxiliary,side,other,1024,0.);
        double loss=1.-scaled/posterior.states.back().value;
        if (loss>error+1.e-12 || residual_mass(int(posterior.states.size())-1)>0.) throw std::logic_error("lost mass");
        posterior.project(auxiliary,side,.16,true);
        for (int edge:posterior.selected) {
            double value=posterior.probability[edge];
            if (low[edge]>value+1.e-12 || high[edge]<value-1.e-12) throw std::logic_error("mark interval");
        }
        logical.start(model,active);
        logical.condition(model,posterior.selected,posterior.probability.data());
        std::vector<double> memo(1<<active.size(),NAN);
        for (int pos=0;pos<logical.size;++pos) logical.mass[pos]=logical.single[pos];
        double exact=partition(memo.size()-1,memo);
        if (std::abs(scale*exact-center)>radius+1.e-10 || (stable && bit!=int(exact<0.))) throw std::logic_error("sign check");
        result[0]=error;
        result[1]=std::max(0.,loss);
        result[2]=fixed;
        result[3]=stable;
        result[4]=bit!=int(exact<0.);
        result[5]=active.size();
        result[6]=other.size();
    }
};

extern "C" __declspec(dllexport) int verify(int detectors,int edges,int jobs,int stride,const int* colors,
                                          const int* const* models,const uint8_t* raw,double* output) {
    try {
        WalkModel model(detectors,edges,models,colors,0.,.85);
        AuxiliaryModel side(detectors,edges,models,colors);
        Completion audit;
        for (int job=0;job<jobs;++job) {
            std::vector<int> active,other;
            for (int vertex=0;vertex<detectors;++vertex) {
                if ((raw[job*stride+vertex/8]>>(vertex%8))&1) (model.ids[vertex]<0?other:active).push_back(vertex);
            }
            if (active.empty() || other.empty() || std::max(active.size(),other.size())>10) continue;
            audit.check(model,side,active,other,output+7*job);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
    return 0;
}
