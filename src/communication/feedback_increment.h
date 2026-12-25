#pragma once
#include "feedback_paths.h"

struct IncrementModel {
    WalkModel marginal;
    PathIndex index;
    IncrementModel(const WalkModel& model,int detectors,int edges,const int* const* params,const int* colors)
        :marginal(marginal_walks(detectors,edges,params,colors)),index(model) {}
};

struct IncrementDecoder {
    std::vector<int> selected;
    PathPairs enumeration;
    template<class Publish,class Pending,class Time>
    void run(Block& core,WeightedDecoder& engine,const CompiledModel& lookup,const IncrementModel& prepared,
             const WalkModel& model,const AuxiliaryModel& auxiliary,const uint8_t* record,int mode,int budget,
             double* row,Publish publish,Pending pending,Time left) {
        bool marginal=mode!=84;
        bool folded=mode==82;
        const auto& initial=marginal?prepared.marginal:model;
        engine.run(core,initial,auxiliary,record,50,budget,row,publish,[](int){return false;},left);
        const auto& table=core.primary.table;
        const auto& active=table.active[0];
        const auto& other=table.active[1];
        if (row[4]==7 || left()<=0. || pending(0,-1) || active.empty()) return;
        auto& logical=engine.logical;
        auto& posterior=engine.posterior;
        bool short_budget=budget<=11;
        posterior.infer(engine.auxiliary,auxiliary,other,short_budget?96:192,short_budget?.005:.003);
        if (left()<=0.) return;
        posterior.project(engine.auxiliary,auxiliary,.02,true);
        if (marginal) logical.start(model,active);
        lookup.response.condition(logical,posterior,short_budget?16:32);
        if (left()<=0.) return;
        auto extend=[&]() {
            if (mode==83) return enumeration.add(logical,model,posterior,.15,.5);
            return prepared.index.add(logical,model,posterior,.15,.5,selected);
        };
        if (folded) row[3]=extend();
        int answer=logical.evaluate(short_budget?160:384,short_budget?.002:.001,1,folded?1.e-12:0.);
        publish(answer,1);
        row[8]+=logical.visited;
        row[4]=logical.stable()?1:2;
        row[15]=logical.confidence();
        if (folded || mode==80 || left()<2. || pending(0,-1)) return;
        if (mode!=85) row[3]=extend();
        if (left()<=0.) return;
        int refined=logical.evaluate(budget>=33?768:512,.0001,1,1.e-12);
        publish(logical.result.center==0.?answer:refined,2);
        row[8]+=logical.visited;
        row[4]=logical.stable()?3:4;
    }
};
