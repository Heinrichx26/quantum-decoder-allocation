#pragma once
#include "feedback_post.h"
#include "feedback_refinement.h"
#include "feedback_reduce.h"

struct WeightedDecoder {
    RankedSum logical, auxiliary;
    Marginals posterior;
    PairReduction reduction;
    Refinement reference{0};

    template<class Publish, class Pending, class Time>
    void run(Block& core,const WalkModel& model,const AuxiliaryModel& side,
             const uint8_t* record,int mode,int budget,double* row,Publish publish,Pending pending,Time left) {
        core.read(record);
        auto& pass=core.primary;
        auto& table=pass.table;
        table.reset(core.events.data(),core.events.data()+core.observed);
        const auto& active=table.active[0];
        const auto& other=table.active[1];
        if (active.size()>RankedSum::width || other.size()>RankedSum::width) {
            publish(pass.extract(pass.engine.first,active.data(),active.data()+active.size(),pass.scratch,true),0);
            row[4]=7;
            return;
        }
        bool long_budget=budget>=33;
        bool short_budget=budget<=11;
        bool large=active.size()>=14;
        logical.start(model,active);
        int answer=logical.evaluate(large?160:96,large?.002:.005);
        row[8]=logical.visited;
        publish(answer,0);
        if (active.empty() || left()<=0. || mode==50) return;
        bool managed=mode>=56;
        if (managed && pending(0)) return;
        double floor=long_budget?.02:(short_budget?.16:.10);
        if (managed && (active.size()>=12 || other.size()>=12)) floor=.16;
        if (mode==51) {
            table.select(1);
            if (table.overflow) pass.extract(pass.engine.first,other.data(),other.data()+other.size(),table.edges,true);
            logical.condition(model,table.edges);
        } else {
            posterior.infer(auxiliary,side,other,short_budget?96:192,short_budget?.005:.003);
            if (left()<=0.) return;
            if (mode==53) floor=.02;
            if (mode==54) floor=.16;
            posterior.project(auxiliary,side,floor,mode!=55);
            logical.condition(model,posterior.selected,posterior.probability.data());
        }
        if (left()<=0.) return;
        int answer_limit=short_budget?160:384;
        answer=logical.evaluate(answer_limit,short_budget?.002:.001);
        publish(answer,1);
        row[8]+=logical.visited;
        row[4]=logical.stable()?1:2;
        row[15]=logical.confidence();
        if (!managed || short_budget || left()<2. || pending(0)) return;
        if (mode==57 && row[15]<.65 && left()>=30.) {
            table.select(1);
            if (table.overflow) pass.extract(pass.engine.first,other.data(),other.data()+other.size(),table.edges,true);
            publish(reference.correct(core,true,answer,row),2);
            return;
        }
        if (logical.stable()) return;
        int final_bit=logical.evaluate(long_budget?768:512,.0001);
        row[8]+=logical.visited;
        row[4]=logical.stable()?3:4;
        row[15]=logical.confidence();
        publish(logical.result.center==0.?answer:final_bit,2);
    }
    template<class Publish,class Time>
    void reduced(Block& core,const WalkModel& model,const uint8_t* record,double* row,Publish publish,Time left) {
        core.read(record);
        auto& table=core.primary.table;
        table.reset(core.events.data(),core.events.data()+core.observed);
        const auto& active=table.active[0];
        const auto& nodes=reduction.select(model,active,1.);
        auto& solver=reference.solver;
        if (nodes.size()>WalkDecoder::maximum) {
            publish(core.primary.extract(core.primary.engine.first,active.data(),active.data()+active.size(),core.primary.scratch,true),0);
            row[4]=7;
            return;
        }
        int bit=solver.compute(model,nodes,table.edges,64,.5)<0.;
        publish(bit,0);
        if (nodes.empty() || left()<=0.) return;
        table.select(1);
        if (table.overflow) {
            const auto& side=table.active[1];
            core.primary.extract(core.primary.engine.first,side.data(),side.data()+side.size(),table.edges,true);
        }
        if (left()<=0.) return;
        double score=solver.compute(model,nodes,table.edges,192,.3);
        if (!std::isnan(score)) bit=score<0.;
        publish(bit,1);
        if (solver.resolved() || left()<2.) return;
        double retry=solver.resume(1024,.03);
        publish(std::isnan(retry)?bit:int(retry<0.),2);
    }
};
