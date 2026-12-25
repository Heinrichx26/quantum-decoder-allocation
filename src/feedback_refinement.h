#pragma once
#include "feedback_walk.h"

struct Refinement {
    WalkDecoder solver;
    explicit Refinement(int) {}
    int correct(Block& core, bool expand, int previous, double* row) {
        auto& pass=core.primary;
        auto& table=pass.table;
        table.overflow=false;
        pass.plain_bit=table.select(0);
        const auto& nodes=table.active[0];
        if (table.overflow) {
            pass.plain_bit=pass.extract(pass.engine.first,nodes.data(),nodes.data()+nodes.size(),pass.scratch,true);
            table.edges.insert(table.edges.end(),pass.scratch.begin(),pass.scratch.end());
        }
        pass.condition();
        pass.answer=pass.extract(pass.engine.second,nodes.data(),nodes.data()+nodes.size(),pass.adjusted,false);
        pass.complete();
        pass.restore();
        core.gather(2);
        row[4]=8;
        if (expand) {
            table.reset(core.events.data(),core.events.data()+core.observed);
            table.sectors();
            if (!table.overflow) {
                for (const auto* support:{&table.edges,&table.opposite})
                    for (int edge:*support) core.indices.push_back(core.mapping[edge]);
                row[4]=9;
            }
        }
        double ratio=core.compact.evaluate(core.region,core.indices,pass.adjusted);
        if (std::isnan(ratio)) {
            row[4]=10;
            return previous;
        }
        return pass.answer^(ratio<0.);
    }
    template<class Publish,class Time>
    void run(Block& core,const WalkModel& model,const uint8_t* record,int mode,int budget,double* row,
             Publish publish,Time time_left) {
        core.read(record);
        auto& table=core.primary.table;
        table.reset(core.events.data(),core.events.data()+core.observed);
        const auto& nodes=table.active[0];
        row[3]=0;
        row[4]=0;
        if (nodes.size()>WalkDecoder::maximum) {
            int bit=core.primary.extract(core.primary.engine.first,nodes.data(),nodes.data()+nodes.size(),core.primary.scratch,true);
            publish(bit,0);
            row[4]=7;
            return;
        }
        double score=solver.compute(model,nodes,table.edges,64,0.5);
        int first=score<0.;
        publish(first,0);
        row[8]=solver.visits;
        if (mode==30 || nodes.empty() || time_left()<=0.) return;
        table.select(1);
        if (table.overflow) {
            const auto& active=table.active[1];
            core.primary.extract(core.primary.engine.first,active.data(),active.data()+active.size(),table.edges,true);
            row[3]=1;
        }
        double spare=time_left();
        if (spare<=0.) return;
        int bound=mode==31?1024:192;
        score=solver.compute(model,nodes,table.edges,bound,mode==31 ? 0.03 : 0.3);
        int answer=std::isnan(score)?first:int(score<0.);
        publish(answer,1);
        row[8]+=solver.visits;
        bool decided=solver.resolved();
        row[4]=decided?1:2;
        row[15]=solver.confidence();
        if (mode>=35 && row[15]<0.6 && time_left()>=35.) {
            publish(correct(core,mode==36,answer,row),2);
            return;
        }
        if (mode==31 || mode==32 || (mode!=34 && decided)) return;
        if (time_left()<2.) return;
        double updated=solver.resume(1024,0.03);
        row[8]+=solver.visits;
        row[4]=solver.resolved()?3:4;
        publish(std::isnan(updated)?answer:int(updated<0.),2);
    }
};
