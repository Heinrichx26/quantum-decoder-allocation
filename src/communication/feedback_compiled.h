#pragma once
#include "feedback_response.h"
#include "feedback_cluster.h"
#include <memory>

struct CompiledModel {
    ResponseTable response;
    std::unique_ptr<FaultIndex> connected,individual;
    CompiledModel(const WalkModel& model,int count,int faults,const int* starts,const int* rows,const uint8_t* obs,const double* costs)
            :response(model) {
        if (count<=80) {
            connected=std::make_unique<FaultIndex>(count,faults,starts,rows,obs,costs);
            individual=std::make_unique<FaultIndex>(count,faults,starts,rows,obs,costs,1);
        }
    }
};

struct CompiledDecoder {
    CoverSum cover;
    template<class Publish,class Pending,class Time>
    void run(Block& core,WeightedDecoder& engine,const CompiledModel& lookup,const WalkModel& model,const AuxiliaryModel& side,
             const uint8_t* record,int mode,int budget,double* row,Publish publish,Pending pending,Time left) {
        int initial=-1;
        double initial_quality=0.;
        auto capture=[&](int bit,int depth) {
            if (depth==0) {initial=bit;initial_quality=engine.logical.confidence();}
            publish(bit,depth);
        };
        engine.run(core,model,side,record,50,budget,row,capture,[](int){return false;},left);
        auto& table=core.primary.table;
        const auto& active=table.active[0];
        const auto& other=table.active[1];
        bool calibrated=mode>=68;
        if (row[4]==7 || left()<=0. || (!calibrated && pending(-1,-1))) return;
        auto stage_group=[&]() {
            int bucket=(core.observed>=12)+(core.observed>=18)+(core.observed>=24);
            return 4+2*bucket+(core.primary.plain_bit!=core.primary.answer);
        };
        int bucket=(core.observed>=12)+(core.observed>=18)+(core.observed>=24);
        auto evidence_bucket=[&]() {
            double quality=engine.logical.confidence();
            return (quality>=.9)+(quality>=.99)+(quality>=.9999);
        };
        int first_bucket=mode>=74?(initial_quality>=.9)+(initial_quality>=.99)+(initial_quality>=.9999):bucket;
        if (calibrated && pending(0,first_bucket)) return;
        if (mode==67 && pending(0,bucket)) return;
        if (mode==66 && pending(0,stage_group())) return;
        if ((mode==62 || mode==64 || mode==66 || calibrated) && lookup.connected) {
            const auto& graph=mode==64?lookup.individual:lookup.connected;
            int bit=cover.evaluate(*graph,core.events.data(),core.observed,256,0.);
            row[8]+=cover.visited;
            if (bit>=0 && std::abs(cover.value.center)>cover.value.radius+1.e-10) {
                row[4]=8;
                publish(bit,1);
                return;
            }
            if (left()<=0. || (!calibrated && pending(-1,-1))) return;
            if (mode==66 && pending(0,stage_group())) return;
        }
        if (active.empty()) return;
        auto& logical=engine.logical;
        auto& posterior=engine.posterior;
        bool short_budget=budget<=11;
        posterior.infer(engine.auxiliary,side,other,short_budget?96:192,short_budget?.005:.003);
        if (left()<=0. || (mode==66 && pending(0,stage_group()))) return;
        posterior.project(engine.auxiliary,side,.02,true);
        if (mode==66 && pending(0,stage_group())) return;
        if (mode==63) logical.condition(model,posterior.selected,posterior.probability.data());
        else lookup.response.condition(logical,posterior,mode==65?8:(short_budget?16:32));
        if (left()<=0.) return;
        int answer=logical.evaluate(short_budget?160:384,short_budget?.002:.001);
        publish(answer,1);
        row[8]+=logical.visited;
        row[4]=logical.stable()?1:2;
        row[15]=logical.confidence();
        int update_bucket=mode>=74?evidence_bucket():bucket;
        if (calibrated && pending(0,4+2*update_bucket+(answer!=initial))) return;
        if (mode==67 && pending(0,4+2*bucket+(answer!=initial))) return;
        if (short_budget || mode==60 || left()<2. || (!calibrated && pending(-1,-1))) return;
        if (row[15]<.65 && left()>=30.) {
            logical.start(model,active);
            logical.condition(model,posterior.selected,posterior.probability.data());
        } else if (logical.stable()) return;
        int final_bit=logical.evaluate(budget>=33?768:512,.0001);
        row[8]+=logical.visited;
        row[4]=logical.stable()?3:4;
        publish(logical.result.center==0.?answer:final_bit,2);
    }
};
