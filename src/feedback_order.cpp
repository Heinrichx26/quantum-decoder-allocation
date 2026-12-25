#include "windows.cpp"
#include "feedback_weighted.h"

struct BranchAudit {
    RankedSum solver;
    WeightedDecoder service;
    void examine(Block& core, const WalkModel& model, const AuxiliaryModel& side, const uint8_t* record, double* output) {
        double row[16]={};
        auto publish=[&](int bit,int level){std::fill(output+level,output+3,bit);};
        service.run(core,model,side,record,57,63,row,publish,[](int){return false;},[](){return 63.;});
        auto& table=core.primary.table;
        const auto& active=table.active[0];
        output[3]=active.size();
        output[4]=table.active[1].size();
        output[5]=row[4];
        output[6]=row[15];
        if (row[4]==7) {
            output[7]=output[8]=output[9]=output[0];
            std::fill(output+10,output+15,0.);
            return;
        }
        int limit=active.size()<14 ? 96 : 160;
        double cutoff=active.size()<14 ? .005 : .002;
        solver.start(model,active);
        int ranked=solver.evaluate(limit,cutoff);
        if (ranked!=output[0]) throw std::logic_error("different first decision");
        output[10]=solver.visited;
        output[11]=solver.stable();
        output[12]=solver.confidence();
        for (int kind=0;kind<3;++kind) {
            for (int pos=0;pos<solver.size;++pos) {
                int pivot=pos;
                double best=kind==1 ? solver.mass[pos]*solver.mass[pos] : solver.mass[pos];
                for (auto rest=solver.keep[pos];rest && kind;rest&=rest-1) {
                    int dest=std::countr_zero(rest);
                    double value=solver.pair[pos][dest];
                    if (kind==2) value/=std::max(1.e-30,solver.mass[dest]);
                    if (value>best) {pivot=dest;best=value;}
                }
                solver.best[pos]=pivot;
            }
            ++solver.generation;
            solver.visited=0;
            auto result=solver.visit((uint64_t(1)<<solver.size)-1);
            output[7+kind]=result.center<0.;
            if (kind==0) output[13]=solver.visited;
            if (solver.visited>limit) throw std::logic_error("visit cap");
            if (solver.stable() && std::abs(result.center)>result.radius+1.e-10 && output[7+kind]!=ranked)
                throw std::logic_error("conflicting intervals");
        }
        output[14]=limit;
    }
};

extern "C" __declspec(dllexport) int inspect_order(int detectors,int edges,int faults,int jobs,int stride,const int* offsets,
    const int* rows,const unsigned char* obs,const double* weights,const int* project,const int* colors,const double* prior,
    const double* saving,const int* const* models,const uint8_t* records,double* result) {
    try {
        Block core(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models,true);
        core.primary.table.prepare_dual();
        WalkModel primary(detectors,edges,models+8,colors,0.,.85);
        AuxiliaryModel side(detectors,edges,models+8,colors);
        BranchAudit audit;
        for (int index=0;index<jobs;++index) audit.examine(core,primary,side,records+index*stride,result+15*index);
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
    return 0;
}
