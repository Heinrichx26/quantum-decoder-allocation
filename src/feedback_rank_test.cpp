#include "windows.cpp"
#include "feedback_dual.h"

extern "C" __declspec(dllexport) int rank_audit(int size,int limit,double cutoff,const double* matrix,double* output) {
    if (size<0 || size>RankedSum::width) return 1;
    RankedSum solver;
    solver.size=size;
    for (int pos=0;pos<size;++pos) {
        const double* row=matrix+pos*(size+2);
        for (int dest=pos+1;dest<size;++dest) solver.pair[pos][dest]=row[dest];
        solver.single[pos]=row[size]-row[size+1];
        solver.mass[pos]=row[size]+row[size+1];
    }
    solver.evaluate(limit,cutoff);
    output[0]=solver.result.center;
    output[1]=solver.result.radius;
    output[2]=solver.confidence();
    output[3]=solver.stable();
    std::copy_n(solver.scale,size,output+4);
    std::copy_n(solver.dual,size,output+4+size);
    return 0;
}

extern "C" __declspec(dllexport) int screen(int detectors,int edges,int faults,int jobs,int stride,
    const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* project,
    const int* colors,const double* prior,const double* saving,const int* const* models,const uint8_t* records,
    double mix,double gain,int variants,const double* config,double* results) {
    try {
        Block core(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models,true);
        WalkModel model(detectors,edges,models+8,colors,mix,gain);
        RankedSum solver;
        auto& pass=core.primary;
        auto& table=pass.table;
        for (int job=0;job<jobs;++job) {
            auto start=Clock::now();
            core.read(records+job*stride);
            table.reset(core.events.data(),core.events.data()+core.observed);
            auto& active=table.active[0];
            if (active.size()>RankedSum::width) return 2;
            solver.start(model,active);
            double initial=micros(start);
            for (int stage=0;stage<2;++stage) {
                if (stage) {
                    start=Clock::now();
                    table.select(1);
                    if (table.overflow) {
                        const auto& nodes=table.active[1];
                        pass.extract(pass.engine.first,nodes.data(),nodes.data()+nodes.size(),table.edges,true);
                    }
                    solver.condition(model,table.edges);
                    initial=micros(start);
                }
                for (int trial=0;trial<variants;++trial) {
                    auto params=config+trial*3;
                    auto output=results+(((job*2)+stage)*variants+trial)*6;
                    start=Clock::now();
                    output[0]=solver.evaluate(int(params[0]),params[1],int(params[2]));
                    output[1]=micros(start)+initial;
                    output[2]=solver.visited;
                    output[3]=solver.stable();
                    output[4]=solver.confidence();
                    output[5]=solver.size;
                }
            }
        }
    } catch (...) {return 1;}
    return 0;
}
