#include "feedback_walk.h"
#include <chrono>

extern "C" __declspec(dllexport) int audit(int size,int limit,double cutoff,const double* matrix,double* result) {
    if (size<0 || size>WalkDecoder::maximum) return 1;
    WalkDecoder solver;
    solver.size=size;
    solver.limit=limit;
    for (int pos=0;pos<size;++pos) std::copy_n(matrix+pos*(size+2),size+2,solver.value[pos]);
    solver.contract(cutoff);
    result[0]=solver.estimate.center;
    result[1]=solver.estimate.radius;
    result[2]=solver.confidence();
    result[3]=solver.resolved();
    std::copy_n(solver.scale,size,result+4);
    return 0;
}

extern "C" __declspec(dllexport) int walk(int detectors,int edges,int jobs,int stride,int cap,
            double mix,double gain,double cutoff,const int* colors,const int* const* params,
            const uint8_t* raw,double* results) {
    try {
        using Timer=std::chrono::steady_clock;
        WalkModel model(detectors,edges,params,colors,mix,gain);
        WalkDecoder solver;
        PathTable table(detectors,edges,params,colors,16,1024);
        std::vector<int> nodes(detectors);
        for (int job=0; job<jobs; ++job) {
            auto start=Timer::now();
            int count=0;
            for (int index=0; index<stride; ++index) {
                for (unsigned word=raw[job*stride+index]; word; word&=word-1) {
                    int node=index*8+std::countr_zero(word);
                    if (node<detectors) nodes[count++]=node;
                }
            }
            table.reset(nodes.data(),nodes.data()+count);
            auto record=results+job*8;
            record[0]=solver.compute(model,table.active[0],table.edges,cap,cutoff);
            record[1]=solver.visits;
            auto mid=Timer::now();
            table.select(1);
            record[2]=table.overflow?NAN:solver.compute(model,table.active[0],table.edges,cap,cutoff);
            record[3]=solver.visits;
            auto end=Timer::now();
            record[4]=std::chrono::duration<double,std::micro>(mid-start).count();
            record[5]=std::chrono::duration<double,std::micro>(end-mid).count();
            record[6]=solver.confidence();
            record[7]=solver.resolved();
        }
        return 0;
    } catch (...) {return 1;}
}
