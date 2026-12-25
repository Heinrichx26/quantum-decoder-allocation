#include "feedback_post.h"
#include <chrono>

extern "C" __declspec(dllexport) int reverse_sum(int size,int limit,double cutoff,const double* matrix,double* output) {
    if (size<0 || size>RankedSum::width) return 1;
    RankedSum solver;
    Marginals posterior;
    solver.size=size;
    for (int pos=0;pos<size;++pos) {
        const double* row=matrix+pos*(size+2);
        for (int dest=pos+1;dest<size;++dest) solver.pair[pos][dest]=row[dest];
        solver.single[pos]=solver.mass[pos]=row[size]+row[size+1];
    }
    solver.screen(cutoff,1);
    posterior.states.resize(1);
    posterior.states[0]={0,1.,0.,0,0};
    ++posterior.generation;
    posterior.cap=limit;
    int root=posterior.forward(solver,(uint64_t(1)<<size)-1);
    if (root<0) return 2;
    output[0]=posterior.states[root].value;
    for (int pos=0;pos<size;++pos) std::fill(posterior.marginal[pos],posterior.marginal[pos]+size,0.);
    posterior.backward(root);
    for (int pos=0;pos<size;++pos)
        std::copy_n(posterior.marginal[pos],size,output+1+size*pos);
    return 0;
}

extern "C" __declspec(dllexport) int soft(int detectors,int edges,int jobs,int stride,const int* colors,const int* const* models,
                    const uint8_t* raw,double mix,double gain,int variants,const double* config,double* results) {
    try {
        using Clock=std::chrono::steady_clock;
        WalkModel model(detectors,edges,models,colors,mix,gain);
        AuxiliaryModel aux(detectors,edges,models,colors);
        Marginals posterior;
        RankedSum solver;
        std::vector<int> logical,other;
        for (int job=0;job<jobs;++job) {
            logical.clear();other.clear();
            for (int offset=0;offset<stride;++offset) {
                for (unsigned word=raw[job*stride+offset];word;word&=word-1) {
                    int node=offset*8+std::countr_zero(word);
                    if (node<detectors) (model.ids[node]>=0?logical:other).push_back(node);
                }
            }
            for (int trial=0;trial<variants;++trial) {
                auto params=config+trial*6;
                auto output=results+(job*variants+trial)*8;
                auto start=Clock::now();
                posterior.infer(solver,aux,other,int(params[0]),params[1]);
                posterior.project(solver,aux,params[2],params[3]!=0.);
                auto mid=Clock::now();
                double worst=0.;
                for (int pos=0;pos<solver.size;++pos) {
                    double sum=0.;
                    for (int dest=0;dest<solver.size;++dest) sum+=posterior.marginal[std::min(pos,dest)][std::max(pos,dest)];
                    worst=std::max(worst,std::abs(sum-1.));
                }
                auto after=Clock::now();
                solver.start(model,logical);
                solver.condition(model,posterior.selected,posterior.probability.data());
                auto past=Clock::now();
                output[0]=solver.evaluate(int(params[4]),params[5]);
                auto end=Clock::now();
                output[1]=std::chrono::duration<double,std::micro>(mid-start).count();
                output[2]=std::chrono::duration<double,std::micro>(past-after).count();
                output[3]=std::chrono::duration<double,std::micro>(end-past).count();
                output[4]=solver.confidence();
                output[5]=posterior.selected.size();
                output[6]=worst;
                output[7]=solver.stable();
            }
        }
    } catch (...) {return 1;}
    return 0;
}
