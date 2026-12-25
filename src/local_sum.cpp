#include "resident_region.h"

extern "C" __declspec(dllexport) int partition_region(int size,int detectors,int edges,int begin,int end,int mode,int support_only,int64_t cap,
    const int* ptr,const int* cols,const int* offsets,const int* rows,const unsigned char* obs,const double* weights,
    double* logratio,int64_t* report,double* duration) {
    try {
        bool maximize=mode<0;
        if (maximize) mode=-mode-1;
        ResidentRegion decoder(detectors,edges,offsets,rows,obs,weights);
        auto& solver=decoder.solver;
        solver.incremental=mode>=2000;
        if (solver.incremental) mode-=2000;
        solver.decision_only=mode>=1000;
        if (solver.decision_only) mode-=1000;
        for (int shot=0;shot<size;++shot) {
            auto start=std::chrono::steady_clock::now();
            logratio[shot]=decoder.evaluate(size,shot,begin,end,mode,support_only,cap,ptr,cols,maximize,report+shot*6);
            duration[shot]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        }
    } catch (...) { return 1; }
    return 0;
}
