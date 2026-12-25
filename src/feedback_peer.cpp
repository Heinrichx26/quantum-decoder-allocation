#include "windows.cpp"
#include "feedback_weighted.h"

extern "C" __declspec(dllexport) int peer(int detectors,int edges,int faults,int jobs,int stride,const int* offsets,
    const int* rows,const unsigned char* obs,const double* weights,const int* project,const int* colors,const double* prior,
    const double* saving,const int* const* models,const uint8_t* records,int* result) {
    try {
        Block core(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models,true);
        core.primary.table.prepare_dual();
        WalkModel primary(detectors,edges,models+8,colors,0.,.85);
        AuxiliaryModel side(detectors,edges,models+8,colors);
        WeightedDecoder decoder;
        for (int index=0;index<jobs;++index) {
            auto out=result+4*index;
            double trace[16]={};
            auto publish=[&](int bit,int level) {std::fill(out+level,out+3,bit);};
            decoder.run(core,primary,side,records+index*stride,57,63,trace,publish,[](int){return false;},[](){return 63.;});
            out[3]=int(trace[4]);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
    return 0;
}
