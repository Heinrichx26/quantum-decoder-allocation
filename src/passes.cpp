#include "resident_pass.h"

extern "C" __declspec(dllexport) int run_passes(int size,int edges,int shots,const int* left,const int* right,
        const int* observable,const int* initial,const int* prior,const int* offsets,const int* linked,const int* updated,
        const int* indptr,const int* indices,uint8_t* answer,float* elapsed,const int* colors=nullptr,
        const double* single=nullptr,const double* saving=nullptr,double* scores=nullptr,
        int* events=nullptr,int* lengths=nullptr,int width=0) {
    try {
        ResidentPass engine(size,edges,left,right,observable,initial,prior,offsets,linked,updated,colors,single,saving,scores!=nullptr);
        for (int shot=0;shot<shots;++shot) {
            auto start=Clock::now();
            auto begin=indices+indptr[shot], end=indices+indptr[shot+1];
            answer[shot]=engine.predict(begin,end,scores?scores+shot:nullptr,events?events+shot*width:nullptr,lengths?lengths+shot:nullptr,width);
            elapsed[shot]=std::chrono::duration<float,std::micro>(Clock::now()-start).count();
        }
    } catch (...) { return 1; }
    return 0;
}
