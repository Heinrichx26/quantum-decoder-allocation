#include "external.cpp"
#include "feedback_refinement.h"

struct ReferenceWorker : ExternalWorker {
    using ExternalWorker::ExternalWorker;
    Refinement refinement{0};
    const WalkModel* model=nullptr;
    int budget=0;
    template<class Publish, class Pending>
    void decide(const uint8_t* record,int mode,double* row,Publish publish,Pending pending) {
        auto start=Clock::now();
        if (row[0]>=budget) {
            row[4]=6;
            return;
        }
        auto remaining=[&](){return budget-row[0]-micros(start);};
        if (mode==37) {
            mode=33;
            if (remaining()>11.) {
                core.read(record);
                int active=0;
                for (int pos=0;pos<core.observed;++pos) active+=!core.primary.table.side[core.events[pos]];
                if (active>14) mode=3;
            }
        }
        if (mode==36 || mode==33) {
            refinement.run(core,*model,record,mode,budget,row,publish,remaining);
            return;
        }
        ExternalWorker::decide(record,mode,row,[&](int bit,int depth){publish(bit,mode==1?0:depth);},
                               [&](int lag){return pending(lag) || remaining()<=0.;});
    }
};

extern "C" __declspec(dllexport) int reference(int detectors,int edges,int faults,int jobs,int stride,int workers,int trials,
    double period,int budget,const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* project,
    const int* colors,const double* prior,const double* saving,const int* const* models,const uint8_t* records,
    const int* modes,double* traces,const char* text) {
    try {
        stim::DetectorErrorModel detector_model{text};
        WalkModel walk_model(detectors,edges,models+8,colors,budget>=22 ? 1. : 0.,0.85);
        std::vector<std::unique_ptr<ReferenceWorker>> pool;
        for (int slot=0;slot<workers;++slot) {
            auto& worker=pool.emplace_back(std::make_unique<ReferenceWorker>(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models));
            worker->initialize(faults);
            worker->install(detector_model);
            worker->core.primary.table.prepare_dual();
            worker->model=&walk_model;
            worker->budget=budget;
        }
        return dispatch(pool,jobs,stride,trials,period,records,modes,traces);
    } catch (const std::exception& exception) {
        std::fprintf(stderr,"%s\n",exception.what());
        return 1;
    }
}
