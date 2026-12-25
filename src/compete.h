#pragma once

struct Comparison {
    Stream& core;
    PassList& ensemble;
    struct TraceOnly {
        void operator()(int,int) const {}
    };
    template<typename Publish=TraceOnly>
    void run(const uint8_t* input,double* row,const double* config,Clock::time_point start,double arrival,Publish publish={}) {
        const int mode=int(config[0]);
        const double deadline=config[2];
        const double threshold=config[3];
        const double continuation=config[4];
        const double reserve=config[5];
        auto elapsed=[&](){return micros(start)-arrival;};
        double wait=elapsed();
        while (wait<0.) wait=elapsed();
        row[0]=wait;
        row[1]=-1;
        row[2]=row[3]=row[4]=0.;
        row[5]=wait;
        if (wait>=deadline) return;
        core.read(input);
        if (!mode || wait+threshold>deadline) {
            int answer=core.fast();
            row[5]=elapsed();
            if (row[5]<=deadline) {
                row[1]=answer;
                row[4]=row[5];
                publish(answer,0);
            }
            return;
        }
        const double stop=deadline-reserve;
        if (mode>=100) {
            int votes=0;
            double best=std::numeric_limits<double>::infinity();
            int decision=-1;
            double recent=0.;
            for (int index=0;index<mode-100;++index) {
                if (index && elapsed()+recent*continuation>stop) break;
                double score;
                int bit=ensemble[index]->predict(core.syndrome.data(),core.syndrome.data()+core.observed,&score,nullptr,nullptr,0);
                votes+=bit;
                if (score<best) {
                    best=score;
                    decision=bit;
                }
                row[2]=index+1;
                double finish=elapsed();
                if (finish>deadline) break;
                row[1]=decision;
                row[3]=index+1;
                row[4]=finish;
                publish(decision,index+1);
                recent=(finish-wait)/(index+1);
                if (index==3 && (!votes || votes==4)) break;
            }
        } else {
            core.extend(1,2);
            double primary=elapsed();
            row[2]=1;
            if (primary<=deadline) {
                row[1]=core.primary;
                row[3]=1;
                row[4]=primary;
                publish(core.primary,1);
            }
            if (primary+(primary-wait)*continuation<=stop) {
                core.extend(0,1);
                row[2]=2;
                for (int member=2;member<mode && elapsed()<stop;++member) {
                    core.extend(member,member+1);
                    row[2]=member+1;
                }
                if (row[2]==mode && elapsed()<stop) {
                    auto& solver=core.decoder.solver;
                    solver.timed=true;
                    solver.cutoff=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::micro>(arrival+stop));
                    int decision=core.primary^(core.sum(mode)<0.);
                    double finish=elapsed();
                    if (!solver.stopped && finish<=deadline) {
                        row[1]=decision;
                        row[3]=mode;
                        row[4]=finish;
                        publish(decision,mode);
                    }
                    solver.timed=solver.stopped=false;
                }
            }
        }
        row[5]=elapsed();
    }
};

extern "C" __declspec(dllexport) int contest(int detectors,int edges,int faults,int shots,int stride,int variants,
    const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* mapping,
    const int* colors,const double* single,const double* saving,const int* const* params,const uint8_t* records,
    const double* settings,double* output) {
    try {
        Stream active(detectors,edges,faults,offsets,rows,obs,weights,mapping,colors,single,saving,params);
        auto assembly=layer_members(detectors,edges,params,colors,single,saving);
        Comparison experiment{active,assembly};
        for (int trial=0;trial<variants;++trial) {
            const auto config=settings+6*trial;
            double temp[6];
            for (int warm=0;warm<24;++warm) experiment.run(records+warm*stride,temp,config,Clock::now(),0.);
            auto start=Clock::now();
            for (int shot=0;shot<shots;++shot) {
                auto row=output+6*(trial*shots+shot);
                experiment.run(records+(shot+24)*stride,row,config,start,shot*config[1]);
            }
        }
    } catch (...) { return 1; }
    return 0;
}
