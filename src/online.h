#pragma once

struct Session {
    Stream& service;
    const double *thresholds,*reserve,*forecast;
    int active_level() const {
        int level=0;
        while (level<3 && service.observed>thresholds[level]) ++level;
        return level;
    }
    void run(const uint8_t* input,double* row,int policy,int phase,double arrival,double deadline,
             const int *table,Clock::time_point origin) {
        bool support=policy>=20;
        if (support) policy-=20;
        double wait=micros(origin)-arrival;
        while (wait<0.) wait=micros(origin)-arrival;
        row[0]=wait;
        row[1]=row[2]=row[3]=-1;
        if (wait>=deadline) return;
        service.read(input);
        int level=active_level();
        int state=phase*65+int(wait*64/deadline+0.5);
        int action=policy<6?policy:table[state*4+level];
        row[1]=action;
        auto elapsed=[&](){return micros(origin)-arrival;};
        if (!action) {
            int answer=service.fast();
            row[4]=row[5]=elapsed();
            if (row[4]<=deadline) {
                row[2]=0;
                row[3]=answer;
            }
            return;
        }
        service.extend(1,2);
        double first=elapsed();
        row[4]=first;
        if (first<=deadline) {
            row[2]=0;
            row[3]=service.primary;
        }
        bool guard=policy>=9;
        double stop=deadline-reserve[phase];
        if (guard) {
            while (action && first+(first-wait)*forecast[level*4+action-1]>stop) --action;
        }
        row[6]=action;
        if (!action) {
            row[5]=elapsed();
            return;
        }
        int count=action<=2?action:action==3?5:17;
        if (count>=2) service.extend(0,1);
        for (int step=2;step<count;++step) {
            if (policy>=10 && elapsed()>=stop) {
                row[5]=elapsed();
                return;
            }
            service.extend(step,step+1);
        }
        if (policy>=10 && elapsed()>=stop) {
            row[5]=elapsed();
            return;
        }
        auto& solver=service.decoder.solver;
        solver.timed=policy==11;
        if (solver.timed) solver.cutoff=origin+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::micro>(arrival+stop));
        double ratio=service.sum(count,support || action==5);
        solver.timed=false;
        if (solver.stopped) {
            solver.stopped=false;
            row[5]=elapsed();
            row[6]=-2;
            return;
        }
        int prediction=service.primary^(ratio<0.);
        row[5]=elapsed();
        if (row[5]<=deadline) {
            row[2]=action;
            row[3]=prediction;
        }
    }
};

extern "C" __declspec(dllexport) int wall_stream(int detectors,int edges,int faults,int shots,int stride,int trials,
    const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* mapping,
    const int* colors,const double* single,const double* saving,const int* const* params,const uint8_t* records,
    const double* settings,const int* tables,const double* forecast,const double* thresholds,double* output) {
    try {
        Stream service(detectors,edges,faults,offsets,rows,obs,weights,mapping,colors,single,saving,params);
        for (int trial=0;trial<trials;++trial) {
            const auto config=settings+6*trial;
            int policy=int(config[0]);
            int batch=int(config[1]);
            double period=config[2],deadline=config[3];
            Session session{service,thresholds,config+4,forecast};
            for (int warm=0;warm<12;++warm) {
                service.read(records+warm*stride);
                service.fast();
                service.extend(1,2);
                service.extend(0,1);
                service.extend(2,5);
                service.sum(5);
            }
            auto origin=Clock::now();
            for (int shot=0;shot<shots;++shot) {
                int phase=shot%batch;
                auto row=output+7*(trial*shots+shot);
                session.run(records+(shot+12)*stride,row,policy,phase,(shot-phase)*period,deadline,
                    tables+trial*520,origin);
            }
        }
    } catch (...) { return 1; }
    return 0;
}
