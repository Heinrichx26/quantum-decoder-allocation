#include "windows.cpp"

struct CapacityWorker: Workbench {
    using Workbench::Workbench;

    template<class Publish,class Pending>
    void decide(const uint8_t* record,int mode,double* row,Publish publish,Pending pending) {
        auto policy=[&](int lag) {
            if (lag) return pending(lag);
            bool agrees=core.primary.plain_bit==core.primary.answer;
            if (mode==9 && agrees) return true;
            if (mode==12 && agrees) return pending(-1);
            return pending(0);
        };
        if (mode<=8 || mode==9) {
            process(record,mode==9?2:mode,row,publish,policy);
            return;
        }
        if (mode==10) {
            int latest=-1,level=-1;
            auto retain=[&](int value,int index) {latest=value;level=index;};
            process(record,2,row,retain,policy);
            publish(latest,level);
            return;
        }
        core.read(record);
        auto start=core.events.data();
        auto& match=core.primary;
        bool ready=match.split(start,start+core.observed,publish,[&]() {return mode!=13 && policy(1);});
        row[3]=match.overflow;
        if (!ready) {
            row[4]=5;
            return;
        }
        if (mode!=13 && policy(0)) {
            match.restore();
            row[4]=1;
            return;
        }
        match.restore();
        auto& candidate=match.adjusted;
        for (int edge:match.table.edges) if (match.table.side[match.table.left[edge]]) candidate.push_back(mapping[edge]);
        core.gather(2);
        if (!core.connected.joined(core.indices)) {
            row[4]=2;
            publish(match.answer,2);
            return;
        }
        double decision=core.compact.evaluate(core.region,core.indices,candidate);
        row[4]=std::isnan(decision)?3:4;
        publish(match.answer^(decision<0),2);
    }
};

extern "C" __declspec(dllexport) int capacity(int detectors,int edges,int faults,int jobs,int stride,int workers,int trials,
    double period,const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* project,
    const int* colors,const double* prior,const double* saving,const int* const* models,const uint8_t* records,
    const int* modes,double* traces) {
    try {
        std::vector<std::unique_ptr<CapacityWorker>> pool;
        for (int slot=0;slot<workers;++slot) {
            pool.push_back(std::make_unique<CapacityWorker>(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models));
            pool.back()->initialize(faults);
        }
        for (int trial=0;trial<trials;++trial) {
#ifdef MEASURE_DELIVERY
            const int mode=5;
            const int delivery=modes[trial];
#else
            const int mode=modes[trial];
#endif
            auto trace=traces+trial*jobs*16;
            std::atomic<int> ready{0},next{0};
            std::atomic<bool> live{false},failure{false};
            std::vector<Ledger> slots;
            for (int slot=0;slot<workers;++slot) slots.emplace_back(jobs);
            Clock::time_point start;
            std::vector<std::jthread> team;
            for (int slot=0;slot<workers;++slot) team.emplace_back([&,slot](std::stop_token cancel){
                auto& service=*pool[slot];
                auto& ledger=slots[slot];
                try {
                    double temp[16]={};
                    for (int pre=0;pre<64;++pre) service.decide(records+pre*stride,mode,temp,[](int,int){},[](int){return false;});
                    ready.fetch_add(1);
                    while (!live.load(std::memory_order_acquire)) if (cancel.stop_requested()) return;
                    for (;;) {
                        int job=next.fetch_add(1,std::memory_order_relaxed);
                        if (job>=jobs) break;
                        double release=period*job;
                        auto row=trace+16*job;
                        double now=micros(start)-release;
                        while (now<0.) now=micros(start)-release;
                        row[0]=now;
                        row[2]=slot;
                        row[3]=row[4]=0;
#ifdef MEASURE_DELIVERY
                        int previous=-1;
                        bool changed=false;
#endif
                        auto publish=[&](int bit,int depth){
#ifdef MEASURE_DELIVERY
                            bool different=bit!=previous;
                            changed=changed || (depth>0 && different);
                            previous=bit;
                            if (depth && ((delivery==1 && !different) || (delivery==2 && !changed))) return;
#endif
                            row[5+depth]=micros(start)-release;
                            ledger.post(job,depth,bit);
                        };
                        auto pending=[&](int lag){
                            int ticket=next.load(std::memory_order_relaxed);
                            return ticket<jobs && micros(start)>=(ticket+lag)*period;
                        };
                        service.decide(records+(job+64)*stride,mode,row,publish,pending);
                        row[1]=micros(start)-release;
                    }
                } catch (...) {failure.store(true);}
                ledger.seal();
            });
            while (ready.load()!=workers) {
                if (failure.load()) return 2;
                std::this_thread::yield();
            }
            start=Clock::now()+std::chrono::milliseconds(2);
            live.store(true,std::memory_order_release);
            for (;;) {
                int sealed=0;
                for (auto& slot:slots) sealed+=slot.read(trace,period,start);
                if (sealed==workers) break;
            }
            for (auto& thread:team) thread.join();
            if (failure.load()) return 3;
        }
    } catch (...) {return 1;}
    return 0;
}
