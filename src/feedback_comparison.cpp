#include "feedback.cpp"
#include "feedback_refinement.h"

extern "C" __declspec(dllexport) int comparison(int detectors,int edges,int faults,int jobs,int stride,int workers,int trials,
    double period,int budget,const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* project,
    const int* colors,const double* prior,const double* saving,const int* const* models,const uint8_t* records,
    const int* modes,const uint8_t* tables,double* traces) {
    try {
        WalkModel model(detectors,edges,models+8,colors,budget>=22 ? 1. : 0.,0.85);
        std::vector<std::unique_ptr<FeedbackWorker>> pool;
        std::vector<Refinement> method;
        method.reserve(workers);
        for (int slot=0;slot<workers;++slot) {
            method.emplace_back(detectors);
            pool.push_back(std::make_unique<FeedbackWorker>(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models));
            pool.back()->initialize(faults);
            pool.back()->core.primary.table.prepare_dual();
        }
        for (int trial=0;trial<trials;++trial) {
            const int mode=modes[trial];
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
                    for (int pre=0;pre<64;++pre) {
                        if (mode>=30) method[slot].run(service.core,model,records+pre*stride,mode,budget,temp,[](int,int){},[](){return 80.;});
                        else service.schedule(records+pre*stride,mode,temp,[](int,int){},[](int,int){return false;});
                    }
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
                        if (budget && now>=budget) {
                            row[4]=6;
                            row[1]=micros(start)-release;
                            continue;
                        }
                        auto publish=[&](int bit,int depth){
                            row[5+depth]=micros(start)-release;
                            ledger.post(job,depth,bit);
                        };
                        auto pending=[&](int lag,int group){
                            int ticket=next.load(std::memory_order_relaxed);
                            double instant=micros(start);
                            if (group<0) return ticket<jobs && instant>=(ticket+lag)*period;
                            double age=instant-release;
                            if (age>=budget) return true;
                            int gap=ticket>=jobs ? workers : std::min(workers,ticket-job);
                            int lookup=((mode-20)*workers+gap-1)*12+group;
                            int tick=std::min(budget,int(age+0.5));
                            return !tables[lookup*(budget+1)+tick];
                        };
                        auto record=records+(job+64)*stride;
                        if (mode>=30) {
                            auto spare=[&](){return budget+release-micros(start);};
                            method[slot].run(service.core,model,record,mode,budget,row,publish,spare);
                        } else service.schedule(record,mode,row,publish,pending);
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
