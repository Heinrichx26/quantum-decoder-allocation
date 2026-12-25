#include "external.cpp"
#include "feedback_weighted.h"
#include "feedback_compiled.h"
#include "feedback_increment.h"
#include "feedback_portfolio.h"

struct WeightedWorker : ExternalWorker {
    using ExternalWorker::ExternalWorker;
    WeightedDecoder decoder;
    CompiledDecoder compiled;
    IncrementDecoder incremental;
    const IncrementModel* prepared=nullptr;
    const CompiledModel* lookup=nullptr;
    template<class Publish,class Pending,class Time>
    void schedule(const uint8_t* record,int mode,int budget,double* row,Publish publish,Pending pending,Time left,
                  const WalkModel& legacy,const WalkModel& primary,const AuxiliaryModel& side) {
        int selected = mode==87 ? portfolio_mode(core.detectors,budget) : mode;
        if (selected==86 && budget<=11) compiled.run(core,decoder,*lookup,primary,side,record,62,budget,row,publish,
                                                 [&](int lag,int group){return pending(lag,group);},left);
        else if (selected>=80) incremental.run(core,decoder,*lookup,*prepared,primary,side,record,selected,budget,row,publish,pending,left);
        else if (selected>=60) compiled.run(core,decoder,*lookup,primary,side,record,selected,budget,row,publish,
                                  [&](int lag,int group){return pending(lag,group);},left);
        else if (mode>=50) decoder.run(core,primary,side,record,mode,budget,row,publish,[&](int lag){return pending(lag,-1);},left);
        else if (mode==40) decoder.reduced(core,legacy,record,row,publish,left);
        else if (mode>=30) decoder.reference.run(core,legacy,record,mode,budget,row,publish,left);
        else if (mode>=20) {
            auto stop=[&](int lag) {
                int bucket=(core.observed>=12)+(core.observed>=18)+(core.observed>=24);
                int group=lag?bucket:4+2*bucket+(core.primary.plain_bit!=core.primary.answer);
                return pending(lag,group);
            };
            process(record,2,row,publish,stop);
        } else if (mode>=10) {
            decide(record,mode-10,row,[&](int bit,int depth){publish(bit,mode==11?0:depth);},
                   [&](int lag){return pending(lag,-1) || left()<=0.;});
        } else process(record,mode,row,publish,[&](int lag){return pending(lag,-1);});
    }
};

extern "C" __declspec(dllexport) int weighted(int detectors,int edges,int faults,int jobs,int stride,int workers,int trials,
    double period,int budget,const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* project,
    const int* colors,const double* prior,const double* saving,const int* const* models,const uint8_t* records,
    const int* modes,const uint8_t* tables,double* traces,const char* text) {
    try {
        stim::DetectorErrorModel detector_model{text};
        WalkModel primary(detectors,edges,models+8,colors,0.,.85);
        AuxiliaryModel side(detectors,edges,models+8,colors);
        WalkModel legacy(detectors,edges,models+8,colors,budget>=22 ? 1. : 0.,0.85);
        std::unique_ptr<CompiledModel> lookup;
        std::unique_ptr<IncrementModel> prepared;
        if (*std::max_element(modes,modes+trials)>=80)
            prepared=std::make_unique<IncrementModel>(primary,detectors,edges,models+8,colors);
        if (*std::max_element(modes,modes+trials)>=60)
            lookup=std::make_unique<CompiledModel>(primary,detectors,faults,offsets,rows,obs,weights);
        std::vector<std::unique_ptr<WeightedWorker>> pool;
        for (int slot=0;slot<workers;++slot) {

            pool.push_back(std::make_unique<WeightedWorker>(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models));
            pool.back()->initialize(faults);
            pool.back()->lookup=lookup.get();
            pool.back()->prepared=prepared.get();
            pool.back()->install(detector_model);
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
                        service.schedule(records+pre*stride,mode,budget,temp,[](int,int){},[](int,int){return false;},
                                         [](){return 80.;},legacy,primary,side);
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
                            int effective=mode==87?portfolio_mode(detectors,budget):mode;
                            int policy_mode=effective>=80?32:(effective>=68?26+effective-68:(effective>=66?20:effective));
                            int lookup=((policy_mode-20)*workers+gap-1)*12+group;
                            int tick=std::min(budget,int(age+0.5));
                            return !tables[lookup*(budget+1)+tick];
                        };
                        auto record=records+(job+64)*stride;
                        auto spare=[&](){return budget+release-micros(start);};
                        service.schedule(record,mode,budget,row,publish,pending,spare,legacy,primary,side);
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
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
    return 0;
}
