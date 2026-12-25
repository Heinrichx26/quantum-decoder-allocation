#pragma once

template<class Worker>
int dispatch(std::vector<std::unique_ptr<Worker>>& pool,int jobs,int stride,int trials,double period,
             const uint8_t* records,const int* modes,double* traces) {
    int workers=pool.size();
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
                    auto publish=[&](int bit,int depth){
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
    return 0;
}
