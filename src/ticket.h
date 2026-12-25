#pragma once
#include <atomic>
#include <thread>

struct Ledger {
    std::unique_ptr<std::atomic<unsigned>[]> messages;
    int sent=0,seen=0;
    static constexpr unsigned last=0xffffffffu;
    explicit Ledger(int jobs):messages(new std::atomic<unsigned>[jobs*3+1]{}) {}
    void post(int job,int depth,int bit) {
        unsigned message=(job<<4)|(depth<<2)|(bit+1);
        messages[sent++].store(message,std::memory_order_release);
    }
    void seal() {
        messages[sent].store(last,std::memory_order_release);
    }
    bool read(double* trace,double period,Clock::time_point start) {
        unsigned message=messages[seen].load(std::memory_order_acquire);
        if (message==last) return true;
        if (message) {
            int job=message>>4;
            int depth=(message>>2)&3;
            auto row=trace+16*job;
            row[9+depth]=micros(start)-period*job;
            row[12+depth]=int(message&3)-1;
            ++seen;
        }
        return false;
    }
};

struct Workbench {
    Block core;
    ResidentPass single,second;
    std::vector<int> direct,extra;
    const int *mapping;
    int width;
    Workbench(int detectors,int edges,int faults,const int* offsets,const int* rows,const unsigned char* obs,
              const double* weights,const int* project,const int* colors,const double* prior,const double* saving,
              const int* const* models):core(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models,true),
              single(detectors,edges,models[8],models[9],models[10],models[11],models[12],models[13],models[14],models[15],
                     colors,prior,saving,false),
              second(detectors,edges,models[0],models[1],models[2],models[3],models[4],models[5],models[6],models[7],
                     colors,prior,saving,true),direct(edges),extra(edges),mapping(project),width(edges) {}

    double score(const std::vector<int>& projected,std::vector<int>& physical) {
        auto& selected=core.primary.engine.selected;
        selected.clear();
        for (int edge:projected) selected.push_back(inverse[edge]);
        int count=0;
        physical.resize(width);
        double total=core.primary.engine.objective.evaluate(selected,physical.data(),&count);
        physical.resize(count);
        for (int& id:physical) id=mapping[id<0?width-id-1:id];
        return total;
    }
    std::vector<int> inverse;
    void initialize(int faults) {
        inverse.assign(faults,-1);
        for (int edge=0;edge<width;++edge) inverse[mapping[edge]]=edge;
    }
    template<class Publish,class Pending>
    void process(const uint8_t* raw,int mode,double* row,Publish publish,Pending waiting) {
        core.read(raw);
        auto begin=core.events.data(),end=begin+core.observed;
        if (!mode) {
            int bit=single.predict(begin,end,nullptr,nullptr,nullptr,0);
            publish(bit,1);
            return;
        }
        bool split=mode!=6;
        if (split) {
            auto defer=[&](){return mode!=5 && waiting(1);};
            if (!core.primary.split(begin,end,publish,defer)) {
                row[3]=core.primary.overflow;
                row[4]=5;
                return;
            }
        } else core.primary.primary(begin,end,publish,false);
        int bit=core.primary.answer;
        row[3]=core.primary.overflow;
        if (mode==1) {
            core.primary.restore();
            return;
        }
        if (mode!=5 && waiting(0)) {
            row[4]=1;
            if (split) core.primary.restore();
            return;
        }
        if (split) {
            if (mode!=4 && mode!=7 && mode!=8) {
                core.gather(mode==3?1:2);
                if (!core.connected.joined(core.indices)) {
                    row[4]=2;
                    publish(bit,2);
                    core.primary.restore();
                    return;
                }
            }
            core.primary.complete();
            core.primary.restore();
        }
        if (mode==4) {
            double other;
            int vote=second.predict(begin,end,&other,nullptr,nullptr,0);
            if (vote!=bit && other<score(core.primary.adjusted,direct)) bit=vote;
            publish(bit,2);
            return;
        }
        if (mode==7) {
            score(core.primary.plain,extra);
            score(core.primary.adjusted,direct);
            core.indices=extra;
            core.positions[1]=extra.size();
            core.indices.insert(core.indices.end(),direct.begin(),direct.end());
            core.positions[2]=core.indices.size();
            double ratio=core.region.evaluate(1,0,0,2,3,true,65536,core.positions.data(),core.indices.data(),false,nullptr);
            publish(bit^(ratio<0),2);
            return;
        }
        core.gather(mode==3?1:2);
        if (mode==6 && !core.connected.joined(core.indices)) {
            row[4]=2;
            publish(bit,2);
            return;
        }
        double ratio=core.compact.evaluate(core.region,core.indices,core.primary.adjusted);
        row[4]=std::isnan(ratio)?3:4;
        publish(bit^(ratio<0),2);
    }
};

extern "C" __declspec(dllexport) int tickets(int detectors,int edges,int faults,int jobs,int stride,int workers,int rounds,
    double period,const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* project,
    const int* colors,const double* prior,const double* saving,const int* const* models,const uint8_t* records,
    const int* modes,double* traces) {
    try {
        std::vector<std::unique_ptr<Workbench>> pool;
        for (int idx=0;idx<workers;++idx) {
            pool.push_back(std::make_unique<Workbench>(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models));
            pool.back()->initialize(faults);
        }
        for (int run=0;run<rounds;++run) {
            int mode=modes[run];
            std::atomic<int> ready{0},next{0};
            std::atomic<bool> live{false},failure{false};
            std::vector<Ledger> slots;
            for (int idx=0;idx<workers;++idx) slots.emplace_back(jobs);
            Clock::time_point start;
            auto trace=traces+run*jobs*16;
            std::vector<std::jthread> team;
            for (int idx=0;idx<workers;++idx) team.emplace_back([&,idx](std::stop_token cancel){
                auto& service=*pool[idx];
                auto& ledger=slots[idx];
                try {
                    double temp[16]={};
                    for (int pre=0;pre<64;++pre) service.process(records+pre*stride,mode,temp,[](int,int){},[](int){return false;});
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
                        row[2]=idx;
                        row[3]=row[4]=0;
                        auto publish=[&](int bit,int depth){
                            row[5+depth]=micros(start)-release;
                            ledger.post(job,depth,bit);
                        };
                        auto waiting=[&](int lag){
                            int ticket=next.load(std::memory_order_relaxed);
                            return ticket<jobs && micros(start)>=(ticket+lag)*period;
                        };
                        service.process(records+(job+64)*stride,mode,row,publish,waiting);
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
