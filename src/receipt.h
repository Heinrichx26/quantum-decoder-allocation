#pragma once
#include <atomic>
#include <thread>

struct alignas(64) Mailbox {
    std::atomic<unsigned> payload{0};
    static constexpr unsigned done=1u<<31;
    static_assert(std::atomic<unsigned>::is_always_lock_free);
    void publish(int bit,int count) {
        payload.store(2u*(count+1)+bit,std::memory_order_release);
    }
    void close() {
        payload.fetch_or(done,std::memory_order_release);
    }
    void receive(Clock::time_point origin,double arrival,double deadline,double* row) {
        row[0]=row[1]=row[2]=-1.;
        unsigned previous=0;
        for (;;) {
            unsigned value=payload.load(std::memory_order_acquire);
            double now=micros(origin)-arrival;
            row[3]=now;
            if (now>deadline) return;
            unsigned message=value&~done;
            if (previous!=message) {
                previous=message;
                row[0]=message&1;
                row[1]=int(message>>1)-1;
                row[2]=now;
            }
            if (value&done) return;
        }
    }
};

inline void deliver(Comparison& task,const uint8_t* records,int shots,int stride,const double* config,
                    double* output,double* received) {
    const double period=config[1],deadline=config[2];
    std::vector<Mailbox> slots(shots);
    std::atomic<bool> started{false},ready{false};
    Clock::time_point origin;
    std::jthread receiver([&](std::stop_token token){
        ready.store(true,std::memory_order_release);
        while (!started.load(std::memory_order_acquire)) if (token.stop_requested()) return;
        for (int shot=0;shot<shots && !token.stop_requested();++shot) {
            slots[shot].receive(origin,period*shot,deadline,received+4*shot);
        }
    });
    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    origin=Clock::now();
    started.store(true,std::memory_order_release);
    for (int shot=0;shot<shots;++shot) {
        auto send=[&](int answer,int count){slots[shot].publish(answer,count);};
        task.run(records+stride*shot,output+6*shot,config,origin,period*shot,send);
        slots[shot].close();
        output[6*shot+5]=micros(origin)-period*shot;
    }
    receiver.join();
}

extern "C" __declspec(dllexport) int receipt(int detectors,int edges,int faults,int shots,int stride,int variants,
    const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* mapping,
    const int* colors,const double* single,const double* saving,const int* const* params,const uint8_t* records,
    const double* settings,double* output,double* received) {
    try {
        Stream active(detectors,edges,faults,offsets,rows,obs,weights,mapping,colors,single,saving,params);
        auto assembly=layer_members(detectors,edges,params,colors,single,saving);
        Comparison experiment{active,assembly};
        for (int trial=0;trial<variants;++trial) {
            auto config=settings+6*trial;
            double temp[6];
            for (int warm=0;warm<24;++warm) experiment.run(records+warm*stride,temp,config,Clock::now(),0.);
            deliver(experiment,records+stride*24,shots,stride,config,output+6*trial*shots,received+4*trial*shots);
        }
    } catch (...) {return 1;}
    return 0;
}
