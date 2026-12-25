#include "window_pass.h"
#include "reachable.h"
#include "compact_sum.h"
#include "resident_region.h"
#include <memory>

static double micros(Clock::time_point start) {
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
}

struct Block {
    int detectors;
    const int* mapping;
    WindowPass primary;
    Reachability connected;
    CompactSum compact;
    std::vector<int> extra;
    ResidentRegion region;
    std::vector<int> indices,positions,events;
    int observed=0;
    Block(int count,int edges,int faults,const int* offsets,const int* rows,const unsigned char* obs,
          const double* weights,const int* project,const int* colors,const double* single,const double* saving,
          const int* const* models,bool short_table=false):detectors(count),mapping(project),primary(count,edges,models+8,colors,single,saving,project,short_table),
          connected(count,edges,models+8,colors,offsets,rows),compact(count,faults,weights),
          region(count,faults,offsets,rows,obs,weights),positions(5),events(count+1) {
        region.solver.decision_only=true;
    }
    void read(const uint8_t* packed) {
        observed=0;
        for (int index=0;index<(detectors+7)/8;++index) {
            for (unsigned word=packed[index];word;word&=word-1) {
                int node=index*8+std::countr_zero(word);
                if (node<detectors) events[observed++]=node;
            }
        }
    }
    int get_extra() {
        extra.clear();
        auto& paths=primary.table;
        if (paths.overflow || paths.opposite.empty()) return -1;
        auto& active=primary.engine.active;
        for (int edge:paths.opposite) active[edge]^=1;
        for (int edge:paths.opposite) if (active[edge]) {
            extra.push_back(mapping[edge]);
            active[edge]=0;
        }
        for (int edge:paths.edges) if (paths.side[paths.left[edge]]) extra.push_back(mapping[edge]);
        return primary.plain_bit^1;
    }
    void gather(int count) {
        indices.clear();
        if (count>=2) indices.insert(indices.end(),primary.plain.begin(),primary.plain.end());
        positions[1]=indices.size();
        indices.insert(indices.end(),primary.adjusted.begin(),primary.adjusted.end());
        positions[2]=indices.size();
        if (count>=3) indices.insert(indices.end(),extra.begin(),extra.end());
        positions[3]=indices.size();
    }
    double partition(int count,bool support=false,int64_t* stats=nullptr) {
        gather(count);
        int stop=count==3 && extra.empty()?2:count;
        return region.evaluate(1,0,stop==1?1:0,std::max(stop,2),3,support,65536,
            positions.data(),indices.data(),false,stats);
    }
};

extern "C" __declspec(dllexport) int window_profile(int detectors,int edges,int faults,int shots,int stride,
    const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* mapping,
    const int* colors,const double* single,const double* saving,const int* const* models,const uint8_t* records,
    double* traces,int* exported,int capacity) {
    try {
        Block core(detectors,edges,faults,offsets,rows,obs,weights,mapping,colors,single,saving,models);
        core.primary.table.prepare_dual();
        for (int index=0;index<shots;++index) {
            auto row=traces+index*20;
            auto start=Clock::now();
            core.read(records+index*stride);
            auto send=[&](int answer,int depth){row[depth]=answer;row[2+depth]=micros(start);};
            core.primary.primary(core.events.data(),core.events.data()+core.observed,send,true,true);
            row[4]=core.primary.first_weight;
            row[5]=core.get_extra();
            row[6]=micros(start);
            int64_t stats[6];
            for (int choice=3;choice>0;--choice) {
                auto begin=Clock::now();
                row[6+choice]=core.partition(choice,false,stats);
                row[9+choice]=micros(begin);
                row[12+choice]=stats[0];
                row[15+choice]=stats[5];
            }
            row[19]=core.partition(3,true);
            for (int depth=1;depth<=3;++depth) {
                core.gather(depth);
                bool reachable=core.connected.joined(core.indices);
                if (reachable==std::isinf(row[6+depth])) return 3;
                double fast=core.compact.evaluate(core.region,core.indices,core.primary.adjusted);
                if ((fast<0)!=(row[6+depth]<0) || std::isnan(fast)!=std::isnan(row[6+depth])) return 4;
            }
            if (exported) {
                core.gather(3);
                auto dest=exported+index*capacity;
                if (core.indices.size()+3>size_t(capacity)) return 2;
                std::copy_n(core.positions.data()+1,3,dest);
                std::copy(core.indices.begin(),core.indices.end(),dest+3);
            }
        }
    } catch (...) {return 1;}
    return 0;
}

#include "ticket.h"
