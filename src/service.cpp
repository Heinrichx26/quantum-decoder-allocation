#include "resident_pass.h"
#include "resident_region.h"
#include <memory>

using PassList=std::vector<std::unique_ptr<ResidentPass>>;

static double micros(Clock::time_point begin) {
    return std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
}

struct Stream {
    int detectors,width;
    const int* mapping;
    ResidentRegion decoder;
    PassList members;
    std::vector<int> syndrome,selected,indices,positions;
    int previous=0;
    int observed=0;
    uint8_t primary=0;
    double likelihood=0.;
    Stream(int size,int edges,int faults,const int* offsets,const int* rows,const unsigned char* obs,
            const double* weights,const int* conversion,const int* colors,const double* single,const double* saving,
            const int* const* params):detectors(size),width(edges),mapping(conversion),decoder(size,faults,offsets,rows,obs,weights),
            syndrome(size+1),selected(edges),indices(17*edges),positions(18) {
        decoder.solver.incremental=true;
        for (int member=0;member<18;++member) {
            auto base=params+8*(member==17?1:member);
            members.push_back(std::make_unique<ResidentPass>(size,edges,base[0],base[1],base[2],base[3],base[4],
                    base[5],base[6],base[7],colors,single,saving,member!=17));
        }
    }
    void read(const uint8_t* packed) {
        observed=0;
        for (int pos=0;pos<detectors;++pos) if ((packed[pos>>3]>>(pos&7))&1) syndrome[observed++]=pos;
    }
    int fast() {
        return members[17]->predict(syndrome.data(),syndrome.data()+observed,nullptr,nullptr,nullptr,0);
    }
    int extend(int begin,int end) {
        int flips=0;
        for (int member=begin;member<end;++member) {
            int length=0;
            double score;
            int vote=members[member]->predict(syndrome.data(),syndrome.data()+observed,&score,selected.data(),&length,width);
            if (member==1) {
                primary=vote;
                likelihood=score;
                previous=0;
            }
            flips+=vote!=primary;
            int slot=member<2?1-member:member;
            for (int item=0;item<length;++item) {
                int id=selected[item];
                indices[previous++]=mapping[id<0?width-id-1:id];
            }
            positions[slot+1]=previous;
        }
        return flips;
    }
    double sum(int count,bool support=false) {
        int begin=count==1?1:0;
        if (count==1) {
            positions[2]=positions[1];
            positions[1]=0;
        } else {
            std::rotate(indices.begin(),indices.begin()+positions[1],indices.begin()+positions[2]);
            positions[1]=positions[2]-positions[1];
        }
        int mode=count<=2?3:37;
        double odds=decoder.evaluate(1,0,begin,std::max(count,2),mode,support,65536,positions.data(),indices.data(),false,nullptr);
        if (count>2 && std::isnan(odds) && !decoder.solver.expired()) odds=decoder.evaluate(1,0,0,count,0,false,65536,positions.data(),indices.data(),false,nullptr);
        if (count==1) positions[1]=positions[2];
        else {
            std::rotate(indices.begin(),indices.begin()+positions[1],indices.begin()+positions[2]);
            positions[1]=positions[2]-positions[1];
        }
        return odds;
    }
};

extern "C" __declspec(dllexport) int profile_stream(int detectors,int edges,int faults,int shots,int stride,
    const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* mapping,
    const int* colors,const double* single,const double* saving,const int* const* params,const uint8_t* records,double* output) {
    try {
        Stream service(detectors,edges,faults,offsets,rows,obs,weights,mapping,colors,single,saving,params);
        for (int shot=0;shot<shots;++shot) {
            const auto input=records+stride*shot;
            auto row=output+22*shot;
            auto quick=[&](){
                auto start=Clock::now();
                service.read(input);
                row[10]=service.fast();
                row[0]=micros(start);
            };
            if (shot%2==0) quick();
            auto start=Clock::now();
            service.read(input);
            service.extend(1,2);
            row[11]=service.primary;
            row[12]=service.observed;
            row[13]=service.likelihood;
            row[1]=micros(start);
            start=Clock::now();
            row[14]=service.sum(1);
            row[2]=micros(start);
            start=Clock::now();
            row[15]=service.extend(0,1);
            row[3]=micros(start);
            start=Clock::now();
            row[16]=service.sum(2);
            row[4]=micros(start);
            start=Clock::now();
            row[17]=service.extend(2,5);
            row[5]=micros(start);
            start=Clock::now();
            row[18]=service.sum(5);
            row[6]=micros(start);
            start=Clock::now();
            row[19]=service.extend(5,17);
            row[7]=micros(start);
            start=Clock::now();
            row[20]=service.sum(17);
            row[8]=micros(start);
            start=Clock::now();
            row[21]=service.sum(17,true);
            row[9]=micros(start);
            if (shot%2) quick();
        }
    } catch (...) { return 1; }
    return 0;
}

#include "online.h"
#include "layer_profile.h"
#include "compete.h"
#include "receipt.h"
