#include "windows.cpp"

extern "C" __declspec(dllexport) int check_regions(int detectors,int edges,int faults,int shots,int stride,
    const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* project,
    const int* colors,const double* single,const double* saving,const int* const* models,const uint8_t* records,
    double* results) {
    try {
        Block core(detectors,edges,faults,offsets,rows,obs,weights,project,colors,single,saving,models,true);
        auto& primary=core.primary;
        core.region.solver.decision_only=false;
        std::vector<uint8_t> parity(detectors);
        for (int index=0;index<shots;++index) {
            auto record=records+stride*index;
            core.read(record);
            auto start=core.events.data();
            if (!primary.split(start,start+core.observed,[](int,int){},[](){return false;})) return 2;
            core.gather(2);
            bool early=core.connected.joined(core.indices);
            primary.complete();
            primary.restore();
            auto feasible=[&](const std::vector<int>& path,int expected){
                std::fill(parity.begin(),parity.end(),0);
                int bit=0;
                for (int edge:path) {
                    bit^=obs[edge];
                    for (int pos=offsets[edge];pos<offsets[edge+1];++pos) parity[rows[pos]]^=1;
                }
                for (int pos=0;pos<detectors;++pos) if (parity[pos]!=((record[pos/8]>>(pos%8))&1)) return false;
                return bit==expected;
            };
            if (!feasible(primary.plain,primary.plain_bit) || !feasible(primary.adjusted,primary.answer)) return 3;
            int64_t stats[6];
            double full=core.partition(2,false,stats);
            if (early!=(stats[2]>0) || early==std::isinf(full)) return 4;
            double actual=core.compact.evaluate(core.region,core.indices,primary.adjusted);
            if ((full<0)!=(actual<0) || std::isnan(full)!=std::isnan(actual)) return 5;
            auto row=results+9*index;
            row[0]=primary.plain_bit;
            row[1]=primary.answer;
            row[2]=primary.answer^(full<0);
            row[3]=early;
            row[4]=full;
            row[5]=stats[0];
            row[6]=stats[1];
            row[7]=stats[3];
            row[8]=stats[4];
        }
    } catch (...) {return 1;}
    return 0;
}
