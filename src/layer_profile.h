#pragma once

inline PassList layer_members(int detectors,int edges,const int* const* params,const int* colors,
    const double* single,const double* saving) {
    PassList assembly;
    for (int index=0;index<100;++index) {
        auto settings=params+8*(index+2);
        assembly.push_back(std::make_unique<ResidentPass>(detectors,edges,settings[0],settings[1],settings[2],
            settings[3],settings[4],settings[5],settings[6],settings[7],colors,single,saving,true));
    }
    return assembly;
}

extern "C" __declspec(dllexport) int layer_profile(int detectors,int edges,int faults,int shots,int stride,
    const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* mapping,
    const int* colors,const double* single,const double* saving,const int* const* params,const uint8_t* records,
    double* output,double* progress) {
    try {
        Stream active(detectors,edges,faults,offsets,rows,obs,weights,mapping,colors,single,saving,params);
        auto assembly=layer_members(detectors,edges,params,colors,single,saving);
        for (int shot=0;shot<shots;++shot) {
            const auto input=records+stride*shot;
            auto result=output+shot*12;
            auto stage=progress+shot*300;
            auto layered=[&](){
                auto start=Clock::now();
                active.read(input);
                int votes=0;
                int best=0;
                double lowest=std::numeric_limits<double>::infinity();
                for (int index=0;index<100;++index) {
                    double score;
                    int vote=assembly[index]->predict(active.syndrome.data(),active.syndrome.data()+active.observed,
                        &score,nullptr,nullptr,0);
                    votes+=vote;
                    if (score<lowest) {
                        lowest=score;
                        best=vote;
                    }
                    stage[index*3+1]=vote;
                    stage[index*3+2]=score;
                    stage[index*3]=micros(start);
                    if (index==3 && (votes==0 || votes==4)) break;
                }
                result[9]=best;
                result[10]=micros(start);
                result[11]=votes;
            };
            auto expand=[&](int count,int offset){
                auto start=Clock::now();
                active.read(input);
                active.extend(1,2);
                result[offset]=micros(start);
                active.extend(0,1);
                active.extend(2,count);
                double odds=active.sum(count);
                result[offset+1]=active.primary^(odds<0.);
                result[offset+2]=micros(start);
            };
            auto single=[&](){
                auto start=Clock::now();
                active.read(input);
                result[6]=active.fast();
                result[7]=micros(start);
            };
            for (int position=0;position<4;++position) {
                switch ((position+shot)%4) {
                    case 0: layered(); break;
                    case 1: expand(5,0); break;
                    case 2: expand(17,3); break;
                    case 3: single(); break;
                }
            }
            result[8]=active.primary;
        }
    } catch (...) { return 1; }
    return 0;
}
