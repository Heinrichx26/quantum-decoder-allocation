#pragma once
#include "trellis.h"
#include "width_control.h"
#include <chrono>

struct ResidentRegion {
    const int *offsets,*rows;
    Trellis solver;
    std::vector<std::vector<int>> incident;
    std::vector<int> frequency,inside,visited,active,nearby,region;
    std::vector<uint8_t> base,covered;

    ResidentRegion(int detectors,int edges,const int* starts,const int* indices,const unsigned char* obs,const double* weights):
        offsets(starts),rows(indices),solver(detectors,offsets,rows,obs,weights),incident(detectors),frequency(edges,0),
        inside(edges,0),base(edges,0),covered(detectors,0) {
        for (int edge=0;edge<edges;++edge) for (int pos=offsets[edge];pos<offsets[edge+1];++pos) incident[rows[pos]].push_back(edge);
    }

    double evaluate(int size,int shot,int begin,int end,int mode,bool support_only,int64_t cap,const int* ptr,
                    const int* cols,bool maximize,int64_t* report) {
        double result;
        for (int member=begin;member<end;++member) {
            int pos=member*size+shot;
            for (int item=ptr[pos];item<ptr[pos+1];++item) {
                int edge=cols[item];
                if (frequency[edge]++==0) visited.push_back(edge);
                if (member==1) base[edge]=1;
            }
        }
        for (int edge:visited) if (mode>=3 || frequency[edge]!=end-begin) {
            if (support_only || !mode) region.push_back(edge);
            else for (int item=offsets[edge];item<offsets[edge+1];++item) {
                int det=rows[item];
                if (covered[det]) continue;
                covered[det]=1;
                active.push_back(det);
                for (int candidate:incident[det]) if (inside[candidate]++==0) nearby.push_back(candidate);
            }
        }
        for (int edge:nearby) {
            if (inside[edge]==offsets[edge+1]-offsets[edge] && (mode>1 || frequency[edge]!=end-begin)) region.push_back(edge);
            inside[edge]=0;
        }
        std::sort(region.begin(),region.end(),[&](int left,int right){
            int last_left=rows[offsets[left+1]-1],last_right=rows[offsets[right+1]-1];
            return last_left!=last_right?last_left<last_right:left<right;
        });
        Reduction reduction;
        if (mode>=4) {
            result=shorten(solver,region,base,frequency,end-begin,cap,(mode-4)%3,1+(mode-4)/3,reduction,maximize);
        } else result=solver.run(region,base,cap,false,maximize);
        if (report) {
            report[0]=region.size();
            report[1]=solver.rank;
            report[2]=solver.odd;
            report[3]=solver.width;
            report[4]=solver.cells;
            report[5]=solver.decision_only?solver.executed:(mode>=4?reduction.rounds:active.size());
        }
        for (int det:active) covered[det]=0;
        for (int edge:visited) {
            frequency[edge]=0;
            base[edge]=0;
        }
        active.clear();
        visited.clear();
        nearby.clear();
        region.clear();
        return result;
    }
};
