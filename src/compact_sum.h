#pragma once
#include "resident_region.h"

struct CompactSum {
    using Mask=unsigned __int128;
    static int first(Mask value) {
        uint64_t low=value;
        return low?std::countr_zero(low):64+std::countr_zero(uint64_t(value>>64));
    }
    static bool parity(Mask value) {
        return std::popcount(uint64_t(value)^uint64_t(value>>64))&1;
    }
    Mask dependency[128],basis[128],column[128];
    int finish[128],offset[128];
    unsigned flags[128];
    std::vector<int> index,degree,order;
    std::vector<double> odds;
    std::vector<double> even,odd;
    int updates=0;
    CompactSum(int detectors,int faults,const double* weights):index(detectors,-1),degree(faults),odds(faults),
        even(65536),odd(65536) {
        for (int edge=0;edge<faults;++edge) odds[edge]=std::exp(-weights[edge]);
    }

    double evaluate(ResidentRegion& model,const std::vector<int>& chosen,const std::vector<int>& anchor) {
        order.clear();
        int count=0;
        for (int edge:chosen) for (int item=model.offsets[edge];item<model.offsets[edge+1];++item) {
            int node=model.rows[item];
            if (index[node]>=0) continue;
            index[node]=count++;
            model.active.push_back(node);
            for (int incident:model.incident[node]) {
                if (!degree[incident]++) model.nearby.push_back(incident);
                if (degree[incident]==model.offsets[incident+1]-model.offsets[incident]) order.push_back(incident);
            }
        }
        for (int edge:model.nearby) degree[edge]=0;
        model.nearby.clear();
        for (int edge:anchor) model.base[edge]=1;
        std::sort(order.begin(),order.end(),[&](int left,int right){
            int end_left=model.rows[model.offsets[left+1]-1],end_right=model.rows[model.offsets[right+1]-1];
            return end_left==end_right?left<right:end_left<end_right;
        });
        updates=0;
        double result=(count<=128 && order.size()<=128)?sum(model,count):model.solver.run(order,model.base,65536);
        for (int node:model.active) index[node]=-1;
        model.active.clear();
        for (int edge:anchor) model.base[edge]=0;
        return result;
    }

    double sum(ResidentRegion& model,int count) {
        int length=order.size();
        std::fill_n(column,count,Mask(0));
        std::fill_n(basis,length,Mask(0));
        std::fill_n(finish,length,-1);
        Mask logical=0,relevant=0,starts=0;
        int last=-1;
        for (int pos=0;pos<length;++pos) {
            int edge=order[pos];
            Mask key=Mask(1)<<pos,checks=0;
            if (model.solver.obs[edge]) logical|=key;
            for (int item=model.offsets[edge];item<model.offsets[edge+1];++item)
                checks|=Mask(1)<<index[model.rows[item]];
            while (checks) {
                int row=first(checks);
                if (!column[row]) {
                    column[row]=checks;
                    dependency[row]=key;
                    break;
                }
                checks^=column[row];
                key^=dependency[row];
            }
            if (checks) continue;
            while (basis[first(key)]) key^=basis[first(key)];
            int begin=first(key);
            basis[begin]=key;
            starts|=Mask(1)<<begin;
            finish[pos]=begin;
            if (parity(logical&key)) {
                relevant|=key;
                last=std::max(last,begin);
            }
        }
        if (last<0) return INFINITY;
        Mask previous=0;
        while (relevant!=previous) {
            previous=relevant;
            for (Mask scan=starts;scan;scan&=scan-1) {
                Mask key=basis[first(scan)];
                if (key&relevant) relevant|=key;
            }
        }
        Mask live=0;
        int bound=0;
        for (Mask scan=relevant;scan;scan&=scan-1) {
            int pos=first(scan);
            Mask tag=Mask(1)<<pos;
            if (basis[pos]) live|=tag;
            int width=0;
            flags[pos]=0;
            offset[pos]=-1;
            for (Mask nodes=live;nodes;nodes&=nodes-1) {
                int owner=first(nodes);
                if (width>=16) return NAN;
                if (basis[owner]&tag) flags[pos]|=1u<<width;
                if (finish[pos]==owner) offset[pos]=width;
                ++width;
            }
            bound+=1<<width;
            if (bound>65536) return NAN;
            if (offset[pos]>=0) live^=Mask(1)<<finish[pos];
        }
        even[0]=1.;
        odd[0]=0.;
        unsigned size=1;
        for (Mask scan=relevant;scan;scan&=scan-1) {
            int pos=first(scan);
            if (basis[pos]) {
                bool toggle=parity(logical&basis[pos]);
                std::copy_n(toggle?odd.data():even.data(),size,even.data()+size);
                std::copy_n(toggle?even.data():odd.data(),size,odd.data()+size);
                size*=2;
            }
            int edge=order[pos];
            updates+=size;
            double scale=0.;
            for (unsigned state=0;state<size;++state) {
                if ((std::popcount(state&flags[pos])&1)^model.base[edge]) {
                    even[state]*=odds[edge];
                    odd[state]*=odds[edge];
                }
                scale=std::max({scale,even[state],odd[state]});
            }
            if (offset[pos]>=0) {
                unsigned bit=1u<<offset[pos];
                size/=2;
                bool positive=true,negative=true;
                for (unsigned state=0;state<size;++state) {
                    unsigned left=(state&(bit-1))+2*(state&~(bit-1));
                    even[state]=even[left]+even[left+bit];
                    odd[state]=odd[left]+odd[left+bit];
                    positive&=even[state]-odd[state]>1e-10*(even[state]+odd[state]);
                    negative&=odd[state]-even[state]>1e-10*(even[state]+odd[state]);
                }
                if (pos>=last && (positive || negative)) return positive?1.:-1.;
            }
            if (scale<1e-50 || scale>1e50) for (unsigned state=0;state<size;++state) {
                even[state]/=scale;
                odd[state]/=scale;
            }
        }
        if (size!=1) throw std::logic_error("residual state");
        return even[0]<odd[0]?-1.:1.;
    }
};
