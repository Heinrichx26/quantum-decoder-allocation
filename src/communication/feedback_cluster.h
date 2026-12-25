#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

struct FaultIndex {
    struct Entry {std::array<uint16_t,4> inside; double weight;};
    int count;
    std::vector<int> offsets;
    std::vector<Entry> entries;
    FaultIndex(int detectors,int faults,const int* starts,const int* rows,const uint8_t* obs,const double* costs,int order=2)
            :count(detectors),offsets(detectors*detectors+1) {
        std::vector<std::vector<Entry>> bins(count*count);
        auto add=[&](const int* nodes,int length,double weight) {
            if (length<1 || length>6) throw std::invalid_argument("fault support");
            Entry item{{},weight};
            for (int index=1;index<length-1;++index) item.inside[index-1]=nodes[index]+1;
            bins[nodes[0]*count+nodes[length-1]].push_back(item);
        };
        std::vector<std::vector<int>> incident(count);
        std::vector<double> odds(faults);
        std::vector<int> seen(faults,-1);
        for (int index=0;index<faults;++index) {
            auto begin=rows+starts[index],end=rows+starts[index+1];
            if (begin>=end || end-begin>4 || *begin<0 || end[-1]>=count || !std::is_sorted(begin,end))
                throw std::invalid_argument("detector column");
            odds[index]=(obs[index]?-1.:1.)*std::exp(-costs[index]);
            add(begin,int(end-begin),odds[index]);
            if (order==1) continue;
            for (auto node=begin;node<end;++node) {
                auto& list=incident[*node];
                for (int other:list) {
                    if (seen[other]==index) continue;
                    seen[other]=index;
                    int support[8];
                    auto last=std::set_symmetric_difference(begin,end,rows+starts[other],rows+starts[other+1],support);
                    add(support,int(last-support),odds[index]*odds[other]);
                }
                list.push_back(index);
            }
        }
        for (int index=0;index<count*count;++index) {
            auto& group=bins[index];
            std::sort(group.begin(),group.end(),[](const auto& left,const auto& right){return left.inside<right.inside;});
            for (const auto& item:group) {
                if (int(entries.size())>offsets[index] && item.inside==entries.back().inside) entries.back().weight+=item.weight;
                else entries.push_back(item);
            }
            offsets[index+1]=int(entries.size());
        }
    }
};

struct CoverSum {
    using Mask=uint64_t;
    struct Arc {Mask mask; double weight;};
    struct Bound {double center,radius,mass;};
    struct Cache {Mask key; Bound value; unsigned epoch;};
    std::vector<Mask> address;
    std::vector<Arc> arcs;
    std::vector<Cache> cache;
    int start[65],limit=0,visited=0;
    double scale[64],dropped[64],price[64];
    unsigned epoch=0;
    Bound value{};
    CoverSum():cache(4096) {arcs.reserve(1024);}
    bool gather(const FaultIndex& graph,const int* active,int size) {
        address.resize(graph.count+1);
        arcs.clear();
        std::vector<std::vector<Arc>> branches(size);
        for (int pos=0;pos<size;++pos) address[active[pos]+1]=Mask(1)<<pos;
        Mask covered=0;
        for (int pos=0;pos<size;++pos) {
            int row=active[pos]*graph.count;
            for (int dest=pos;dest<size;++dest) {
                int key=row+active[dest];
                for (int item=graph.offsets[key];item<graph.offsets[key+1];++item) {
                    const auto& entry=graph.entries[item];
                    Mask mask=(Mask(1)<<pos)|(Mask(1)<<dest);
                    for (int label:entry.inside) {
                        if (!label) break;
                        if (!address[label]) {mask=0;break;}
                        mask|=address[label];
                    }
                    if (mask && entry.weight!=0.) {
                        covered|=mask;
                        branches[std::countr_zero(mask)].push_back({mask,entry.weight});
                    }
                }
            }
        }
        for (int pos=0;pos<size;++pos) {
            start[pos]=int(arcs.size());
            arcs.insert(arcs.end(),branches[pos].begin(),branches[pos].end());
        }
        start[size]=int(arcs.size());
        for (int pos=0;pos<size;++pos) address[active[pos]+1]=0;
        return covered==(Mask(1)<<size)-1;
    }
    static double product(Mask mask,const double* factors) {
        double result=1.;
        for (;mask;mask&=mask-1) result*=factors[std::countr_zero(mask)];
        return result;
    }
    void prepare(int size,double cutoff) {
        for (int pos=size-1;pos>=0;--pos) {
            double total=0.,strongest=1.e-16;
            for (int index=start[pos];index<start[pos+1];++index) {
                const auto& arc=arcs[index];
                Mask tail=arc.mask&(arc.mask-1);
                double weight=std::abs(arc.weight);
                total+=weight*product(tail,scale);
                strongest=std::max(strongest,weight*product(tail,price));
            }
            scale[pos]=total>0.?1./total:1.;
            price[pos]=1./strongest;
        }
        for (int pos=0;pos<size;++pos) {
            dropped[pos]=0.;
            double largest=-1.;
            int pivot=start[pos];
            for (int index=start[pos];index<start[pos+1];++index) {
                auto& arc=arcs[index];
                double rank=std::abs(arc.weight)*product(arc.mask,price);
                arc.weight*=product(arc.mask,scale);
                if (rank>largest) {largest=rank;pivot=index;}
                if (rank<cutoff) {dropped[pos]+=std::abs(arc.weight);arc.weight=0.;}
            }
            if (largest>=0.) std::swap(arcs[start[pos]],arcs[pivot]);
        }
    }
    Bound sum(Mask mask) {
        if (!mask) return {1.,0.,1.};
        auto& entry=cache[(mask*11400714819323198485ull)>>52];
        if (entry.epoch==epoch && entry.key==mask) return entry.value;
        if (visited>=limit) return {0.,1.,0.};
        ++visited;
        int pos=std::countr_zero(mask);
        Bound result{0.,dropped[pos],0.};
        for (int index=start[pos];index<start[pos+1];++index) {
            const auto& arc=arcs[index];
            if ((arc.mask&mask)!=arc.mask || !arc.weight) continue;
            auto child=sum(mask^arc.mask);
            result.center+=arc.weight*child.center;
            result.radius+=std::abs(arc.weight)*child.radius;
            result.mass+=std::abs(arc.weight)*child.mass;
        }
        entry={mask,result,epoch};
        return result;
    }
    int evaluate(const FaultIndex& graph,const int* active,int size,int budget,double cutoff) {
        value={0.,1.,0.};
        visited=0;
        limit=budget;
        if (size>=64 || !gather(graph,active,size)) return -1;
        prepare(size,cutoff);
        if (!++epoch) {for (auto& entry:cache) entry.epoch=0;++epoch;}
        value=sum((Mask(1)<<size)-1);
        return value.center==0.?-1:int(value.center<0.);
    }
};
