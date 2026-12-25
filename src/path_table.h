#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

struct PathTable {
    static constexpr int unreachable=1000000000;
    static constexpr int limit=20;
    static constexpr int visits=4096;
    int size,bits,max_nodes;
    const int *left,*right,*logical;
    std::vector<int> distance,step,side,active[2],edges,opposite;
    std::vector<int> exit_node[2],exit_cost[2],other_memo,other_choice;
    std::vector<int> memo,choice;
    std::vector<unsigned> stamps;
    unsigned generation=0;
    int cost[limit][limit],budget;
    unsigned allowed[limit];
    bool overflow=false;
    int weight=0;

    PathTable(int detectors,int graph_edges,const int* const* model,const int* colors,int span=limit,int nodes=visits):
        size(detectors+1),bits(span),max_nodes(nodes),left(model[0]),right(model[1]),logical(model[2]),
        distance(size*size,unreachable),step(size*size,-1),side(detectors,-1),
        memo(1u<<bits),choice(1u<<bits),stamps(1u<<bits) {
        if (bits>limit) throw std::invalid_argument("matching capacity");
        for (int node=0;node<detectors;++node) distance[node*size+node]=0;
        for (int edge=0;edge<graph_edges;++edge) {
            int src=left[edge],dest=right[edge]<0?detectors:right[edge];
            if (model[3][edge]<=0 || (logical[edge] && (colors[edge] || dest!=detectors))) throw std::invalid_argument("geometry");
            auto bind=[&](int start,int finish){
                if (side[start]!=-1 && side[start]!=colors[edge]) throw std::invalid_argument("color");
                side[start]=colors[edge];
                distance[start*size+finish]=model[3][edge];
                step[start*size+finish]=edge;
            };
            bind(src,dest);
            if (dest!=detectors) bind(dest,src);
        }
        for (int via=0;via<detectors;++via) for (int src=0;src<detectors;++src) {
            int partial=distance[src*size+via];
            if (partial==unreachable) continue;
            for (int dest=0;dest<size;++dest) {
                int total=partial+distance[via*size+dest];
                if (total<distance[src*size+dest]) {
                    distance[src*size+dest]=total;
                    step[src*size+dest]=step[src*size+via];
                }
            }
        }
        for (int node=0;node<detectors;++node) if (side[node]<0 || distance[node*size+detectors]>=unreachable/4)
            throw std::invalid_argument("missing boundary");
        for (int bit=0;bit<2;++bit) {
            exit_node[bit].assign(detectors,-1);
            exit_cost[bit].assign(detectors,unreachable);
        }
        for (int edge=0;edge<graph_edges;++edge) if (right[edge]<0 && !colors[edge]) {
            int node=left[edge],bit=logical[edge];
            for (int src=0;src<detectors;++src) if (!side[src]) {
                int value=distance[src*size+node]+model[3][edge];
                if (value<exit_cost[bit][src]) {
                    exit_node[bit][src]=edge;
                    exit_cost[bit][src]=value;
                }
            }
        }
        for (int node=0;node<detectors;++node) if (!side[node] && std::max(exit_cost[0][node],exit_cost[1][node])>=unreachable/64)
            throw std::invalid_argument("unreachable sector");
    }

    void reset(const int* begin,const int* end) {
        active[0].clear();
        active[1].clear();
        for (auto node=begin;node!=end;++node) active[side[*node]].push_back(*node);
        edges.clear();
        opposite.clear();
        weight=0;
        overflow=false;
    }

    int best(unsigned mask) {
        if (!mask || overflow) return 0;
        if (stamps[mask]==generation) return memo[mask];
        if (--budget<0) {
            overflow=true;
            return 0;
        }
        int node=std::countr_zero(mask);
        unsigned rest=mask&(mask-1);
        int score=best(rest)+cost[node][node];
        int match=node;
        for (unsigned avail=rest&allowed[node];avail && !overflow;avail&=avail-1) {
            int next=std::countr_zero(avail);
            int proposed=best(rest^(1u<<next))+cost[node][next];
            if (proposed<score) {
                score=proposed;
                match=next;
            }
        }
        stamps[mask]=generation;
        choice[mask]=match;
        return memo[mask]=score;
    }

    int select(int color) {
        const auto& nodes=active[color];
        int count=nodes.size();
        if (count>bits) {
            overflow=true;
            return 0;
        }
        if (!++generation) {
            std::fill(stamps.begin(),stamps.end(),0);
            ++generation;
        }
        for (int pos=count-1;pos>=0;--pos) {
            auto row=distance.data()+size*nodes[pos];
            cost[pos][pos]=row[size-1];
            allowed[pos]=0;
            for (int other=pos+1;other<count;++other) {
                int length=row[nodes[other]];
                cost[pos][other]=length;
                if (length<cost[pos][pos]+cost[other][other]) allowed[pos]|=1u<<other;
            }
        }
        unsigned mask=(1u<<count)-1;
        budget=max_nodes;
        weight+=best(mask);
        if (overflow) return 0;
        int bit=0;
        while (mask) {
            int node=std::countr_zero(mask),match=choice[mask];
            mask&=~((1u<<node)|(1u<<match));
            int src=nodes[node],dest=match==node?size-1:nodes[match];
            while (src!=dest) {
                int edge=step[src*size+dest];
                if (edge<0) throw std::logic_error("unreachable");
                bit^=logical[edge];
                edges.push_back(edge);
                src=right[edge]<0?size-1:(left[edge]^right[edge]^src);
            }
        }
        return bit;
    }

    void prepare_dual() {
        other_memo.resize(1u<<bits);
        other_choice.resize(1u<<bits);
        memo[0]=0;
        other_memo[0]=unreachable;
    }

    void both(unsigned mask) {
        if (!mask || overflow || stamps[mask]==generation) return;
        if (--budget<0) {
            overflow=true;
            return;
        }
        int node=std::countr_zero(mask),src=active[0][node];
        unsigned rest=mask&(mask-1);
        both(rest);
        if (overflow) return;
        int even=exit_cost[0][src]+memo[rest],odd=exit_cost[1][src]+memo[rest];
        int first=-1,second=-2;
        if (even>exit_cost[1][src]+other_memo[rest]) {
            even=exit_cost[1][src]+other_memo[rest];
            first=-2;
        }
        if (odd>exit_cost[0][src]+other_memo[rest]) {
            odd=exit_cost[0][src]+other_memo[rest];
            second=-1;
        }
        for (unsigned avail=rest&allowed[node];avail;avail&=avail-1) {
            int next=std::countr_zero(avail);
            unsigned reduced=rest^(1u<<next);
            both(reduced);
            if (overflow) return;
            int length=cost[node][next];
            if (length+memo[reduced]<even) {
                even=length+memo[reduced];
                first=next;
            }
            if (length+other_memo[reduced]<odd) {
                odd=length+other_memo[reduced];
                second=next;
            }
        }
        stamps[mask]=generation;
        memo[mask]=even;
        other_memo[mask]=odd;
        choice[mask]=first;
        other_choice[mask]=second;
    }

    void recover(unsigned mask,int bit,std::vector<int>& target) const {
        while (mask) {
            int node=std::countr_zero(mask);
            int match=bit?other_choice[mask]:choice[mask];
            int src=active[0][node],dest;
            mask&=mask-1;
            if (match<0) {
                int parity=-match-1;
                int edge=exit_node[parity][src];
                bit^=parity;
                dest=left[edge];
                target.push_back(edge);
            } else {
                dest=active[0][match];
                mask^=1u<<match;
            }
            while (src!=dest) {
                int edge=step[src*size+dest];
                target.push_back(edge);
                src^=left[edge]^right[edge];
            }
        }
        if (bit) throw std::logic_error("sector mismatch");
    }

    int sectors() {
        int count=active[0].size();
        if (!count) return 0;
        if (count>bits) {
            overflow=true;
            return 0;
        }
        if (!++generation) {
            std::fill(stamps.begin(),stamps.end(),0);
            ++generation;
        }
        for (int pos=0;pos<count;++pos) {
            int src=active[0][pos];
            allowed[pos]=0;
            for (int index=pos+1;index<count;++index) {
                int dest=active[0][index];
                int length=distance[src*size+dest];
                cost[pos][index]=length;
                if (length<std::min(exit_cost[0][src]+exit_cost[0][dest],exit_cost[1][src]+exit_cost[1][dest]))
                    allowed[pos]|=1u<<index;
            }
        }
        unsigned mask=(1u<<count)-1;
        budget=max_nodes;
        both(mask);
        if (overflow) return 0;
        int bit=other_memo[mask]<memo[mask];
        weight+=std::min(memo[mask],other_memo[mask]);
        recover(mask,bit,edges);
        recover(mask,1-bit,opposite);
        return bit;
    }
};
