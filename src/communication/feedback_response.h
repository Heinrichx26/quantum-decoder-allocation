#pragma once
#include "feedback_post.h"

struct ResponseTable {
    static constexpr int capacity=32;
    struct Term {int edge; double weight;};
    struct Row {Term terms[capacity]; double tail;};
    int count;
    std::vector<Row> rows;
    explicit ResponseTable(const WalkModel& model):count(model.count),rows(count*(count+2)) {
        std::vector<Term> terms;
        terms.reserve(model.links.size());
        std::vector<int> candidates;
        for (int edge=0;edge<int(model.links.size());++edge) if (!model.links[edge].empty()) candidates.push_back(edge);
        for (int src=0;src<count;++src) {
            for (int dst=src+1;dst<count+2;++dst) {
                terms.clear();
                for (int edge:candidates) {
                    double weight=0.;
                    for (const auto& move:model.links[edge]) {
                        auto left=model.kernel.data()+move.left*(count+2);
                        auto right=model.kernel.data()+move.right*(count+2);
                        weight+=move.weight*(left[src]*right[dst]+right[src]*left[dst]);
                    }
                    terms.push_back({edge,weight});
                }
                auto order=[](const Term& left,const Term& right){return left.weight>right.weight;};
                if (terms.size()>capacity+1) {
                    std::nth_element(terms.begin(),terms.begin()+capacity,terms.end(),order);
                    terms.resize(capacity+1);
                }
                std::sort(terms.begin(),terms.end(),order);
                auto& row=rows[src*(count+2)+dst];
                std::copy_n(terms.begin(),std::min(capacity,int(terms.size())),row.terms);
                row.tail=terms.size()>capacity ? terms[capacity].weight : 0.;
            }
        }
    }
    const Row& get(int src,int dst) const {
        if (dst<src) std::swap(src,dst);
        return rows[src*(count+2)+dst];
    }
    void condition(RankedSum& logical,const Marginals& posterior,int length) const {
        const auto* weights=posterior.probability.data();
        auto compute=[&](int src,int dst){
            const auto& row=get(src,dst);
            double value=0.;
            for (int index=0;index<length;++index) value+=weights[row.terms[index].edge]*row.terms[index].weight;
            return value;
        };
        for (int pos=0;pos<logical.size;++pos) {
            int src=logical.node[pos];
            for (int dest=pos+1;dest<logical.size;++dest) logical.pair[pos][dest]+=compute(src,logical.node[dest]);
            double even=compute(src,count),odd=compute(src,count+1);
            logical.single[pos]+=even-odd;
            logical.mass[pos]+=even+odd;
        }
    }
};
