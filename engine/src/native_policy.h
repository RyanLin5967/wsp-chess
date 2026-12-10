#pragma once
#include "policy_features.h"
#include "position.h"
#include <fstream>
#include <string>
#include <vector>

namespace Stockfish::WspPolicy {
using Context=WspAction::Context;
inline std::vector<int16_t> weights;
inline bool ready() { return weights.size()==WspAction::Weights; }
inline bool load(const std::string& path,std::string& reason) {
    if(path.empty()) { weights.clear(); return true; }
    std::ifstream src(path,std::ios::binary);
    char magic[8]; uint32_t header[4];
    if(!src.read(magic,8) || std::string(magic,8)!="WSPPOL01" || !src.read(reinterpret_cast<char*>(header),sizeof(header))
       || header[0]!=1 || header[1]!=WspAction::Weights || header[2]!=256) { reason="invalid WSP policy schema"; return false; }
    std::vector<int16_t> candidate(WspAction::Weights);
    if(!src.read(reinterpret_cast<char*>(candidate.data()),candidate.size()*2) || src.peek()!=std::char_traits<char>::eof()){
        reason="invalid WSP policy size"; return false;
    }
    uint32_t check=2166136261u;
    auto bytes=reinterpret_cast<const unsigned char*>(candidate.data());
    for(size_t i=0;i<candidate.size()*2;++i) check=(check^bytes[i])*16777619u;
    if(check!=header[3]) { reason="WSP policy checksum mismatch"; return false; }
    weights.swap(candidate);
    return true;
}
inline Context prepare(const Position& pos) {
    Color us=pos.side_to_move();
    return WspAction::context(us==WHITE,int(pos.square<KING>(us)),int(pos.square<KING>(~us)),
                              popcount(pos.pieces()),pos.pieces(us,PAWN),pos.pieces(~us,PAWN));
}
inline int logit(const Context& ctx,const Position& pos,Move m) {
    if(!ready()) return 0;
    const Color us=pos.side_to_move();
    const bool castle=m.type_of()==CASTLING;
    const auto from=m.from_sq(),rawTo=m.to_sq();
    const auto to=castle?relative_square(us,rawTo>from?SQ_G1:SQ_C1):rawTo;
    if(from==to) return 0; // Standard-chess policy does not contain a stationary Chess960 king move.
    const int captured=castle?0:m.type_of()==EN_PASSANT?int(PAWN):int(type_of(pos.piece_on(to)));
    const int promo=m.type_of()==PROMOTION?int(m.promotion_type())-1:0;
    int score=0;
    auto at=[&](int s){
        Piece unit=pos.piece_on(Square(s));
        return unit==NO_PIECE?0:int(type_of(unit))+(color_of(unit)==us?0:6);
    };
    WspAction::encode(ctx,from,to,int(type_of(pos.piece_on(from))),captured,promo,castle,at,
                     [&](int j,int v){score+=weights[WspAction::Offset[j]+v];});
    return score;
}
}
