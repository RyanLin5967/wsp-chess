#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace WspAction {
constexpr int Slots = 24;
constexpr std::array<int, Slots> Size = {4096,24576,1536,6144,6144,420,6144,6144,
  12096,12096,12096,12096,12096,12096,12096,12096,18816,18816,18816,18816,6144,1536,13824,2688};
constexpr auto offsets() {
    std::array<int,Slots+1> o{};
    for (int j=0;j<Slots;++j) o[j+1]=o[j]+Size[j];
    return o;
}
constexpr auto Offset=offsets();
constexpr int Weights=Offset[Slots];
constexpr int zone(int s) { return ((s>>4)<<2) + ((s&7)>>1); }

struct Context {
    int flip,ourKingZone,theirKingZone,phase;
    uint64_t ourPawnAttacks,theirPawnAttacks;
};

inline uint64_t pawnAttacks(uint64_t pawns,bool white) {
    constexpr uint64_t fileA=0x0101010101010101ULL, fileH=fileA<<7;
    return white ? ((pawns & ~fileA)<<7)|((pawns & ~fileH)<<9)
                 : ((pawns & ~fileH)>>7)|((pawns & ~fileA)>>9);
}

inline Context context(bool white,int ownKing,int enemyKing,int nPieces,uint64_t ownPawns,uint64_t enemyPawns) {
    int flip=(white?0:56)^((ownKing&7)>=4?7:0);
    return {flip,zone(ownKing^flip),zone(enemyKing^flip),std::min(3,(nPieces-2)/8),
            pawnAttacks(ownPawns,white),pawnAttacks(enemyPawns,!white)};
}

constexpr auto neighbors() {
    std::array<std::array<int8_t,8>,64> n{};
    constexpr int df[]={0,0,1,-1,1,-1,1,-1},dr[]={1,-1,0,0,1,-1,-1,1};
    for(int s=0;s<64;++s) for(int j=0;j<8;++j) {
        int f=(s&7)+df[j],r=(s>>3)+dr[j];
        n[s][j]=(f<0||f>7||r<0||r>7)?-1:8*r+f;
    }
    return n;
}
constexpr auto Neighbors=neighbors();

// at(s) supplies the pre-move occupant: 0 empty, 1..6 own P..K, 7..12 enemy P..K.
template<class At,class Emit>
inline void encode(const Context& c,int from,int to,int piece,int captured,int promo,bool castle,At at,Emit emit) {
    int f=from^c.flip,t=to^c.flip,p=piece-1,z=zone(t),geom=64*f+t;
    int dx=(t&7)-(f&7),dy=(t>>3)-(f>>3);
    int dir=3*((dy>0)-(dy<0)+1)+((dx>0)-(dx<0)+1);
    int distance=std::min(3,std::max(std::abs(dx),std::abs(dy))-1);
    unsigned threat=((c.ourPawnAttacks>>from)&1u)|(((c.theirPawnAttacks>>from)&1u)<<1)
                   |(((c.ourPawnAttacks>>to)&1u)<<2)|(((c.theirPawnAttacks>>to)&1u)<<3);
    emit(0,geom); emit(1,p*4096+geom); emit(2,(64*p+t)*4+c.phase);
    emit(3,(64*p+t)*16+c.theirKingZone); emit(4,(64*p+t)*16+c.ourKingZone);
    emit(5,((p*7+captured)*5+promo)*2+int(castle));
    emit(6,(64*p+t)*16+threat); emit(7,((16*p+zone(f))*16+z)*4+c.phase);
    int around[8];
    for(int k=0;k<8;++k) {
        int sq=Neighbors[t][k];
        around[k]=sq<0?13:at(sq^c.flip);
        emit(8+k,((p*9+dir)*16+z)*14+around[k]);
    }
    for(int k=0;k<4;++k) emit(16+k,((p*16+z)*14+around[2*k])*14+around[2*k+1]);
    emit(20,(p*64+f)*16+c.theirKingZone); emit(21,(p*64+t)*4+distance);
    emit(22,(((p*9+dir)*4+distance)*4+c.phase)*16+threat); emit(23,(p*64+t)*7+captured);
}

} // namespace WspAction
