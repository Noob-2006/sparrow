// Host-side dispatch interface of the MSL shim runtime.
#pragma once
#include <cstdint>

#ifndef MOB_HOST_SHIM
typedef uint32_t uint;
typedef uint16_t ushort;
struct uint3 {
    uint x, y, z;
};
#endif

namespace mobshim {
struct Thread {
    uint3 tgpig, tpitg, ntg;
    ushort tiisg, sgitg;
};
typedef void (*Body)(const Thread& th, void* shm, void* user);
struct Launch {
    const char* name;
    uint grid[3];  // threadgroups per grid
    uint tg[3];    // threads per threadgroup
    uint shmem;    // threadgroup memory bytes (argument [[threadgroup(0)]])
    Body body;
    void* user;
};
void dispatch(const Launch& L);
int workers();
}  // namespace mobshim
