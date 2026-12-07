// Fiber runtime for the MSL host shim: runs a Metal-style dispatch (grid of threadgroups x threads) on the CPU.
// Threadgroups are spread over a persistent pool of OS worker threads; inside a threadgroup every GPU thread is a
// cooperative fiber, scheduled round-robin, switching only at barriers / simd collectives.
#include "shim_runtime.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <ucontext.h>
#endif

namespace {

constexpr int kMaxThreads = 1024;
constexpr size_t kStack = 128 * 1024;

struct Scope {
    int live = 0;
    int arrived = 0;
    uint64_t gen = 0;
};

struct Slot {
    bool done = false;
    bool waiting = false;
    int wscope = 0;  // -1 = threadgroup, s >= 0 = simdgroup s
    uint64_t wgen = 0;
};

struct Fiber {
#ifdef _WIN32
    void* h = nullptr;
#else
    ucontext_t ctx;
    char* stack = nullptr;
#endif
};

struct Worker;
thread_local Worker* tl_worker = nullptr;

struct Worker {
#ifdef _WIN32
    void* sched = nullptr;
#else
    ucontext_t sched;
#endif
    std::vector<Fiber> fibers;
    std::vector<Slot> slots;
    Scope tg;
    std::vector<Scope> sg;
    std::vector<uint64_t> xbuf, xstamp;  // [sg][32]
    int n = 0;
    int cur = 0;
    const mobshim::Launch* launch = nullptr;
    uint3 tgpig{};
    void* shm = nullptr;
    std::vector<uint8_t> shm_store;

    void switch_to_fiber(int i) {
        cur = i;
#ifdef _WIN32
        SwitchToFiber(fibers[i].h);
#else
        swapcontext(&sched, &fibers[i].ctx);
#endif
    }
    void yield() {
#ifdef _WIN32
        SwitchToFiber(sched);
#else
        swapcontext(&fibers[cur].ctx, &sched);
#endif
    }
    Scope& scope(int id) { return id < 0 ? tg : sg[id]; }

    void barrier(int id) {
        Scope& s = scope(id);
        uint64_t g = s.gen;
        if (++s.arrived == s.live) {
            s.arrived = 0;
            s.gen++;
            return;
        }
        Slot& me = slots[cur];
        me.waiting = true;
        me.wscope = id;
        me.wgen = g;
        while (s.gen == g) yield();
        me.waiting = false;
    }

    void finish_scope(Scope& s) {
        s.live--;
        if (s.arrived > 0 && s.arrived == s.live) {
            s.arrived = 0;
            s.gen++;
        }
    }

    void run_body() {
        const mobshim::Launch& L = *launch;
        const int tid = cur;
        mobshim::Thread th;
        th.tgpig = tgpig;
        th.ntg = uint3{L.tg[0], L.tg[1], L.tg[2]};
        th.tpitg = uint3{(uint)(tid % L.tg[0]), (uint)((tid / L.tg[0]) % L.tg[1]), (uint)(tid / (L.tg[0] * L.tg[1]))};
        th.tiisg = (ushort)(tid % 32);
        th.sgitg = (ushort)(tid / 32);
        L.body(th, shm, L.user);
        // finished: leave both scopes
        Slot& me = slots[tid];
        me.done = true;
        finish_scope(tg);
        finish_scope(sg[tid / 32]);
    }

#ifdef _WIN32
    static void WINAPI fiber_main(void* p) {
        Worker* w = (Worker*)p;
        for (;;) {
            w->run_body();
            SwitchToFiber(w->sched);
        }
    }
#else
    static void fiber_main_u(unsigned lo, unsigned hi) {
        Worker* w = (Worker*)(((uintptr_t)hi << 32) | (uintptr_t)lo);
        for (;;) {
            w->run_body();
            swapcontext(&w->fibers[w->cur].ctx, &w->sched);
        }
    }
#endif

    void ensure_fibers(int count) {
#ifdef _WIN32
        if (!sched) sched = ConvertThreadToFiber(nullptr);
#endif
        while ((int)fibers.size() < count) {
            fibers.emplace_back();
            Fiber& f = fibers.back();
#ifdef _WIN32
            f.h = CreateFiberEx(16 * 1024, kStack, 0, &Worker::fiber_main, this);
            if (!f.h) {
                std::fprintf(stderr, "mobshim: CreateFiberEx failed\n");
                std::abort();
            }
#else
            f.stack = (char*)std::malloc(kStack);
            getcontext(&f.ctx);
            f.ctx.uc_stack.ss_sp = f.stack;
            f.ctx.uc_stack.ss_size = kStack;
            f.ctx.uc_link = nullptr;
            uintptr_t p = (uintptr_t)this;
            makecontext(&f.ctx, (void (*)())&Worker::fiber_main_u, 2, (unsigned)(p & 0xffffffffu), (unsigned)(p >> 32));
#endif
        }
    }

    void run_group(const mobshim::Launch& L, uint gid) {
        launch = &L;
        const uint gx = L.grid[0], gy = L.grid[1];
        tgpig = uint3{gid % gx, (gid / gx) % gy, gid / (gx * gy)};
        n = (int)(L.tg[0] * L.tg[1] * L.tg[2]);
        const int nsg = (n + 31) / 32;
        ensure_fibers(n);
        slots.assign(n, Slot{});
        tg = Scope{};
        tg.live = n;
        sg.assign(nsg, Scope{});
        for (int s = 0; s < nsg; ++s) sg[s].live = (s == nsg - 1) ? n - 32 * s : 32;
        xbuf.assign((size_t)nsg * 32, 0);
        xstamp.assign((size_t)nsg * 32, ~0ull);
        if (L.shmem) {
            if (shm_store.size() < L.shmem) shm_store.resize(L.shmem);
            std::memset(shm_store.data(), 0xFF, L.shmem);  // NaN pattern: catches reads of unwritten shared memory
            shm = shm_store.data();
        } else {
            shm = nullptr;
        }
        int alive = n;
        while (alive > 0) {
            bool progress = false;
            for (int i = 0; i < n; ++i) {
                Slot& s = slots[i];
                if (s.done) continue;
                if (s.waiting && scope(s.wscope).gen == s.wgen) continue;
                switch_to_fiber(i);
                progress = true;
                if (slots[i].done) alive--;
            }
            if (!progress) {
                std::fprintf(stderr, "mobshim: deadlock in kernel %s (group %u): barrier not reached by all threads\n",
                             L.name ? L.name : "?", gid);
                std::abort();
            }
        }
    }
};

// ---------------------------------------------------------------- persistent worker pool
struct Pool {
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    const mobshim::Launch* job = nullptr;
    uint64_t epoch = 0;
    std::atomic<uint> next{0};
    uint total = 0;
    int running = 0;
    bool quit = false;

    explicit Pool(int nt) {
        for (int i = 0; i < nt; ++i) threads.emplace_back([this] { loop(); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> g(mu);
            quit = true;
        }
        cv.notify_all();
        for (auto& t : threads) t.join();
    }
    void loop() {
        Worker* w = new Worker();
        tl_worker = w;
        uint64_t seen = 0;
        for (;;) {
            const mobshim::Launch* L;
            {
                std::unique_lock<std::mutex> g(mu);
                cv.wait(g, [&] { return quit || epoch != seen; });
                if (quit) return;
                seen = epoch;
                L = job;
            }
            for (;;) {
                uint gid = next.fetch_add(1);
                if (gid >= total) break;
                w->run_group(*L, gid);
            }
            {
                std::lock_guard<std::mutex> g(mu);
                if (--running == 0) done_cv.notify_all();
            }
        }
    }
    void run(const mobshim::Launch& L) {
        std::unique_lock<std::mutex> g(mu);
        job = &L;
        total = L.grid[0] * L.grid[1] * L.grid[2];
        next = 0;
        running = (int)threads.size();
        epoch++;
        cv.notify_all();
        done_cv.wait(g, [&] { return running == 0; });
    }
};

std::mutex g_launch_mu;
Pool* g_pool = nullptr;

}  // namespace

extern "C" void mobshim_barrier(int simd_scope) {
    Worker* w = tl_worker;
    w->barrier(simd_scope ? w->cur / 32 : -1);
}

extern "C" uint32_t mobshim_lane_id() { return (uint32_t)(tl_worker->cur % 32); }

extern "C" uint32_t mobshim_simd_exchange(uint64_t mine, uint64_t* all32) {
    Worker* w = tl_worker;
    const int s = w->cur / 32, lane = w->cur % 32;
    Scope& sc = w->sg[s];
    const uint64_t g = sc.gen;
    w->xbuf[s * 32 + lane] = mine;
    w->xstamp[s * 32 + lane] = g;
    w->barrier(s);
    uint32_t mask = 0;
    for (int i = 0; i < 32; ++i) {
        all32[i] = w->xbuf[s * 32 + i];
        if (w->xstamp[s * 32 + i] == g) mask |= 1u << i;
    }
    w->barrier(s);  // nobody republishes before everyone has read
    return mask;
}

namespace mobshim {
int workers() {
    std::lock_guard<std::mutex> g(g_launch_mu);
    if (!g_pool) {
        int nt = (int)std::thread::hardware_concurrency();
        const char* e = std::getenv("MOB_SHIM_THREADS");
        if (e) nt = std::atoi(e);
        if (nt < 1) nt = 1;
        if (nt > 64) nt = 64;
        g_pool = new Pool(nt);
    }
    return (int)g_pool->threads.size();
}
void dispatch(const Launch& L) {
    if ((int)(L.tg[0] * L.tg[1] * L.tg[2]) > kMaxThreads) {
        std::fprintf(stderr, "mobshim: threadgroup too large\n");
        std::abort();
    }
    workers();
    std::lock_guard<std::mutex> g(g_launch_mu);
    g_pool->run(L);
}
}  // namespace mobshim
