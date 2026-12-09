#!/bin/sh
# summarize exp256 output: config, tok/s, tok/fwd, verify ms, draft, hit, cpu wait
awk '/=== run/{sub(/=== run: /,""); sub(/ 下午.*| 上午.*/,""); c=$0} /decode/{match($0,/\(([0-9.]+) tok\/s\)/,a); match($0,/([0-9.]+) tok\/forward/,b); match($0,/T=1..4 ([0-9.\/]+)/,v); match($0,/draft ([0-9.]+) ms/,d); match($0,/cache hit ([0-9.]+)%/,h); match($0,/cpu wait ([0-9.]+)/,w); printf "%-60s %6s tok/s %s t/f verify %s draft %s hit %s cpuw %s\n", c, a[1], b[1], v[1], d[1], h[1], w[1]}' "$1"
