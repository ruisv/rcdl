#!/usr/bin/env bash
# The module takes the NPU from the built-in driver itself, holding the NPU's power domains on while it does
# (rcdl_swap.c): never unbind or bind the NPU through sysfs, that is what hung a board (README.md).
#   npu-swap.sh test          insmod take=0 (the power domains held and released once, nothing bound), then rmmod
#   npu-swap.sh take [p=v..]  insmod: ours bound, the built-in released (once per boot: README.md)
#   npu-swap.sh back          rmmod: the built-in bound again
# Every step is marked in the kernel log and synced first; after a hang: journalctl -k -b -1 | grep -E "rcdl"
set -uo pipefail
D=fdab0000.npu; here=$(cd "$(dirname "$0")" && pwd)
mark() { sudo -n sh -c "echo 'rcdl-step: $*' > /dev/kmsg"; sync; }
# An oops or an RCU stall panics, and the panic reboots in 10 s (this boot only; this kernel has no hung-task or
# soft-lockup detector, and the board no watchdog: a bus that hangs without either still needs a power cycle).
sudo -n sysctl -q kernel.panic=10 kernel.panic_on_oops=1 kernel.panic_on_rcu_stall=1
for k in panic panic_on_oops panic_on_rcu_stall; do
  [ "$(cat /proc/sys/kernel/$k 2>/dev/null)" = 0 ] || [ -z "$(cat /proc/sys/kernel/$k 2>/dev/null)" ] && { echo "kernel.$k not set: not going on"; exit 1; }
done
nodes=$(for n in /sys/class/drm/*; do if [ "$(readlink -f $n/device)" = /sys/devices/platform/$D ]; then echo /dev/dri/$(basename $n); fi; done)
if sudo -n fuser -s $nodes 2>/dev/null; then echo "something has the NPU's DRM node open: $nodes"; exit 1; fi
bound() { basename "$(readlink -f /sys/devices/platform/$D/driver 2>/dev/null)"; }
case "${1:-}" in
  test)
    mark "insmod take=0"; sudo -n insmod "$here/rknpu_rcdl.ko" take=0; mark "inserted"
    echo "driver: $(bound)"; mark "rmmod"; sudo -n rmmod rknpu_rcdl; mark "removed"; echo "driver: $(bound)" ;;
  take)
    shift; mark "insmod $*"
    if sudo -n insmod "$here/rknpu_rcdl.ko" "$@"; then mark "inserted"; else mark "insmod failed"; echo "not loaded (see the log: a built-in that keeps the NPU powered is not taken)"; fi
    echo "driver: $(bound)" ;;
  back)
    mark "rmmod"; sudo -n rmmod rknpu_rcdl; mark "removed"; echo "driver: $(bound)" ;;
  *) echo "npu-swap.sh test|take|back"; exit 2 ;;
esac
sudo -n dmesg | grep -E "rcdl|RKNPU|rknpu" | tail -8
