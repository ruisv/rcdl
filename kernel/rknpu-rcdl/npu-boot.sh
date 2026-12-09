#!/bin/sh
# Run by rcdl-npu.service early at boot (installed by npu-install.sh): rknpu-rcdl takes the NPU from the
# kernel's own driver before anything uses it. It never fails the boot: whatever goes wrong, the kernel's
# driver keeps the NPU and the reason is in the kernel log (journalctl -k | grep rcdl-npu).
#
# A take that does not finish (the kernel went down, or the board hung and was power cycled) is not tried
# again at the next boot: the mark written before it is still there. `npu-install.sh rearm` clears it.
D=fdab0000.npu
STATE=/var/lib/rcdl
ENABLE=1
PARAMS=
[ -r /etc/default/rcdl-npu ] && . /etc/default/rcdl-npu
say() { echo "rcdl-npu: $*" > /dev/kmsg 2>/dev/null; echo "rcdl-npu: $*"; }
bound() { basename "$(readlink -f /sys/devices/platform/$D/driver 2>/dev/null)" 2>/dev/null; }

[ "$ENABLE" = 1 ] || { say "disabled in /etc/default/rcdl-npu"; exit 0; }
[ -e /sys/devices/platform/$D ] || { say "no NPU at $D on this board"; exit 0; }
[ "$(bound)" = RKNPU-RCDL ] && { say "already driving the NPU"; exit 0; }
mkdir -p $STATE
if [ -e $STATE/trying ]; then mv -f $STATE/trying $STATE/failed; sync; fi
if [ -e $STATE/failed ]; then
  say "the take at an earlier boot ($(cat $STATE/failed)) did not finish: not trying again, the kernel's driver keeps the NPU. See journalctl -k -b -1; then npu-install.sh rearm"
  exit 0
fi
KO=/lib/modules/$(uname -r)/extra/rknpu_rcdl.ko
[ -e "$KO" ] || { say "no module for kernel $(uname -r) ($KO): install it again for this kernel"; exit 0; }

# The NPU is taken from the kernel's own driver, never from nothing: that driver's clock rate and voltage
# are where rknpu-rcdl learns the working point (without them the NPU stays at its 200 MHz boot rate and
# is never powered down). Where the kernel has rknpu as a module it may not be loaded this early.
[ -n "$(bound)" ] || modprobe -q rknpu 2>/dev/null
i=0; while [ "$(bound)" != RKNPU ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i + 1)); done
[ "$(bound)" = RKNPU ] || { say "the kernel's own driver did not take the NPU in 10 s (now: $(bound)): not taken"; exit 0; }

# An oops while the NPU changes hands reboots the board instead of leaving it hung; the settings go back
# to what they were once the module is in.
old_panic=$(cat /proc/sys/kernel/panic); old_oops=$(cat /proc/sys/kernel/panic_on_oops)
echo 10 > /proc/sys/kernel/panic; echo 1 > /proc/sys/kernel/panic_on_oops
echo "$(date -u +%FT%TZ) kernel $(uname -r)" > $STATE/trying; sync
# shellcheck disable=SC2086
insmod "$KO" $PARAMS; rc=$?
echo "$old_panic" > /proc/sys/kernel/panic; echo "$old_oops" > /proc/sys/kernel/panic_on_oops
rm -f $STATE/trying; sync
if [ $rc = 0 ] && [ "$(bound)" = RKNPU-RCDL ]; then say "rknpu-rcdl drives the NPU${PARAMS:+ ($PARAMS)}"
else say "not taken (insmod returned $rc): $(bound) drives the NPU; the lines above say why"; fi
exit 0
