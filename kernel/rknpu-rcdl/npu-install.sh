#!/usr/bin/env bash
# Makes rknpu-rcdl the board's NPU driver from boot on: installs the module for the running kernel and a
# systemd service that loads it early at every boot (npu-boot.sh). Run as a normal user with sudo rights.
#   npu-install.sh install [KO=<built rknpu_rcdl.ko>] [KDIR=<kernel headers>] [param=value ...]
#                             builds the module unless KO names one; module parameters are kept for every boot
#   npu-install.sh status     what drives the NPU, what is installed, what the last boots logged
#   npu-install.sh rearm      try again at boot after a take that did not finish
#   npu-install.sh disable | enable    keep it installed, skip it at boot / use it again
#   npu-install.sh uninstall  remove everything; the kernel's driver again from the next boot
# Nothing changes for the running system until the next boot (or `sudo systemctl start rcdl-npu`).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
D=fdab0000.npu; KVER=$(uname -r)
DEST=/lib/modules/$KVER/extra/rknpu_rcdl.ko
LIB=/usr/local/lib/rcdl; UNIT=/etc/systemd/system/rcdl-npu.service; CONF=/etc/default/rcdl-npu; STATE=/var/lib/rcdl
bound() { basename "$(readlink -f /sys/devices/platform/$D/driver 2>/dev/null)" 2>/dev/null || true; }
setconf() { sudo sed -i "s|^$1=.*|$1=$2|" $CONF; }
case "${1:-}" in
  install)
    shift; ko=; kdir=; params=()
    for a in "$@"; do case "$a" in KO=*) ko=${a#KO=} ;; KDIR=*) kdir=${a#KDIR=} ;; *=*) params+=("$a") ;; *) echo "not understood: $a"; exit 2 ;; esac; done
    if [ -z "$ko" ]; then
      make -C "$here" -f Makefile.rcdl ${kdir:+KDIR=$kdir} > /dev/null
      ko=$here/rknpu_rcdl.ko
    fi
    vm=$(modinfo -F vermagic "$ko" | cut -d' ' -f1)
    [ "$vm" = "$KVER" ] || { echo "$ko is built for kernel $vm, this board runs $KVER: not installed"; exit 1; }
    sudo install -D -m 644 "$ko" "$DEST"
    sudo depmod -a
    sudo install -D -m 755 "$here/npu-boot.sh" $LIB/npu-boot.sh
    sudo install -D -m 644 "$here/rcdl-npu.service" $UNIT
    printf '# Read by rcdl-npu.service at boot.\n# ENABLE=0 leaves the NPU to the kernel own driver. PARAMS are module parameters (docs/NPU_DRIVER.md).\nENABLE=1\nPARAMS="%s"\n' "${params[*]:-}" | sudo tee $CONF > /dev/null
    sudo mkdir -p $STATE; sudo rm -f $STATE/trying $STATE/failed
    sudo systemctl daemon-reload; sudo systemctl enable -q rcdl-npu.service
    echo "installed for kernel $KVER; rknpu-rcdl takes the NPU at the next boot (now: $(bound))" ;;
  uninstall)
    sudo systemctl disable -q rcdl-npu.service 2>/dev/null || true
    sudo rm -f $UNIT $LIB/npu-boot.sh $CONF $STATE/trying $STATE/failed
    sudo rm -f /lib/modules/*/extra/rknpu_rcdl.ko
    sudo rmdir $LIB $STATE 2>/dev/null || true
    sudo depmod -a; sudo systemctl daemon-reload
    echo "removed; the kernel's driver drives the NPU from the next boot (now: $(bound))" ;;
  rearm)
    sudo rm -f $STATE/trying $STATE/failed; echo "the take is tried again at the next boot" ;;
  disable) setconf ENABLE 0; echo "skipped at boot from now on (still installed)" ;;
  enable) setconf ENABLE 1; echo "used at boot again" ;;
  status)
    echo "NPU driver now:   $(bound)"
    echo "module installed: $([ -e "$DEST" ] && echo "$DEST" || echo "none for kernel $KVER")"
    echo "boot service:     $([ -e $UNIT ] && systemctl is-enabled rcdl-npu.service 2>/dev/null || echo not installed)"
    [ -r $CONF ] && grep -E '^(ENABLE|PARAMS)=' $CONF | sed 's/^/                  /'
    [ -e $STATE/failed ] && echo "a take did not finish ($(sudo cat $STATE/failed)): not tried at boot until 'rearm'"
    sudo journalctl -k -b 0 --no-pager 2>/dev/null | grep -E "rcdl-npu:" | tail -3 | sed 's/^/  /' || true ;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
