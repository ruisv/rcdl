# The NPU kernel driver (rknpu-rcdl)

[中文](NPU_DRIVER.zh.md)

RCDL's open NPU runtime ([NPU_RUNTIME.md](NPU_RUNTIME.md)) talks to the NPU
through a kernel driver. On Rockchip's BSP kernels that driver is Rockchip's
`rknpu` (GPL-2.0, version 0.9.8 on the boards RCDL is tested on). RCDL ships
its own build of it, **rknpu-rcdl**, in [`kernel/rknpu-rcdl`](../kernel/rknpu-rcdl):
the vendor's source with fixes and additions, as a loadable module that can
take the NPU over from the driver the board booted with and give it back.

You do not need rknpu-rcdl to use RCDL: the runtime works with the vendor's
driver as it is. Use it to run the NPU on a driver whose source you have and
can change, with the fixes below.

- [What it is](#what-it-is)
- [Compatibility](#compatibility)
- [What is changed](#what-is-changed)
- [Building](#building)
- [Loading and giving back](#loading-and-giving-back)
- [Module parameters](#module-parameters)
- [Checking it](#checking-it)
- [Power-down and power-up](#power-down-and-power-up)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [How it was validated](#how-it-was-validated)
- [Licence](#licence)

## What it is

- The source of Rockchip's rknpu driver 0.9.8 (the DRM driver of the BSP
  kernels, as published with rknn-llm's `rknpu-driver`), GPL-2.0, with every
  vendor file and copyright notice kept.
- Built as an out-of-tree module, `rknpu_rcdl.ko`, under its own platform
  driver name (`RKNPU-RCDL`), so that the kernel's own rknpu driver can stay
  registered next to it.
- The same user-space interface as the vendor driver: the DRM render node
  and its ioctls (`include/rknpu_ioctl.h`). Both RCDL's open runtime and
  Rockchip's librknnrt run on it unchanged.
- Built without the vendor's DVFS (devfreq): the NPU runs at the clock and
  voltage the board's own driver had set, and the module restores that state
  at every power-up itself ([Power-down and power-up](#power-down-and-power-up)).

## Compatibility

| | |
|---|---|
| SoC | RK3588 and RK3588S, verified. RK3576 has code paths in the vendor source; not verified. RK356x: not supported by this source. |
| Kernel | Rockchip BSP 6.1 kernels with rknpu 0.9.8's device tree bindings (`rockchip,rk3588-rknpu`). Verified on a 6.1.118 kernel with the vendor driver built in (`CONFIG_ROCKCHIP_RKNPU=y`) and a 6.1.141 kernel with it as a module (`=m`, modversions). |
| Mainline kernels | Not supported. Mainline drives the NPU with the `rocket` accel driver, a different interface; the module needs BSP-only interfaces (the Rockchip IOMMU, SCMI clocks, the NPU's OPP table). |
| User space | RCDL's open runtime; librknnrt also works on it. |

## What is changed

Every change is marked `rcdl:` in the source.

1. **Its own driver name** (`RKNPU-RCDL`), so the kernel's built-in rknpu can
   stay registered, unbound, while this module has the device.
2. **Job timeouts in the right unit.** `rknpu_job_timeout_clean` compared an
   elapsed time in microseconds with a timeout in milliseconds: a job past
   `timeout` microseconds was declared dead, and the whole NPU soft-reset, at
   the next non-blocking submit.
3. **Data-DMA outstanding limits** as parameters (`ddma_rd_os`,
   `ddma_wr_os`), written after each power-up; off by default. Nothing else
   programs that register, and a command stream cannot reach it.
4. **An optional CPU wakeup-latency request** while submits wait
   (`qos_latency_us`, `qos_hold_ms`); off by default. Set around each submit it
   made models of many segments slower (every change wakes all idle CPUs);
   held, it helped some small models a little but not reliably, so it is not
   recommended.
5. **No devfreq.** The vendor's DVFS needs a private kernel header
   (`drivers/devfreq/governor.h`) that kernel header packages do not ship.
   Its runtime-PM stubs returned `-EOPNOTSUPP`, which failed every power-up
   and the probe; they now succeed.
6. **Taking the NPU over inside the module** (`rcdl_swap.c`). Loading takes
   the device from the kernel's driver and unloading gives it back, holding
   the NPU's three power domains on through a device of its own while either
   driver lets go of the device or takes it. Never unbind or bind the NPU
   through sysfs instead: its IOMMU has no power domain in the device tree,
   the driver core resumes it (a device-link supplier) before unbinding or
   probing, and its resume reads registers with the NPU's domains off — a
   synchronous external abort that left a board hung.
7. **The probe powers off through the delayed path.** During a probe the
   driver core holds the IOMMU awake, so the vendor's direct power-off at the
   end of the probe timed out waiting for it, kept a runtime-PM reference,
   and the NPU never powered off. The probe's error paths now also detach the
   domains' virtual devices (left attached, the next driver cannot attach its
   own) and power off what was on.
8. **The power-up state, without devfreq** (`rcdl_opp.c`): the SRAM read
   margin and the clock set again at every power-up, the clock lowered before
   every power-down ([below](#power-down-and-power-up)). Without it, the first
   job after a real power-down took a board down. The NPU powers off 3 s after
   its last job, as with the vendor driver (`stay_on=0`, the default).
9. **A safe hand-over.** The module takes the NPU only once the kernel's
   driver has powered it down, and powers it off itself before giving it
   back, outside the driver release (see [Limitations](#limitations) for
   why).
10. **IOVA allocation that does not run dry.** The aligned path of
    `rknpu_iommu_dma_alloc_iova()` (the one librknnrt's large buffers take)
    called `alloc_iova()`, which does not flush the kernel's cache of freed
    ranges; after hundreds of small buffers there was no room for a large one
    until a reboot. When `alloc_iova()` finds nothing, the module now calls
    `alloc_iova_fast()` (which flushes the cache) and tries again.
11. **Address spaces of its own making.** The NPU addresses 4 GB at a time,
    and the driver keeps up to 16 address spaces (IOMMU domains), switching to
    a job's before it runs: how a model whose weights exceed 4 GB runs on one
    board. The vendor's code makes a new one with two kernel functions a module
    cannot call (`iommu_get_dma_cookie`, `iommu_setup_dma_ops`: not exported).
    The module makes an unmanaged domain instead, with an IOVA allocator of its
    own, and maps that domain's objects through the driver's own allocation
    path, never through the DMA API. Such a domain takes non-contiguous objects
    only (what RCDL's runtime and librknnrt allocate with an IOMMU). The log
    line the vendor's code writes at every switch (two a token, for a model in
    two address spaces) is a debug message here.
12. **Imported dma-bufs go to address space 0.** The exporter maps an imported
    buffer through the DMA API, into whichever address space the NPU was left
    in by the last job, while the driver counts the object as space 0's and
    unmaps it there. The module puts the NPU in space 0 for the import.
13. **Submits that are refused, not run into the ground.** A submit whose task
    buffer has no kernel mapping was a NULL dereference in the kernel (it still
    is in the vendor driver); one whose task index lies past the buffer read
    whatever lay behind it; one into an address space id out of range slept,
    uninterruptibly, three times its timeout and then counted that space's
    users below zero. All three return `EINVAL` at once.
14. **The timeout check counts from when the NPU got the job**, and reads the
    running job under the lock the interrupt takes to replace it. Counted from
    the job's creation, as the vendor's is, a job that had queued behind others
    was reset as soon as it started. A blocking job found timed out is left to
    its submitter, whom the reset wakes: the vendor's code queued its cleanup
    work, which is only initialised for non-blocking jobs.
15. **More care in the hand-over.**
    - The module refuses to take the NPU while a program has the kernel
      driver's device node open (the script checked this from user space
      only; a file opened between the check and the release is still not
      caught: load the module when nothing uses the NPU).
    - The hold on the power domains also enables the NPU's supplies
      (`rknpu`, `mem`) first, as both drivers do.
    - If the hold cannot be taken at unload, the NPU is neither powered down
      nor given back: it is left without a driver until a reboot, instead of
      letting the kernel's driver probe over domains that are off.
16. **No power-down without a rate to come back to.** When the module found no
    working clock rate at load (the kernel's driver was not running the NPU,
    or its clock was not found), it keeps the NPU powered, as with
    `stay_on=1`: a power-up it could not finish is the state the first job
    took a board down in.
17. **The probe's error path** powers off without waiting for the IOMMU (the
    wait can only time out inside a probe, and what followed it left the
    regulator and clocks on), and gives the IOMMU group's reference back.
18. **System sleep.** The system's sleep turns the NPU's power domains off
    and on again by itself, late, without the driver's power-off and power-on.
    So the suspend lowers the clock as before any power-down, and the resume
    sets the read margin and the clock again as at any power-up. Without the
    first, the power-domain code's own register accesses in the NPU took the
    kernel down while the domains came back (the vendor's devfreq did it in a
    runtime-suspend callback, which is empty here).

## Building

You need the headers (or the build tree) of the exact kernel the board runs,
and a C compiler for arm64. Build on the board itself or cross-build on
another machine.

```bash
cd kernel/rknpu-rcdl
make -f Makefile.rcdl                       # KDIR defaults to /lib/modules/$(uname -r)/build
make -f Makefile.rcdl KDIR=/path/to/headers # or name the tree
modinfo rknpu_rcdl.ko | grep vermagic       # must match: uname -r, SMP, modversions as the kernel
```

- Rockchip board images usually ship their kernel headers as a Debian package
  (often under `/boot`); unpack it with `dpkg-deb -x` and point `KDIR` at the
  `usr/src/linux-headers-*` directory inside.
- If the kernel uses `CONFIG_MODVERSIONS`, the tree must carry the
  `Module.symvers` of that exact kernel; the module then loads only if every
  symbol's CRC matches. A header package's warning that "the compiler differs
  from the one used to build the kernel" is harmless when the versions are
  close (gcc 13 against a kernel built with gcc 10 worked).
- `Makefile` and `Kconfig` are the vendor's in-tree build files, kept for
  reference; `Makefile.rcdl` and `Kbuild` drive the out-of-tree build, and
  `rcdl_module.h` is included before every file (it turns `CONFIG_PM_DEVFREQ`
  off for this build).

## From boot on

`npu-install.sh` makes rknpu-rcdl the board's NPU driver at every boot: it
installs the module for the running kernel and a systemd service
(`rcdl-npu.service`) that loads it before `basic.target`, so before every
ordinary service and login. Programs then find the NPU already driven by
rknpu-rcdl; nothing in them changes.

```bash
cd kernel/rknpu-rcdl
./npu-install.sh install                      # builds for the running kernel, installs, enables the service
./npu-install.sh install KDIR=/path/to/headers
./npu-install.sh install KO=/path/to/rknpu_rcdl.ko   # a module built elsewhere for this kernel
./npu-install.sh install opp_log=1            # module parameters, kept for every boot
sudo reboot
./npu-install.sh status                       # what drives the NPU, what is installed, what the boot logged
./npu-install.sh disable | enable             # skip it at boot, or use it again (stays installed)
./npu-install.sh uninstall                    # the kernel's driver again from the next boot
```

Run it as a normal user who may use `sudo`. It writes
`/lib/modules/<kernel>/extra/rknpu_rcdl.ko`, `/usr/local/lib/rcdl/npu-boot.sh`,
`/etc/systemd/system/rcdl-npu.service` and `/etc/default/rcdl-npu` (`ENABLE`,
`PARAMS`), and nothing else; `uninstall` removes them.

What the service does, and what it never does:

- **It never fails the boot.** If the module is missing, refuses or does not
  load, the kernel's own driver keeps the NPU and one line in the kernel log
  says why (`journalctl -k | grep rcdl-npu`).
- **A take that did not finish is not tried again.** A mark is written and
  synced before the module is loaded and removed after. If the kernel goes
  down in between, or the board hangs and is power cycled, the next boot finds
  the mark, leaves the NPU to the kernel's driver and says so. Look at
  `journalctl -k -b -1`, then `./npu-install.sh rearm`. So a module that does
  not suit a board cannot keep it from booting.
- **While the NPU changes hands an oops reboots the board** (`kernel.panic`,
  `panic_on_oops`); both settings go back to what they were right after.
- **It takes the NPU from the kernel's own driver, never from nothing.** That
  driver's clock rate and voltage are where rknpu-rcdl learns the working
  point. On a kernel with rknpu as a module (`=m`) the service loads it first
  and waits for it to bind. (Loaded with no driver on the NPU, rknpu-rcdl
  works but stays at the 200 MHz boot clock and never powers down: measured,
  and the reason the stock module is not simply blacklisted.)
- **A new kernel needs a new install**: the module is found by the running
  kernel's version. Until then the service says there is none and the
  kernel's driver stays.

The "take once per boot" rule below no longer matters in this mode: the NPU
is taken once, at boot, and kept. `npu-swap.sh back` still gives it back for
the rest of that boot.

Measured: the service takes 0.26 s of the boot on the RK3588S board (rknpu
built in) and 0.54 s on the RK3588 board (rknpu a module).

## Loading and giving back

`npu-swap.sh` loads and unloads the module, after setting the kernel to
reboot on an oops (`kernel.panic=10`, `panic_on_oops=1`,
`panic_on_rcu_stall=1`, for this boot only). It refuses to run while any
process has the NPU's DRM node open.

```bash
cd kernel/rknpu-rcdl
./npu-swap.sh test          # load with take=0: hold and release the power domains once, bind nothing, unload
./npu-swap.sh take          # load: this module drives the NPU, the kernel's driver is released
./npu-swap.sh take opp_log=1 # the same, with module parameters
./npu-swap.sh back          # unload: the kernel's driver drives the NPU again
```

Rules:

- **Take once per boot.** The kernel's own rknpu, bound again after a
  give-back, cannot power the NPU down (see [Limitations](#limitations)); a
  second `take` before a reboot is refused with a message saying so. Plan a
  session as: boot, `take`, work, `back` (or reboot).
- **The NPU must be idle** when you take it: the module waits up to 10 s for
  the kernel's driver to power it down after its last job, and refuses
  otherwise.
- **Never** `echo ... > /sys/bus/platform/drivers/RKNPU/unbind` (or `bind`)
  for the NPU, and never write the NPU device's `power/control`.
- Every step is marked in the kernel log (`rcdl-step: ...`): after a
  problem, `journalctl -k -b -1 | grep rcdl` shows how far it got.

To have the module drive the NPU at every boot, see [From boot
on](#from-boot-on) above.

## Module parameters

| Parameter | Default | Meaning |
|---|---|---|
| `take` | 1 | Take the NPU from the kernel's driver on load, give it back on removal. 0: only hold and release the power domains once, and register. |
| `stay_on` | 0 | 1 keeps the NPU powered while this module has it. 0 powers it off 3 s after the last job, as the vendor driver does. |
| `opp_log` | 0 | 1 logs the clock, voltage and read margin at every power-up (otherwise the first three). |
| `ddma_rd_os`, `ddma_wr_os` | -1 | The data DMA's outstanding read / write limits (0-255), written after each power-up; -1 leaves the hardware's value. |
| `qos_latency_us` | -1 | While submits wait, a CPU wakeup-latency limit in microseconds; -1 is off. Not recommended (see change 4). |
| `qos_hold_ms` | 5 | How long the latency limit is kept after the last submit. |
| `bypass_irq_handler`, `bypass_soft_reset` | 0 | The vendor's debugging switches. |

## Checking it

```bash
basename $(readlink -f /sys/devices/platform/fdab0000.npu/driver)   # RKNPU-RCDL
dmesg | grep rcdl
# rcdl: the built-in runs it at 1000000000 Hz, 825000 uV
# rcdl: power-up state: read margin set (4 levels, 2 grf clocks), clock scmi_clk_npu (set again)
# rcdl: powered up: 1000000000 Hz, 825000 uV, read margin 2
cat /sys/devices/platform/fdab0000.npu/power/runtime_status        # suspended when idle
sudo cat /sys/kernel/debug/pm_genpd/pm_genpd_summary | grep ^npu   # npu, nputop, npu1, npu2: off when idle
```

Then run any `.rnpu` model (`build/npu_run model.rnpu --core 0 in0.npy`) or
RCDL's test suite.

## Power-down and power-up

The vendor driver keeps three things right across a power cycle through its
DVFS code; rknpu-rcdl does the same in its own power-on and power-off
(`rcdl_opp.c`, called from `rknpu_power_on` / `rknpu_power_off`):

- **The SRAM read margin.** The NPU's OPP table in the device tree lists
  `volt-mem-read-margin` pairs (on RK3588: 855 mV → 1, 765 mV → 2, 675 mV →
  3, 495 mV → 4). At each power-up the module takes the first entry the
  supply voltage reaches and writes it to bits 4:2 of the first three
  registers of the NPU's GRF (`rockchip,grf`), with the GRF's clocks
  (`rockchip,opp-clocks`) enabled for the access. At 825 mV and at 787.5 mV
  that is margin 2.
- **The clock.** The NPU clock is an SCMI clock: the firmware programs the
  NPU's PVTPLL when its rate is set. Before each power-down the module sets
  it to 200 MHz; after each power-up, back to the rate the kernel's driver
  ran the NPU at (read when the module took the NPU), but only if the supply
  voltage is still at least what it was then. The step down matters: the
  kernel's clock framework skips a `set_rate` to the rate it believes the
  clock already has, so without it the PLL would not be programmed again.
- **Where it is done.** In the driver's own power-on and power-off, the only
  places that switch the NPU's domains and regulator, not in runtime-PM
  callbacks: the device's runtime-PM state can lag its real power state by
  seconds, and a power-up that found it still "active" would get no resume
  callback.

## Limitations

- **One take per boot.** The kernel's rknpu powers the NPU off inside its own
  probe and release, where the driver core holds the device awake; its
  power-off then times out waiting for the IOMMU and leaves a runtime-PM
  reference and its regulator enabled. After a `back` the kernel's driver is
  in that state until a reboot, and a module that took the NPU from it could
  never power it down, so the module refuses. This is the vendor driver's
  behaviour; the module itself does not do it (change 9).
- **No DVFS.** The NPU runs at the one operating point the kernel's driver
  had set (1 GHz on the boards tested); there is no frequency scaling under
  load or temperature.
- **The kernel's own driver still comes up first.** The module does not
  replace it: it takes the NPU from it early in the boot ([From boot
  on](#from-boot-on)). For the first 5 s or so (the initramfs, the earliest
  units) the NPU is the kernel driver's.
- **No NPU SRAM, no traffic counters** for RK3588 (the vendor's offsets are
  unverified; SRAM needs a device tree change).
- **System sleep was tried on two boards, woken by the RTC only.** Both went
  through suspend-to-idle and suspend-to-RAM with the module loaded and the
  NPU's results unchanged (see the validation below). Another board, kernel
  or wake source is not covered: try it on yours where a power cycle is
  cheap, first with the kernel's `pm_test` (`devices`, then `platform`).
- **Address spaces the module makes take non-contiguous objects only**, and
  no SRAM or NBUF caches (change 11). An imported dma-buf always belongs to
  address space 0.

## Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| `insmod: ... Invalid module format` or `disagrees about version of symbol` | Built against another kernel. Rebuild against the running kernel's headers (`vermagic`, modversions CRCs). |
| `not loaded (... keeps the NPU powered ...)`, `reboot first` in dmesg | The kernel's driver was bound again after a `back` (or a job is still running). Reboot, then `take`. |
| `something has the NPU's DRM node open`, or `a program has the NPU's device node open: not taken` in dmesg | Stop the program using the NPU (`sudo fuser /dev/dri/*`). |
| `no working clock rate known: the NPU stays powered` | The kernel's driver was not running the NPU when the module loaded. It works, without power-down; to have power-down, load the module after a boot in which the kernel's driver had the NPU. |
| `power domains not held ...: the NPU is left without a driver` at unload | The module could not keep the domains on for the give-back and did not attempt it. Reboot to get the kernel's driver back. |
| `iommu still enabled` every 3 s and the NPU never suspends | A runtime-PM reference was leaked to the device (an older build, or a take from a busy driver). Reboot. |
| `rcdl: ... below the ... uV it ran at: clock left at 200000000 Hz` | The supply voltage dropped below the working point; the NPU is kept at the safe 200 MHz. Check the regulator. |
| The board stops responding during a test | The panic settings reboot it after an oops or RCU stall; a bus hang without either needs a power cycle. Read `journalctl -k -b -1 | grep rcdl`. |

## How it was validated

- From boot on: five reboots of the RK3588S board and four of the RK3588
  board, the module driving the NPU after each at the kernel driver's rate
  and voltage, powered down when idle, no warning in the kernel log; with the
  "not finished" mark left behind, the service skipped the take as designed
  and took again after `rearm`. With the NPU taken at boot, the full test
  suite passes on both runtimes on both boards, and programs that keep their
  models loaded across a suspend to idle and a suspend to RAM give unchanged
  bits.

On two boards: an RK3588S board with the vendor driver built into a 6.1.118
kernel, and an RK3588 board with it as a module of a 6.1.141 kernel (the same
source, built against each kernel).

- Every `.rnpu` build RCDL ships produced bit-identical outputs under
  rknpu-rcdl and under the vendor driver, on both boards.
- With power-down on: hundreds of jobs each started after a real power-down,
  every one with the same outputs as the vendor driver; on the RK3588S board
  722 power-ups, all at 1 GHz / 825 mV / read margin 2, including 300 jobs
  started at random times around the 3 s power-off; on the RK3588 board 531,
  all at 1 GHz / 787.5 mV / read margin 2.
- RCDL's test suites under rknpu-rcdl, on both runtimes (RCDL's own and
  librknnrt): the same results as under the vendor driver.
- No kernel warning, oops, NPU timeout or reset; after `back`, the vendor
  driver's outputs were unchanged.
- A model split over two address spaces (the second made by the module): the
  same outputs, bit for bit, as in one address space and as under the vendor
  driver, on both boards; a model of 4.2 GB of weights, which one address
  space cannot hold, on the RK3588S board.
- System sleep on the RK3588S board: three suspends to idle and two to RAM
  with the module loaded, the NPU's outputs unchanged after each, with one
  and with two address spaces.
- System sleep on both boards, with programs that stay loaded: two processes
  (one on RCDL's runtime, one on the vendor's) keep a vision model and a
  language model loaded and run them about three times a second, across a
  suspend to idle and a suspend to RAM. Every round's outputs, some 180 a
  process, are the bits of the first round; the same with the language model
  split over two address spaces, and the same under the board's own driver.
  On the RK3588 board the full test suite passes on both runtimes after six
  sleeps with the module loaded.

## Licence

`kernel/rknpu-rcdl` is GPL-2.0 ([`COPYING`](../kernel/rknpu-rcdl/COPYING)),
as the vendor driver it is built from; the vendor's copyright notices are
kept in every file. The rest of RCDL is Apache-2.0. Distributing the module
means distributing its source under the GPL.
