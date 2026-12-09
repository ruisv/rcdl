# rknpu-rcdl

[中文](README.zh.md)

Rockchip's rknpu NPU kernel driver (0.9.8, GPL-2.0), with RCDL's fixes and
additions, built as a loadable module (`rknpu_rcdl.ko`) that takes the NPU
over from the driver the board booted with and gives it back. RCDL's open
runtime and Rockchip's librknnrt both run on it unchanged.

- Changes: the power-up state (SRAM read margin, clock) set again at every
  power-up without the vendor's devfreq, so the NPU powers off when idle; a
  safe hand-over with the kernel's own driver; job timeouts in the right
  unit; IOVA allocation that does not run dry; optional DMA and CPU-latency
  settings. Every change is marked `rcdl:` in the source.
- For: Rockchip BSP 6.1 kernels with rknpu 0.9.8, RK3588 / RK3588S (verified
  on a 6.1.118 kernel with the driver built in and a 6.1.141 kernel with it
  as a module). Not for mainline kernels.

```bash
make -f Makefile.rcdl [KDIR=<the running kernel's headers>]
./npu-swap.sh take        # this module drives the NPU (once per boot)
./npu-swap.sh back        # the kernel's driver again

./npu-install.sh install  # or: this module drives the NPU from every boot on
./npu-install.sh status   # uninstall | disable | enable | rearm
```

Never unbind or bind the NPU through sysfs. The full guide — building,
loading rules, parameters, how the power-up works, limitations,
troubleshooting and how it was validated — is
[docs/NPU_DRIVER.md](../../docs/NPU_DRIVER.md).

Licence: GPL-2.0 ([COPYING](COPYING)), like the vendor source; the vendor's
copyright notices are kept in every file. The rest of RCDL is Apache-2.0.
