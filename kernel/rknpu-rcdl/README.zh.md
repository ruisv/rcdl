# rknpu-rcdl

[English](README.md)

瑞芯微 rknpu NPU 内核驱动（0.9.8，GPL-2.0）加上 RCDL 的修复与补充，编成可加载模块
（`rknpu_rcdl.ko`）：从开机时的驱动手里接管 NPU，用完交还。RCDL 的开放运行时和瑞芯微的
librknnrt 都能不经修改地跑在它上面。

- 改动：不靠厂商 devfreq，每次上电重设上电状态（SRAM 读裕量、时钟），因此 NPU 空闲时能下电；
  与内核自带驱动之间的安全交接；任务超时单位改对；IOVA 分配不再耗尽；可选的 DMA 与 CPU 延迟
  设置。源码里每处改动都标有 `rcdl:`。
- 适用：带 rknpu 0.9.8 的瑞芯微 BSP 6.1 内核，RK3588 / RK3588S（已在驱动编进内核的 6.1.118 和
  驱动为模块的 6.1.141 上验证）。不适用于主线内核。

```bash
make -f Makefile.rcdl [KDIR=<正在运行的内核的头文件>]
./npu-swap.sh take        # 由本模块驱动 NPU（每次开机一次）
./npu-swap.sh back        # 交还给内核驱动

./npu-install.sh install  # 或者：每次开机都由本模块驱动 NPU
./npu-install.sh status   # uninstall | disable | enable | rearm
```

绝不要通过 sysfs 去 unbind / bind NPU。完整指南——编译、加载规则、参数、上电原理、局限、
排错和验证情况——见 [docs/NPU_DRIVER.zh.md](../../docs/NPU_DRIVER.zh.md)。

许可证：GPL-2.0（[COPYING](COPYING)），与厂商源码一致；每个文件都保留了厂商的版权声明。
RCDL 的其余部分是 Apache-2.0。
