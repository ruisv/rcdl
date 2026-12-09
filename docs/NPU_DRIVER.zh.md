# NPU 内核驱动（rknpu-rcdl）

[English](NPU_DRIVER.md)

RCDL 的开放 NPU 运行时（[NPU_RUNTIME.zh.md](NPU_RUNTIME.zh.md)）通过内核驱动访问
NPU。在瑞芯微的 BSP 内核上，这个驱动是瑞芯微的 `rknpu`（GPL-2.0，RCDL 测试所用的
板子上是 0.9.8 版）。RCDL 附带了它自己的构建 **rknpu-rcdl**，在
[`kernel/rknpu-rcdl`](../kernel/rknpu-rcdl)：厂商源码加上修复与补充，做成可加载模块，
能从开机时的驱动手里接管 NPU，用完再交还。

使用 RCDL 并不需要 rknpu-rcdl：运行时在厂商驱动上原样可用。想让 NPU 跑在一个自己
有源码、能修改、并带下面这些修复的驱动上时，才用它。

- [它是什么](#它是什么)
- [适用范围](#适用范围)
- [改了什么](#改了什么)
- [编译](#编译)
- [接管与交还](#接管与交还)
- [模块参数](#模块参数)
- [如何确认](#如何确认)
- [下电与上电](#下电与上电)
- [局限](#局限)
- [排错](#排错)
- [验证情况](#验证情况)
- [许可证](#许可证)

## 它是什么

- 瑞芯微 rknpu 驱动 0.9.8 的源码（BSP 内核里的 DRM 驱动，即随 rknn-llm 的
  `rknpu-driver` 公开的那份），GPL-2.0，厂商的每个文件和版权声明都原样保留。
- 编成树外模块 `rknpu_rcdl.ko`，平台驱动名是它自己的（`RKNPU-RCDL`），因此内核自带的
  rknpu 驱动可以继续注册在旁边。
- 与厂商驱动相同的用户态接口：DRM 渲染节点及其 ioctl（`include/rknpu_ioctl.h`）。RCDL
  自己的开放运行时和瑞芯微的 librknnrt 都能不经修改地跑在它上面。
- 不带厂商的调频（devfreq）：NPU 运行在板子原驱动设好的频率和电压上，每次上电由模块
  自己恢复这一状态（见[下电与上电](#下电与上电)）。

## 适用范围

| | |
|---|---|
| 芯片 | RK3588、RK3588S 已验证。RK3576 在厂商源码里有对应代码，未验证。RK356x：本源码不支持。 |
| 内核 | 带 rknpu 0.9.8 设备树绑定（`rockchip,rk3588-rknpu`）的瑞芯微 BSP 6.1 内核。已在两种上验证：厂商驱动编进内核（`CONFIG_ROCKCHIP_RKNPU=y`）的 6.1.118，和厂商驱动是模块（`=m`，开了 modversions）的 6.1.141。 |
| 主线内核 | 不支持。主线用 `rocket` accel 驱动带 NPU，接口不同；本模块依赖只有 BSP 才有的接口（瑞芯微 IOMMU、SCMI 时钟、NPU 的 OPP 表）。 |
| 用户态 | RCDL 的开放运行时；librknnrt 也能用。 |

## 改了什么

源码里每处改动都标有 `rcdl:`。

1. **自己的驱动名**（`RKNPU-RCDL`）：本模块持有设备期间，内核自带的 rknpu 可以保持注册、
   只是不绑定。
2. **任务超时的单位改对。** `rknpu_job_timeout_clean` 拿微秒计的耗时去比毫秒计的超时：
   一个任务只要超过 `timeout` 微秒，就会在下一次非阻塞提交时被判死，并把整个 NPU 软复位。
3. **数据 DMA 的 outstanding 上限做成参数**（`ddma_rd_os`、`ddma_wr_os`），每次上电后写入；
   默认关闭。别处没有代码设置这个寄存器，命令流也够不着它。
4. **可选的 CPU 唤醒延迟请求**：提交等待期间生效（`qos_latency_us`、`qos_hold_ms`），默认
   关闭。每次提交时设置会让多段模型变慢（每次改动都会唤醒所有空闲 CPU）；常驻时对部分小
   模型略有帮助但不稳定，所以不推荐。
5. **不带 devfreq。** 厂商的调频需要一个内核私有头文件（`drivers/devfreq/governor.h`），内核
   头文件包里没有。它的 runtime-PM 桩函数原本返回 `-EOPNOTSUPP`，导致每次上电（以及
   probe）失败；现在返回成功。
6. **在模块内部接管 NPU**（`rcdl_swap.c`）。加载时从内核驱动手里拿走设备，卸载时交还；
   在任一驱动放开或拿起设备的过程中，用模块自己的一个设备把 NPU 的三个电源域保持在
   开着的状态。千万不要改用 sysfs 去 unbind / bind NPU：它的 IOMMU 在设备树里没有电源域，
   驱动核心在解绑或 probe 之前会先唤醒它（设备链接的供应方），而它的 resume 会在 NPU 电源
   域关着时读寄存器——同步外部中止，曾让一块板子卡死。
7. **probe 走延迟下电路径。** probe 期间驱动核心按住 IOMMU 不让它休眠，厂商在 probe 末尾
   直接下电时等不到 IOMMU 关闭而超时，留下一个 runtime-PM 引用，NPU 从此不再下电。probe
   的出错路径现在还会解开各电源域的虚拟设备（不解开的话，下一个驱动挂不上自己的），并把
   已经打开的关掉。
8. **不靠 devfreq 的上电状态**（`rcdl_opp.c`）：每次上电重新写 SRAM 读裕量、重设时钟，每次
   下电前先降时钟（见[下面](#下电与上电)）。没有它，真正断电后的第一个任务曾让板子崩溃。
   NPU 在最后一个任务 3 秒后下电，与厂商驱动一致（`stay_on=0`，默认）。
9. **安全的交接。** 只有当内核驱动已经让 NPU 下电时，模块才接管；交还之前，模块先在驱动
   释放流程之外自己把 NPU 下电（原因见[局限](#局限)）。
10. **IOVA 分配不再耗尽。** `rknpu_iommu_dma_alloc_iova()` 的对齐分配路径（librknnrt 的大缓冲区
    走这条）调用 `alloc_iova()`，它不会刷新内核里已释放区间的缓存；分配过几百个小缓冲区之后，
    大缓冲区就再也分配不到，直到重启。现在 `alloc_iova()` 找不到空间时，模块会调用会刷新缓存
    的 `alloc_iova_fast()` 再试一次。
11. **自己创建的地址空间。** NPU 一次寻址 4 GB，驱动最多保留 16 个地址空间（IOMMU 域），在任务
    运行前切到它所属的那个：权重超过 4 GB 的模型就是这样在一块板上运行的。厂商代码新建地址空间时
    要调用两个模块调用不到的内核函数（`iommu_get_dma_cookie`、`iommu_setup_dma_ops`，没有导出）。
    本模块改为创建一个非托管的域，配上模块自己的 IOVA 分配器，这个域里的对象只走驱动自己的分配
    路径、不经过 DMA API。这样的域只接受非连续的对象（有 IOMMU 时 RCDL 的运行时和 librknnrt 分配的
    都是这种）。厂商代码每次切换都打一行日志（模型放在两个地址空间时每个 token 两行），这里改成了
    调试信息。
12. **导入的 dma-buf 进地址空间 0。** 导出方经 DMA API 映射导入的缓冲，映射到 NPU 当时所在的地址
    空间——也就是上一个任务留下的那个——而驱动把这个对象算作地址空间 0 的，也在那里解除映射。模块
    在导入前先让 NPU 回到地址空间 0。
13. **该拒绝的提交直接拒绝。** 任务缓冲没有内核映射的提交，原先是内核里的空指针解引用（厂商驱动
    现在仍是）；任务下标超出缓冲的，会读到缓冲后面的内存；地址空间编号越界的，会不可中断地等满
    三倍超时，再把那个地址空间的使用计数减成负数。现在三种都立即返回 `EINVAL`。
14. **超时从 NPU 拿到任务时算起**，并且在中断更换任务所用的那把锁下读取正在运行的任务。厂商从任务
    创建时算起，排在别的任务后面等了很久的任务一开始运行就会被复位。发现超时的阻塞任务留给它的
    提交者处理（复位会唤醒它）：厂商代码把它的清理工作项排进队列，而这个工作项只为非阻塞任务
    初始化过。
15. **交接时更谨慎。**
    - 有程序打开着内核驱动的设备节点时，模块拒绝接管（原先只有脚本在用户态检查；检查与释放之间
      新打开的文件仍然防不住：请在没有程序使用 NPU 时加载模块）。
    - 保持电源域时，先把 NPU 的供电（`rknpu`、`mem`）也打开，与两个驱动的做法一致。
    - 卸载时如果保持不住电源域，就既不给 NPU 下电也不交还：NPU 留在没有驱动的状态直到重启，而
      不是让内核驱动在电源域关着的情况下 probe。
16. **没有可恢复的时钟频率就不下电。** 加载时没有得到工作频率（当时内核驱动没有在运行 NPU，或找
    不到它的时钟）的话，模块让 NPU 保持上电，等同于 `stay_on=1`：一次完成不了的上电，正是第一个
    任务让板子崩溃的那种状态。
17. **probe 的出错路径**下电时不再等 IOMMU（在 probe 里这个等待只会超时，超时之后的处理会让稳压器
    和时钟一直开着），并归还 IOMMU 组的引用。
18. **系统休眠。** 系统休眠会在后期自己把 NPU 的电源域关掉再打开，不经过驱动的下电和上电。所以
    挂起时像任何一次下电前那样先降时钟，唤醒时像任何一次上电那样重新写读裕量、重设时钟。少了前
    一步，电源域恢复时电源域代码自己对 NPU 寄存器的访问就会让内核崩溃（厂商的 devfreq 是在
    runtime-suspend 回调里做这件事的，而那个回调在这里是空的）。

## 编译

需要板子所运行内核的头文件（或完整编译树），以及 arm64 的 C 编译器。可以在板子上直接编，
也可以在别的机器上交叉编译。

```bash
cd kernel/rknpu-rcdl
make -f Makefile.rcdl                       # KDIR 默认是 /lib/modules/$(uname -r)/build
make -f Makefile.rcdl KDIR=/path/to/headers # 或者显式指定
modinfo rknpu_rcdl.ko | grep vermagic       # 必须与内核一致：uname -r、SMP、modversions
```

- 瑞芯微的板卡镜像通常把内核头文件做成 Debian 包附带（常在 `/boot` 下）；用
  `dpkg-deb -x` 解开，把 `KDIR` 指向里面的 `usr/src/linux-headers-*` 目录。
- 内核开了 `CONFIG_MODVERSIONS` 时，编译树必须带有这个内核本身的 `Module.symvers`；之后只有
  每个符号的 CRC 都对上，模块才能加载。头文件包提示 “the compiler differs from the one used to
  build the kernel” 时，只要版本相近就无妨（用 gcc 13 编、内核由 gcc 10 编，可以用）。
- `Makefile` 和 `Kconfig` 是厂商的树内编译文件，留作参考；树外编译由 `Makefile.rcdl` 和
  `Kbuild` 驱动，`rcdl_module.h` 会在每个文件之前被包含（它为本构建关掉
  `CONFIG_PM_DEVFREQ`）。

## 开机即用

`npu-install.sh` 让 rknpu-rcdl 在每次开机时就成为板子的 NPU 驱动：它把模块装到当前内核下，并装一个
systemd 服务（`rcdl-npu.service`），在 `basic.target` 之前加载模块，也就是在所有普通服务和登录之前。
程序启动时 NPU 已经由 rknpu-rcdl 驱动，程序本身不用改。

```bash
cd kernel/rknpu-rcdl
./npu-install.sh install                      # 为当前内核编译、安装、启用服务
./npu-install.sh install KDIR=/path/to/headers
./npu-install.sh install KO=/path/to/rknpu_rcdl.ko   # 在别处为这个内核编好的模块
./npu-install.sh install opp_log=1            # 模块参数，每次开机都带上
sudo reboot
./npu-install.sh status                       # 现在谁在驱动 NPU、装了什么、开机时记了什么
./npu-install.sh disable | enable             # 开机时跳过 / 恢复使用（保持安装）
./npu-install.sh uninstall                    # 下次开机起恢复内核自带的驱动
```

用能 `sudo` 的普通用户运行。它只写这几处：`/lib/modules/<内核>/extra/rknpu_rcdl.ko`、
`/usr/local/lib/rcdl/npu-boot.sh`、`/etc/systemd/system/rcdl-npu.service`、`/etc/default/rcdl-npu`
（`ENABLE`、`PARAMS`）；`uninstall` 把它们全部删掉。

这个服务做什么、绝不做什么：

- **绝不让开机失败。** 模块不存在、拒绝接管或加载不了时，NPU 仍由内核自带的驱动管，内核日志里有一行
  说明原因（`journalctl -k | grep rcdl-npu`）。
- **没完成的接管不会再试。** 加载模块之前先写下一个标记并落盘，加载完再删掉。中间内核挂了，或者板子
  卡死后被断电重启，下次开机看到标记就把 NPU 留给内核驱动并说明情况。先看 `journalctl -k -b -1`，再
  `./npu-install.sh rearm`。所以一个不适合某块板子的模块不会让它开不了机。
- **NPU 换手期间出现 oops 会重启板子**（`kernel.panic`、`panic_on_oops`）；换手一结束，两个设置就恢复
  原值。
- **只从内核自带的驱动手里接管，不会凭空接管。** rknpu-rcdl 的工作频率和电压是从那个驱动学来的。在
  rknpu 是模块（`=m`）的内核上，服务会先加载它并等它绑定。（NPU 上没有驱动时加载 rknpu-rcdl 也能用，
  但停在开机时的 200 MHz，而且不下电：这是实测结果，也是不直接屏蔽原模块的原因。）
- **换了内核要重新安装**：模块按当前内核版本查找。在那之前服务会说找不到模块，NPU 留给内核驱动。

这种方式下，下面“每次开机只接管一次”的规则不再碍事：NPU 在开机时接管一次并一直持有。
`npu-swap.sh back` 仍然可以在这次开机余下的时间里把它交还。

实测：这个服务在 RK3588S 板上（rknpu 编进内核）占开机时间 0.26 秒，在 RK3588 板上（rknpu 是模块）
0.54 秒。

## 接管与交还

`npu-swap.sh` 负责加载和卸载模块。它会先把内核设成出 oops 就重启（`kernel.panic=10`、
`panic_on_oops=1`、`panic_on_rcu_stall=1`，只对本次开机有效）；有进程打开着 NPU 的 DRM
节点时它拒绝执行。

```bash
cd kernel/rknpu-rcdl
./npu-swap.sh test           # 以 take=0 加载：只握住并放开一次电源域，不绑定，然后卸载
./npu-swap.sh take           # 加载：由本模块驱动 NPU，内核驱动被释放
./npu-swap.sh take opp_log=1 # 同上，带模块参数
./npu-swap.sh back           # 卸载：NPU 交还给内核驱动
```

规则：

- **每次开机只接管一次。** 内核自带的 rknpu 在交还后重新绑定时，没法让 NPU 下电（见
  [局限](#局限)）；重启之前的第二次 `take` 会被拒绝，并提示原因。一次会话按“开机、
  `take`、工作、`back`（或重启）”来安排。
- **接管时 NPU 必须空闲**：模块会等内核驱动在最后一个任务之后让 NPU 下电，最多等 10 秒，
  否则拒绝接管。
- **绝不要**对 NPU 执行 `echo ... > /sys/bus/platform/drivers/RKNPU/unbind`（或 `bind`），也不要
  写 NPU 设备的 `power/control`。
- 每一步都会在内核日志里留下标记（`rcdl-step: ...`）：出问题后，
  `journalctl -k -b -1 | grep rcdl` 能看出进行到了哪一步。

想让模块在每次开机时就驱动 NPU，见上面的[开机即用](#开机即用)。

## 模块参数

| 参数 | 默认 | 含义 |
|---|---|---|
| `take` | 1 | 加载时从内核驱动接管 NPU，卸载时交还。0：只握住并放开一次电源域，然后注册。 |
| `stay_on` | 0 | 1：本模块持有期间 NPU 一直上电。0：最后一个任务 3 秒后下电，与厂商驱动一致。 |
| `opp_log` | 0 | 1：每次上电都记录时钟、电压和读裕量（否则只记前三次）。 |
| `ddma_rd_os`、`ddma_wr_os` | -1 | 数据 DMA 的读 / 写 outstanding 上限（0-255），每次上电后写入；-1 表示保留硬件原值。 |
| `qos_latency_us` | -1 | 提交等待期间的 CPU 唤醒延迟上限（微秒）；-1 为关闭。不推荐（见改动 4）。 |
| `qos_hold_ms` | 5 | 最后一次提交后延迟上限保留多久。 |
| `bypass_irq_handler`、`bypass_soft_reset` | 0 | 厂商的调试开关。 |

## 如何确认

```bash
basename $(readlink -f /sys/devices/platform/fdab0000.npu/driver)   # RKNPU-RCDL
dmesg | grep rcdl
# rcdl: the built-in runs it at 1000000000 Hz, 825000 uV
# rcdl: power-up state: read margin set (4 levels, 2 grf clocks), clock scmi_clk_npu (set again)
# rcdl: powered up: 1000000000 Hz, 825000 uV, read margin 2
cat /sys/devices/platform/fdab0000.npu/power/runtime_status        # 空闲时为 suspended
sudo cat /sys/kernel/debug/pm_genpd/pm_genpd_summary | grep ^npu   # npu、nputop、npu1、npu2：空闲时为 off
```

然后跑任意一个 `.rnpu` 模型（`build/npu_run model.rnpu --core 0 in0.npy`），或者跑 RCDL 的测试集。

## 下电与上电

厂商驱动靠它的调频代码保证三件事在断电前后都正确；rknpu-rcdl 在自己的上电和下电里做同样
的事（`rcdl_opp.c`，由 `rknpu_power_on` / `rknpu_power_off` 调用）：

- **SRAM 读裕量。** 设备树里 NPU 的 OPP 表列出了 `volt-mem-read-margin` 对（RK3588 上：855 mV
  → 1、765 mV → 2、675 mV → 3、495 mV → 4）。每次上电，模块取供电电压能达到的第一项，写进
  NPU 的 GRF（`rockchip,grf`）前三个寄存器的第 4:2 位，访问期间打开 GRF 的时钟
  （`rockchip,opp-clocks`）。825 mV 和 787.5 mV 下都是裕量 2。
- **时钟。** NPU 时钟是 SCMI 时钟：设频率时由固件去编程 NPU 的 PVTPLL。每次下电前，模块把它
  设到 200 MHz；每次上电后，设回内核驱动当时运行 NPU 的频率（在模块接管时读取），但前提是
  供电电压仍不低于当时的值。先降一步很关键：内核的时钟框架会跳过“设成它认为时钟已经是的
  那个频率”的 `set_rate`，不先降一步，PLL 就不会被重新编程。
- **在哪里做。** 在驱动自己的上电和下电里做——这是唯一开关 NPU 电源域和稳压器的地方——
  而不是在 runtime-PM 回调里：设备的 runtime-PM 状态可能比真实电源状态滞后好几秒，若上电时
  发现它仍是 “active”，就不会触发 resume 回调。

## 局限

- **每次开机只能接管一次。** 内核自带的 rknpu 在它自己的 probe 和释放流程里给 NPU 下电，而这时
  驱动核心按住了设备；于是它的下电等不到 IOMMU 关闭而超时，留下一个 runtime-PM 引用和一个
  打开着的稳压器。`back` 之后，内核驱动就一直处于这种状态直到重启；从它手里接管的模块将永远
  无法让 NPU 下电，所以模块会拒绝接管。这是厂商驱动的行为；本模块自己不会这样（改动 9）。
- **没有调频。** NPU 运行在内核驱动设好的那一个工作点上（测试过的板子上是 1 GHz）；不随负载
  或温度调频。
- **开机时仍是内核自带的驱动先起来。** 模块不替代它，而是在开机早期从它手里接管
  （[开机即用](#开机即用)）；在那之前的约 5 秒里（initramfs、最早的几个单元）NPU 归内核驱动。
- **没有 NPU SRAM，没有流量计数**（RK3588 上厂商的偏移未经核实；SRAM 需要改设备树）。
- **系统休眠在两块板上实测过，都只用 RTC 唤醒。** 两块板加载模块后都经历了 suspend-to-idle 和
  suspend-to-RAM，NPU 的结果不变（见下面的验证情况）。别的板子、内核或唤醒源没有覆盖：请先在断电
  重启代价不大的地方在你的板子上试一次，先用内核的 `pm_test`（`devices`，再 `platform`）。
- **模块自己创建的地址空间只接受非连续的对象**，也不支持 SRAM / NBUF 缓存（改动 11）。导入的
  dma-buf 始终属于地址空间 0。

## 排错

| 现象 | 原因与处理 |
|---|---|
| `insmod: ... Invalid module format` 或 `disagrees about version of symbol` | 对着别的内核编的。用正在运行的内核的头文件重编（`vermagic`、modversions 的 CRC）。 |
| `not loaded (... keeps the NPU powered ...)`，dmesg 里有 `reboot first` | `back` 之后内核驱动又绑定过（或还有任务在跑）。重启后再 `take`。 |
| `something has the NPU's DRM node open`，或 dmesg 里有 `a program has the NPU's device node open: not taken` | 先停掉正在用 NPU 的程序（`sudo fuser /dev/dri/*`）。 |
| `no working clock rate known: the NPU stays powered` | 加载模块时内核驱动没有在运行 NPU。能用，只是不下电；想要下电，请在内核驱动持有 NPU 的那次开机里加载模块。 |
| 卸载时出现 `power domains not held ...: the NPU is left without a driver` | 模块没能在交还期间保持电源域，于是没有交还。重启即可恢复内核驱动。 |
| 每 3 秒一条 `iommu still enabled`，NPU 一直不休眠 | 设备上泄漏了一个 runtime-PM 引用（旧版本构建，或者从忙碌的驱动手里接管）。重启。 |
| `rcdl: ... below the ... uV it ran at: clock left at 200000000 Hz` | 供电电压掉到了工作点以下；NPU 被保持在安全的 200 MHz。检查稳压器。 |
| 测试中板子没了响应 | 出 oops 或 RCU stall 时，panic 设置会让它重启；两者都没有的总线挂死需要断电重启。看 `journalctl -k -b -1 | grep rcdl`。 |

## 验证情况

- 开机即用：RK3588S 板重启 5 次、RK3588 板重启 4 次，每次都由模块接管，频率和电压与内核驱动的一致，
  空闲时下电，内核日志无告警；留下“未完成”标记后重启，服务按设计跳过并在 `rearm` 后恢复。开机接管
  的状态下，两块板的全套测试在两种运行时下通过，程序加载着模型跨 suspend-to-idle 和
  suspend-to-RAM 输出逐位不变。

在两块板子上：一块 RK3588S，厂商驱动编进 6.1.118 内核；一块 RK3588，厂商驱动是 6.1.141 内核
的模块（同一份源码，分别对各自的内核编译）。

- RCDL 附带的每个 `.rnpu` 构建，在 rknpu-rcdl 和厂商驱动下输出逐位相同，两块板都是。
- 开启下电时：几百个任务都在真正断电之后才启动，每一个的输出都与厂商驱动相同；RK3588S 板上
  722 次上电，全部是 1 GHz / 825 mV / 读裕量 2，其中包括 300 个在 3 秒下电时刻附近随机启动的
  任务；RK3588 板上 531 次，全部是 1 GHz / 787.5 mV / 读裕量 2。
- 在 rknpu-rcdl 下跑 RCDL 的测试集，两种运行时（RCDL 自己的和 librknnrt）都与厂商驱动下结果
  相同。
- 没有内核 WARNING、oops、NPU 超时或复位；`back` 之后厂商驱动的输出不变。
- 拆到两个地址空间的模型（第二个由模块创建）：输出与单地址空间、与厂商驱动下逐位相同，两块板都是；
  权重 4.2 GB、一个地址空间放不下的模型在 RK3588S 板上运行。
- RK3588S 板上的系统休眠：加载模块后 3 次 suspend-to-idle、2 次 suspend-to-RAM，每次醒来 NPU 的
  输出都不变，单地址空间和双地址空间都测了。
- 两块板上、程序保持加载着的系统休眠：两个进程（一个用 RCDL 的运行时，一个用厂商的）各加载一个
  视觉模型和一个语言模型，每秒运行约三次，跨过一次 suspend-to-idle 和一次 suspend-to-RAM。每个进程
  约 180 轮，每一轮的输出都与第一轮逐位相同；语言模型拆到两个地址空间时一样，换回板子自带的驱动
  也一样。RK3588 板上加载模块经历 6 次休眠后，全套测试在两种运行时下通过。

## 许可证

`kernel/rknpu-rcdl` 采用 GPL-2.0（[`COPYING`](../kernel/rknpu-rcdl/COPYING)），与它所基于的厂商驱动
一致；每个文件都保留了厂商的版权声明。RCDL 的其余部分是 Apache-2.0。分发这个模块，就要按
GPL 一并提供它的源码。
