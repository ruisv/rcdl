/* SPDX-License-Identifier: GPL-2.0 */
/* Force-included before every file of the out-of-tree build (Makefile). */
#undef CONFIG_PM_DEVFREQ /* clock left as it is: needs no private governor.h */
#define RKNPU_RCDL_MODULE 1
void rcdl_qos_remove(void); /* rknpu_job.c: the latency request dropped, before the module goes */
struct platform_driver;
struct device;
extern unsigned long rcdl_hz; /* rcdl_swap.c: the rate and voltage the built-in ran the NPU at */
extern int rcdl_uv;
void rcdl_opp_init(struct device *dev); /* rcdl_opp.c: the vendor devfreq's suspend / resume, without devfreq */
void rcdl_opp_exit(void);
int rcdl_opp_power_down(struct device *dev); /* before the domains go off */
int rcdl_opp_powered_up(struct device *dev); /* after they are on */
void rcdl_power_down(struct device *dev); /* rknpu_drv.c: powered off outside a driver release */
int rcdl_swap_in(struct platform_driver *drv); /* rcdl_swap.c: load, taking the NPU from the built-in driver */
void rcdl_swap_out(struct platform_driver *drv); /* removal, giving it back */
