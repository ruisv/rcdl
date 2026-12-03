// SPDX-License-Identifier: GPL-2.0
/*
 * rcdl: what the vendor's devfreq does at each runtime suspend and resume
 * of the NPU, without devfreq (this build has no private governor.h), done
 * in the driver's own power-on and power-off (rknpu_drv.c), which alone
 * switch the NPU's power domains and regulator: the device's runtime-PM
 * state can lag them (seen active, with a usage count, for up to 2.4 s
 * after the domains were off), and a power-up that found it still active
 * would get no resume callback.
 *
 * Its resume, after the power domains are on: the GRF's clocks on
 * (rockchip,opp-clocks), the NPU SRAM's read margin written for the supply
 * voltage (volt-mem-read-margin: the first entry the voltage reaches), and
 * the clock set to the working rate. Its suspend sets the clock to 200 MHz
 * first: the clock framework skips a set_rate to the rate it already has,
 * so that is what makes the resume's set_rate reach the firmware, which
 * programs the NPU's PVTPLL again after the domain was off. Without both,
 * the first job after a real power-down took the board down (2026-12-02).
 *
 * The working rate and voltage are the built-in driver's, read when this
 * module took the NPU from it (rcdl_swap.c); the rate is set again only if
 * the voltage is still at least that.
 */
#include <linux/clk.h>
#include <linux/clk-provider.h>
#include <linux/device.h>
#include <linux/mfd/syscon.h>
#include <linux/moduleparam.h>
#include <linux/of.h>
#include <linux/regmap.h>
#include <linux/regulator/consumer.h>
#include <linux/slab.h>
#include <linux/string.h>

#include "rknpu_drv.h"

#define RCDL_RM_NONE UINT_MAX
#define RCDL_POWER_DOWN_HZ 200000000UL

struct rcdl_opp {
	bool ready;
	bool rk3588;            /* the read margin's register layout is RK3588's */
	struct regmap *grf;
	u32 *rm_volt, *rm_val;  /* volt-mem-read-margin */
	int n_rm;
	struct clk_bulk_data *clocks;
	int nclocks;
	struct clk *clk;        /* clk_npu */
	bool scmi;
	u32 current_rm;
	unsigned long resumes;
};

static struct rcdl_opp rcdl_opp;

static bool opp_log;
module_param(opp_log, bool, 0644);
MODULE_PARM_DESC(opp_log, "log the clock, voltage and read margin at every power-up (default: the first three)");

void rcdl_opp_exit(void)
{
	int i;

	if (rcdl_opp.clocks) {
		for (i = 0; i < rcdl_opp.nclocks; i++)
			if (!IS_ERR_OR_NULL(rcdl_opp.clocks[i].clk))
				clk_put(rcdl_opp.clocks[i].clk);
		kfree(rcdl_opp.clocks);
	}
	if (!IS_ERR_OR_NULL(rcdl_opp.clk))
		clk_put(rcdl_opp.clk);
	kfree(rcdl_opp.rm_volt);
	kfree(rcdl_opp.rm_val);
	memset(&rcdl_opp, 0, sizeof(rcdl_opp));
}

void rcdl_opp_init(struct device *dev)
{
	struct device_node *np;
	int n, i;

	rcdl_opp_exit();
	rcdl_opp.current_rm = RCDL_RM_NONE;
	rcdl_opp.clk = of_clk_get_by_name(dev->of_node, "clk_npu");
	if (IS_ERR(rcdl_opp.clk)) {
		dev_warn(dev, "rcdl: no clk_npu (%ld): the clock is left as it is\n", PTR_ERR(rcdl_opp.clk));
		rcdl_opp.clk = NULL;
	} else {
		rcdl_opp.scmi = strstr(__clk_get_name(rcdl_opp.clk), "scmi") != NULL;
	}
	rcdl_opp.rk3588 = of_device_is_compatible(dev->of_node, "rockchip,rk3588-rknpu");

	np = of_parse_phandle(dev->of_node, "operating-points-v2", 0);
	if (np) {
		rcdl_opp.grf = syscon_regmap_lookup_by_phandle(np, "rockchip,grf");
		if (IS_ERR(rcdl_opp.grf))
			rcdl_opp.grf = NULL;
		n = of_property_count_u32_elems(np, "volt-mem-read-margin");
		if (n > 0 && n % 2 == 0) {
			rcdl_opp.rm_volt = kcalloc(n / 2, sizeof(u32), GFP_KERNEL);
			rcdl_opp.rm_val = kcalloc(n / 2, sizeof(u32), GFP_KERNEL);
			if (rcdl_opp.rm_volt && rcdl_opp.rm_val) {
				for (i = 0; i < n / 2; i++) {
					of_property_read_u32_index(np, "volt-mem-read-margin", 2 * i, &rcdl_opp.rm_volt[i]);
					of_property_read_u32_index(np, "volt-mem-read-margin", 2 * i + 1, &rcdl_opp.rm_val[i]);
				}
				rcdl_opp.n_rm = n / 2;
			}
		}
		n = of_count_phandle_with_args(np, "rockchip,opp-clocks", "#clock-cells");
		if (n > 0) {
			rcdl_opp.clocks = kcalloc(n, sizeof(*rcdl_opp.clocks), GFP_KERNEL);
			for (i = 0; rcdl_opp.clocks && i < n; i++) {
				struct of_phandle_args spec;

				if (of_parse_phandle_with_args(np, "rockchip,opp-clocks", "#clock-cells", i, &spec))
					break;
				rcdl_opp.clocks[i].clk = of_clk_get_from_provider(&spec);
				of_node_put(spec.np);
				if (IS_ERR(rcdl_opp.clocks[i].clk)) {
					rcdl_opp.clocks[i].clk = NULL;
					break;
				}
				rcdl_opp.nclocks = i + 1;
			}
			if (rcdl_opp.nclocks != n) {  /* a GRF without its clocks is not read */
				dev_warn(dev, "rcdl: opp clock %d of %d not found: no read margin\n", rcdl_opp.nclocks, n);
				rcdl_opp.grf = NULL;
			}
		}
		of_node_put(np);
	}
	if (!rcdl_opp.rk3588)
		rcdl_opp.grf = NULL;
	rcdl_opp.ready = true;
	dev_info(dev, "rcdl: power-up state: read margin %s (%d levels, %d grf clocks), clock %s%s\n",
		 rcdl_opp.grf && rcdl_opp.n_rm ? "set" : "not set", rcdl_opp.n_rm, rcdl_opp.nclocks,
		 rcdl_opp.clk ? __clk_get_name(rcdl_opp.clk) : "none", rcdl_opp.scmi ? " (set again)" : "");
}

static u32 rcdl_rm_for(int uv)
{
	int i;

	for (i = 0; i < rcdl_opp.n_rm; i++)
		if (uv >= (int)rcdl_opp.rm_volt[i])
			return rcdl_opp.rm_val[i];
	return RCDL_RM_NONE;
}

/* The vendor's rk3588_npu_set_read_margin(): bits 4:2 of the GRF's first three registers. */
static int rcdl_set_rm(struct device *dev, u32 rm)
{
	u32 val;
	int i, ret;

	if (!rcdl_opp.grf || rm == RCDL_RM_NONE || rm == rcdl_opp.current_rm)
		return 0;
	for (i = 0; i < 3; i++) {
		ret = regmap_read(rcdl_opp.grf, 4 * i, &val);
		if (ret < 0) {
			dev_err(dev, "rcdl: read margin not read (%d)\n", ret);
			return ret;
		}
		regmap_write(rcdl_opp.grf, 4 * i, (val & ~0x1cu) | (rm << 2));
	}
	rcdl_opp.current_rm = rm;
	return 0;
}

int rcdl_opp_power_down(struct device *dev)
{
	if (!rcdl_opp.ready)
		return 0;
	/* (lowered only when there is a rate to set again at power-up) */
	if (rcdl_opp.clk && rcdl_opp.scmi && rcdl_hz && clk_set_rate(rcdl_opp.clk, RCDL_POWER_DOWN_HZ))
		dev_err(dev, "rcdl: clock not lowered before power-down\n");
	rcdl_opp.current_rm = RCDL_RM_NONE;
	return 0;
}

int rcdl_opp_powered_up(struct device *dev)
{
	struct rknpu_device *rknpu_dev = dev_get_drvdata(dev);
	unsigned long hz = rcdl_hz;
	int uv = -1, ret;

	if (!rcdl_opp.ready)
		return 0;
	if (rknpu_dev && rknpu_dev->vdd)
		uv = regulator_get_voltage(rknpu_dev->vdd);
	ret = clk_bulk_prepare_enable(rcdl_opp.nclocks, rcdl_opp.clocks);
	if (ret) {
		dev_err(dev, "rcdl: grf clocks not enabled (%d)\n", ret);
		return ret;
	}
	if (uv > 0)
		rcdl_set_rm(dev, rcdl_rm_for(uv));
	if (rcdl_opp.clk && rcdl_opp.scmi && hz) {
		if (uv >= rcdl_uv) {
			if (clk_set_rate(rcdl_opp.clk, hz))
				dev_err(dev, "rcdl: clock not set again\n");
		} else {
			dev_warn(dev, "rcdl: %d uV, below the %d uV it ran at: clock left at %lu Hz\n", uv, rcdl_uv,
				 clk_get_rate(rcdl_opp.clk));
		}
	}
	clk_bulk_disable_unprepare(rcdl_opp.nclocks, rcdl_opp.clocks);
	if (rcdl_opp.resumes++ < 3 || opp_log)
		dev_info(dev, "rcdl: powered up: %lu Hz, %d uV, read margin %d\n",
			 rcdl_opp.clk ? clk_get_rate(rcdl_opp.clk) : 0, uv, (int)rcdl_opp.current_rm);
	return 0;
}
