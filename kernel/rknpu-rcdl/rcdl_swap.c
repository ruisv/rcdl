// SPDX-License-Identifier: GPL-2.0
/*
 * Taking the NPU from the kernel's built-in rknpu driver when this module is
 * loaded, and giving it back when it is removed, on a running system.
 *
 * The NPU's IOMMU has no power domain in the device tree: the driver powers
 * the NPU's domains (npu0, npu1, npu2) through virtual devices of its own.
 * Unbinding or binding a driver first runtime-resumes the IOMMU, a supplier
 * of the NPU through a device link, and the IOMMU's resume reads its
 * registers. With the domains off that read is a synchronous external abort
 * (6.1.118: the built-in driver unbound through sysfs while the NPU was idle;
 * the oops left a lock held and the board stuck). So while either driver lets
 * go of the device or takes it, a device of this module holds the three
 * domains on, the way the driver's own virtual devices do.
 */
#include <linux/clk.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/of_platform.h>
#include <linux/platform_device.h>
#include <linux/pm_domain.h>
#include <linux/pm_runtime.h>
#include <linux/regulator/consumer.h>
#include <linux/slab.h>
#include <linux/string.h>

#include <drm/drm_device.h>
#include <drm/drm_file.h>

static bool take = true;
module_param(take, bool, 0444);
MODULE_PARM_DESC(take,
		 "take the NPU from the built-in driver on load, give it back on removal (default 1); "
		 "0: only hold and release the power domains once, and register");

static const char *const rcdl_domain_names[] = { "npu0", "npu1", "npu2" };

/* The NPU's supplies, as both drivers name them: on before the domains, as the drivers do. */
static const char *const rcdl_supply_names[] = { "rknpu", "mem" };

struct rcdl_hold {
	struct device anchor;
	struct regulator *supply[ARRAY_SIZE(rcdl_supply_names)];
	struct device *pd[ARRAY_SIZE(rcdl_domain_names)];
};

static struct platform_device *rcdl_npu;
static bool rcdl_took;

static void rcdl_hold_release(struct device *dev)
{
	kfree(container_of(dev, struct rcdl_hold, anchor));
}

static void rcdl_hold_off(struct rcdl_hold *h)
{
	int i;

	for (i = ARRAY_SIZE(h->pd) - 1; i >= 0; i--) {
		if (!h->pd[i])
			continue;
		pm_runtime_put_sync(h->pd[i]);
		dev_pm_domain_detach(h->pd[i], true);
	}
	for (i = ARRAY_SIZE(h->supply) - 1; i >= 0; i--) {
		if (!h->supply[i])
			continue;
		regulator_disable(h->supply[i]);
		regulator_put(h->supply[i]);
	}
	put_device(&h->anchor);
}

static struct rcdl_hold *rcdl_hold_on(struct device *npu)
{
	struct rcdl_hold *h = kzalloc(sizeof(*h), GFP_KERNEL);
	int i, ret;

	if (!h)
		return ERR_PTR(-ENOMEM);
	device_initialize(&h->anchor);
	h->anchor.release = rcdl_hold_release;
	h->anchor.of_node = npu->of_node;
	ret = dev_set_name(&h->anchor, "rcdl-npu-hold");
	if (ret)
		goto fail;
	/*
	 * The supplies first: on a board whose NPU rail really switches off,
	 * domains turned on over a dead rail hold nothing. (A supply the
	 * device tree does not name is not an error: neither driver needs it.)
	 */
	for (i = 0; i < ARRAY_SIZE(rcdl_supply_names); i++) {
		struct regulator *r =
			regulator_get_optional(npu, rcdl_supply_names[i]);

		if (IS_ERR(r)) {
			if (PTR_ERR(r) == -EPROBE_DEFER) {
				ret = -EPROBE_DEFER;
				goto fail;
			}
			continue;
		}
		ret = regulator_enable(r);
		if (ret) {
			regulator_put(r);
			goto fail;
		}
		h->supply[i] = r;
	}
	for (i = 0; i < ARRAY_SIZE(rcdl_domain_names); i++) {
		struct device *pd =
			dev_pm_domain_attach_by_name(&h->anchor, rcdl_domain_names[i]);

		if (IS_ERR_OR_NULL(pd)) {
			ret = pd ? PTR_ERR(pd) : -ENODEV;
			goto fail;
		}
		ret = pm_runtime_resume_and_get(pd);
		if (ret < 0) {
			dev_pm_domain_detach(pd, true);
			goto fail;
		}
		h->pd[i] = pd;
	}
	return h;
fail:
	rcdl_hold_off(h);
	return ERR_PTR(ret);
}

/*
 * This module has no DVFS (the vendor's needs a header the kernel's headers
 * package lacks), so the NPU should keep the clock the built-in driver ran it
 * at. But the built-in drops the clock to 200 MHz whenever the NPU goes idle,
 * as it does when it lets go of the device. So the rate and the voltage are
 * read while the built-in runs the NPU, and the rate is set again once this
 * driver has the NPU, if the voltage is still at least what it was.
 */
unsigned long rcdl_hz; /* rcdl_opp.c sets the clock to it again after each power-up */
int rcdl_uv;

static int rcdl_npu_uv(struct device *dev)
{
	struct regulator *vdd = regulator_get_optional(dev, "rknpu");
	int uv;

	if (IS_ERR(vdd))
		return PTR_ERR(vdd);
	uv = regulator_get_voltage(vdd);
	regulator_put(vdd);
	return uv;
}

static void rcdl_note_clock(struct device *dev)
{
	struct clk *clk = of_clk_get_by_name(dev->of_node, "clk_npu");

	if (IS_ERR(clk))
		return;
	if (pm_runtime_get_sync(dev) >= 0) {
		rcdl_hz = clk_get_rate(clk);
		rcdl_uv = rcdl_npu_uv(dev);
	}
	pm_runtime_put_sync(dev);
	clk_put(clk);
	dev_info(dev, "rcdl: the built-in runs it at %lu Hz, %d uV\n", rcdl_hz,
		 rcdl_uv);
}

static void rcdl_keep_clock(struct device *dev)
{
	struct clk *clk;
	int uv;

	if (!rcdl_hz || rcdl_uv <= 0)
		return;
	clk = of_clk_get_by_name(dev->of_node, "clk_npu");
	if (IS_ERR(clk))
		return;
	uv = rcdl_npu_uv(dev);
	if (uv >= rcdl_uv && clk_set_rate(clk, rcdl_hz))
		dev_err(dev, "rcdl: clock not set\n");
	dev_info(dev, "rcdl: clock %lu Hz at %d uV\n", clk_get_rate(clk), uv);
	clk_put(clk);
}

/*
 * A file open on the built-in driver's DRM node. Releasing the driver frees
 * what that file's next ioctl, or its close, would use. (The script checks
 * too, from user space; this is the check an insmod by hand gets. Between it
 * and the release a file can still be opened: load the module when nothing
 * uses the NPU.)
 */
static int rcdl_node_open(struct device *child, void *data)
{
	struct drm_minor *minor;

	if (!child->class || strcmp(child->class->name, "drm"))
		return 0;
	minor = dev_get_drvdata(child);
	if (minor && minor->dev && atomic_read(&minor->dev->open_count) > 0)
		return 1;
	return 0;
}

static struct platform_device *rcdl_find_npu(const struct platform_driver *drv)
{
	const struct of_device_id *id;

	for (id = drv->driver.of_match_table; id && id->compatible[0]; id++) {
		struct device_node *np =
			of_find_compatible_node(NULL, NULL, id->compatible);
		struct platform_device *pdev = NULL;

		if (!np)
			continue;
		if (of_device_is_available(np))
			pdev = of_find_device_by_node(np);
		of_node_put(np);
		if (pdev)
			return pdev;
	}
	return NULL;
}

int rcdl_swap_in(struct platform_driver *drv)
{
	struct device *dev;
	struct rcdl_hold *h;
	const char *name = drv->driver.name;
	int ret;

	rcdl_npu = rcdl_find_npu(drv);
	if (!rcdl_npu)
		return platform_driver_register(drv);
	dev = &rcdl_npu->dev;
	h = rcdl_hold_on(dev);
	if (IS_ERR(h)) {
		dev_err(dev, "rcdl: power domains not held (%ld), not loading\n",
			PTR_ERR(h));
		put_device(dev);
		rcdl_npu = NULL;
		return PTR_ERR(h);
	}
	dev_info(dev, "rcdl: power domains held\n");
	if (take) {
		ret = driver_set_override(dev, &rcdl_npu->driver_override, name,
					  strlen(name));
		if (ret)
			goto out;
		rcdl_took = true;
		if (dev->driver) {
			/*
			 * Released while powered, the built-in cannot power the NPU off (the
			 * core holds the device awake during a release) and leaks a runtime-PM
			 * reference and its regulator: this driver could then never power the
			 * NPU down. So it is taken only once the built-in has powered it down
			 * after its last job (3 s). A built-in bound again after a give-back
			 * never does (its probe leaks the same way): then only a reboot helps.
			 */
			int ms = 0;

			while (!pm_runtime_suspended(dev) && ms < 10000) {
				msleep(100);
				ms += 100;
			}
			if (!pm_runtime_suspended(dev)) {
				dev_err(dev, "rcdl: %s keeps the NPU powered (bound again after a give-back?): not taken; reboot first\n",
					dev->driver->name);
				ret = -EBUSY;
				goto out;
			}
			if (device_for_each_child(dev, NULL, rcdl_node_open)) {
				dev_err(dev, "rcdl: a program has the NPU's device node open: not taken; close it first\n");
				ret = -EBUSY;
				goto out;
			}
			rcdl_note_clock(dev);
			dev_info(dev, "rcdl: releasing it from %s\n",
				 dev->driver->name);
			device_release_driver(dev);
		}
	}
	ret = platform_driver_register(drv);
	if (!ret && take && !dev->driver) {
		platform_driver_unregister(drv);
		ret = -ENODEV;
	}
	if (take)
		dev_info(dev, "rcdl: registered (%d), bound to %s\n", ret,
			 dev->driver ? dev->driver->name : "nothing");
	if (!ret && take)
		rcdl_keep_clock(dev);
out:
	if (ret && rcdl_took) {
		driver_set_override(dev, &rcdl_npu->driver_override, "", 0);
		dev_info(dev, "rcdl: given back (%d), bound to %s\n",
			 device_attach(dev),
			 dev->driver ? dev->driver->name : "nothing");
		rcdl_took = false;
	}
	rcdl_hold_off(h);
	dev_info(dev, "rcdl: power domains released\n");
	if (ret) {
		put_device(dev);
		rcdl_npu = NULL;
	}
	return ret;
}

void rcdl_swap_out(struct platform_driver *drv)
{
	struct device *dev = rcdl_npu ? &rcdl_npu->dev : NULL;
	struct rcdl_hold *h = NULL;

	/*
	 * The hold first. Without it nothing keeps the domains on once this
	 * driver has let go, and the built-in's probe would wake the IOMMU
	 * over domains that are off (the abort this file is about). So then
	 * the NPU is not powered down (this driver's own references keep the
	 * domains on through its release) and not given back: it is left
	 * without a driver, and a reboot brings the built-in back.
	 */
	if (dev) {
		h = rcdl_hold_on(dev);
		if (IS_ERR(h))
			dev_err(dev, "rcdl: power domains not held (%ld): the NPU is left without a driver, reboot to get it back\n",
				PTR_ERR(h));
	}
	if (dev && !IS_ERR(h) && rcdl_took && dev->driver &&
	    dev->driver == &drv->driver)
		rcdl_power_down(dev); /* (not inside the release below) */
	platform_driver_unregister(drv);
	if (!dev)
		return;
	if (rcdl_took && !IS_ERR(h)) {
		driver_set_override(dev, &rcdl_npu->driver_override, "", 0);
		dev_info(dev, "rcdl: given back (%d), bound to %s\n",
			 device_attach(dev),
			 dev->driver ? dev->driver->name : "nothing");
	}
	if (!IS_ERR(h))
		rcdl_hold_off(h);
	put_device(dev);
	rcdl_npu = NULL;
}
