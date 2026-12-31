import numpy as np, onnx
from onnx import helper, numpy_helper
SRC = "/mnt/d/Gdsc/rcdl-sam21-work/onnx/sam21_hiera_base_plus_encoder_sim.onnx"
DST = "/root/sam21_encoder_sim_gemm2.onnx"
m = onnx.load(SRC)
m = onnx.shape_inference.infer_shapes(m)
g = m.graph
shapes = {}
for vi in list(g.value_info) + list(g.input) + list(g.output):
    dims = [d.dim_value if d.HasField("dim_value") else None for d in vi.type.tensor_type.shape.dim]
    if vi.name and dims: shapes[vi.name] = dims
inits = {i.name for i in g.initializer}
nodes = list(g.node)
dropped = set()
new_nodes = []
count = 0
for i, n in enumerate(nodes):
    if i in dropped: continue
    if n.op_type == "MatMul" and n.input[1] in inits:
        # find unique Add consumer with const bias
        add = None
        uses_other = 0
        for j, nn in enumerate(nodes):
            if j == i or n.output[0] not in nn.input: continue
            if nn.op_type == "Add" and (nn.input[0] in inits or nn.input[1] in inits):
                if add is None: add = (j, nn)
                else: add = None; break
            else:
                uses_other += 1
        if add is not None and uses_other == 0:
            j, nn = add
            other_inits = nn.input[0] if nn.input[0] in inits else nn.input[1]
            x = n.input[0]
            sh = shapes.get(x)
            if sh and len(sh) >= 3 and all(isinstance(d, int) for d in sh):
                B = int(np.prod(sh[:-1])); C = sh[-1]
                two = numpy_helper.from_array(np.array([B, C], np.int64), f"{x}_2d_shape")
                g.initializer.append(two)
                r2d = helper.make_node("Reshape", [x, f"{x}_2d_shape"], [x+"_2d"], name=f"gemmify_r2d_{count}")
                gm = helper.make_node("Gemm", [x+"_2d", n.input[1], other_inits], [n.output[0]+"_2d"],
                                      name=n.name+"_gemm", transA=0, transB=0)
                r3d = helper.make_node("Reshape", [n.output[0]+"_2d", x+"_shape_back"], [nn.output[0]], name=f"gemmify_r3d_{count}")
                sh_out = shapes.get(n.output[0], sh[:-1] + [None])
                assert all(isinstance(d, int) for d in sh_out), sh_out
                back = np.array(sh_out, np.int64)
                g.initializer.append(numpy_helper.from_array(back, x+"_shape_back"))
                new_nodes.append(r2d); new_nodes.append(gm); new_nodes.append(r3d)
                dropped.add(j); count += 1
                continue
            elif sh and len(sh) == 2:
                gm = helper.make_node("Gemm", [x, n.input[1], other_inits], list(nn.output),
                                      name=n.name+"_gemm", transA=0, transB=0)
                new_nodes.append(gm); dropped.add(j); count += 1
                continue
    new_nodes.append(n)
print("gemmified:", count)
prod = {o for n in new_nodes for o in n.output}
gonames = {o.name for o in g.output}
gin = {gi.name for gi in g.input}
keep_vi = [vi for vi in g.value_info if vi.name in prod or vi.name in gonames or vi.name in gin]
del g.value_info[:]
g.value_info.extend(keep_vi)
del g.node[:]
g.node.extend(new_nodes)
onnx.save(m, DST)
print("saved", DST)
