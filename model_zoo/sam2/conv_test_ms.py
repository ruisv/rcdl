import sys
from rknn.api import RKNN
onnx_path = sys.argv[1]
rknn = RKNN(verbose=False)
ret = rknn.config(target_platform='rk3588', float_dtype='float16', optimization_level=3,
                  mean_values=[[123.675,116.28,103.53]], std_values=[[58.395,57.12,57.375]])
assert ret == 0, 'config'
ret = rknn.load_onnx(model=onnx_path)
assert ret == 0, f'load_onnx failed: {onnx_path}'
ret = rknn.build(do_quantization=False)
assert ret == 0, f'build failed: {onnx_path}'
print('BUILD OK', onnx_path)
rknn.release()
