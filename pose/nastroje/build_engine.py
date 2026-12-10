"""ONNX -> TensorRT engine (FP16). Spouští se v kontejneru ve složce notebooks/pose:
    docker exec -w /workspace/jetbot/notebooks/pose jetbot_jupyter python3 nastroje/build_engine.py
Engine už na JetBotu je; přestavba trvá ~2,5 min (a je potřeba jen při jiné verzi TensorRT)."""
import tensorrt as trt, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
L = trt.Logger(trt.Logger.WARNING)
b = trt.Builder(L)
net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
p = trt.OnnxParser(net, L)
ok = p.parse(open('Pose-ResNet18-Body/pose_resnet18_body.onnx', 'rb').read())
print('parse ok:', ok)
if not ok:
    for i in range(p.num_errors): print(p.get_error(i))
    raise SystemExit(1)
for i in range(net.num_inputs):
    t = net.get_input(i); print('IN ', t.name, tuple(t.shape), t.dtype)
for i in range(net.num_outputs):
    t = net.get_output(i); print('OUT', t.name, tuple(t.shape), t.dtype)
cfg = b.create_builder_config(); cfg.max_workspace_size = 1 << 28; cfg.set_flag(trt.BuilderFlag.FP16)
t0 = time.time(); eng = b.build_engine(net, cfg)
print('build %.0f s' % (time.time() - t0), 'engine:', eng is not None)
open('pose_resnet18_body_fp16.engine', 'wb').write(eng.serialize())
print('engine MB: %.1f' % (os.path.getsize('pose_resnet18_body_fp16.engine') / 1e6))
