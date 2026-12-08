import subprocess
import sys


def test_required_native_cpu_installed_surface():
    program = r"""
import torch
from dabsn import DABSNLayerSpec, DABSNModel
from dabsn.read import DABSNRead
from dabsn.kernels import enable, local_field_gather, permanent_delta_scan, status
original_read = DABSNRead._three_way_read
enable("cpu", required=True)
assert torch._C._dispatch_has_kernel_for_dispatch_key("dabsn::core_scan_batched", "CPU")
assert torch._C._dispatch_has_kernel_for_dispatch_key(
    "dabsn::admitted_three_way_read_native", "CPU"
)
assert torch._C._dispatch_has_kernel_for_dispatch_key(
    "dabsn::_admitted_three_way_read_backward", "CPU"
)
assert DABSNRead._three_way_read is original_read
model = DABSNModel(4, 2, DABSNLayerSpec(6, read_geometry="seq"), output_adapter="token")
x = torch.randn(1, 4, 4, requires_grad=True)
y = model.forward_sequence(x)
y.square().mean().backward()
assert torch.isfinite(y).all() and x.grad is not None
compiled_model = DABSNModel(
    4, 2, DABSNLayerSpec(6, read_geometry="seq"), output_adapter="token"
)
compiled_x = torch.randn(1, 4, 4, requires_grad=True)
compiled = torch.compile(compiled_model.forward_sequence, backend="aot_eager", fullgraph=True)
compiled_y = compiled(compiled_x)
compiled_y.square().mean().backward()
assert torch.isfinite(compiled_y).all() and compiled_x.grad is not None
single = model.forward_sequence(torch.randn(1, 1, 4))
assert torch.isfinite(single).all()

core = model.backbone.layer.core
state = tuple(value.requires_grad_(True) for value in core.initial_state(1))
core_input = torch.randn(1, 5, 4, requires_grad=True)
left, carry = core.forward_from_state(
    core_input[:, :2], initial_state=state, return_writes=True,
    return_cocktail=True, return_final_state=True,
)
right, final = core.forward_from_state(
    core_input[:, 2:], initial_state=carry, return_writes=True,
    return_cocktail=True, return_final_state=True,
)
loss = sum(value.square().mean() for value in (*left, *right, *final))
loss.backward()
assert core._last_core_backend == "cpu_native_cpp"
assert core_input.grad is not None and all(value.grad is not None for value in state)

key = torch.randn(2, 5, 6, requires_grad=True)
value = torch.randn(2, 5, 6, requires_grad=True)
beta = torch.sigmoid(torch.randn(2, 5)).requires_grad_(True)
permanent_delta_scan(key, value, beta).square().mean().backward()
assert key.grad is not None and value.grad is not None and beta.grad is not None

field = torch.randn(2, 7, 4, requires_grad=True)
patch = torch.tensor([[i, (i + 1) % 7, (i + 3) % 7] for i in range(7)])
gathered, route = local_field_gather(field, patch)
gathered.square().mean().backward()
assert route == "cpu_native_cpp_patch_gather_then_shared_core"
assert field.grad is not None
report = status()
assert report["permanent"]["cpu_native_hits"] > 0
assert report["local_field"]["cpu_hits"] > 0
"""
    result = subprocess.run([sys.executable, "-c", program], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_optional_cpu_runtime_falls_back_when_extension_is_unavailable():
    program = r"""
import torch
from dabsn import DABSNLayerSpec, DABSNModel
import dabsn.kernels.cpu as cpu

cpu._load_ext = lambda required=False: None
result = cpu.enable_native_cpu_kernels(required=False)
assert result == {"core_scan": False, "three_way_read": False}
model = DABSNModel(4, 2, DABSNLayerSpec(6, read_geometry="seq"), output_adapter="token")
x = torch.randn(1, 4, 4, requires_grad=True)
y = model.forward_sequence(x)
y.square().mean().backward()
assert torch.isfinite(y).all() and x.grad is not None
"""
    result = subprocess.run([sys.executable, "-c", program], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_cpu_bf16_training_passes_strict_mode_and_matches_reference():
    program = r"""
import copy
import torch
from dabsn import (
    DABSNLayerSpec,
    DABSNModel,
    strict_events,
)
from dabsn.kernels import enable
from dabsn.kernels import cpu

torch.manual_seed(81)
reference = DABSNModel(5, 7, DABSNLayerSpec(18, read_geometry="seq"), output_adapter="token")
model = copy.deepcopy(reference)
x = torch.randn(2, 67, 5)
cotangent = torch.randn(2, 67, 7) / 67

def run(model):
    xx = x.clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = model.forward_sequence(xx)
    y.backward(cotangent.to(y.dtype))
    return y, xx.grad, dict(model.named_parameters())

expected, dx_ref, params_ref = run(reference)
enable("cpu", required=True)
extension = cpu._load_ext(required=True)
calls = []
for name in ("dabsn_core_scan_fwd_train", "dabsn_core_scan_bwd", "three_way_read_cpu", "three_way_read_bwd"):
    original = getattr(extension, name)
    def track(*args, name=name, original=original):
        calls.append(name)
        return original(*args)
    setattr(extension, name, track)
with strict_events():
    actual, dx_cpu, params_cpu = run(model)
assert calls == ["dabsn_core_scan_fwd_train", "three_way_read_cpu", "three_way_read_bwd", "dabsn_core_scan_bwd"]
assert model.backbone.layer.core._last_core_backend == "cpu_native_cpp"
assert actual.dtype == expected.dtype == torch.bfloat16
torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-2)
torch.testing.assert_close(dx_cpu, dx_ref, atol=8e-5, rtol=2e-2)
for name, param in params_cpu.items():
    if params_ref[name].grad is not None:
        assert param.grad is not None and param.grad.dtype == torch.float32, name
        torch.testing.assert_close(param.grad, params_ref[name].grad, atol=1e-3, rtol=2e-2, msg=name)
"""
    result = subprocess.run([sys.executable, "-c", program], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_registered_native_cpu_core_matches_reference_forward_and_backward():
    program = r"""
import copy
import torch
from dabsn import DABSNLayerSpec, DABSNModel
from dabsn.kernels import enable

torch.manual_seed(441)
reference = DABSNModel(
    4,
    3,
    DABSNLayerSpec(6, read_geometry="seq"),
    output_adapter="token",
)
native = copy.deepcopy(reference)
x_reference = torch.randn(2, 5, 4, requires_grad=True)
x_native = x_reference.detach().clone().requires_grad_(True)
expected = reference.forward_sequence(x_reference)
expected.square().mean().backward()

enable("cpu", required=True)
actual = native.forward_sequence(x_native)
actual.square().mean().backward()
torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
torch.testing.assert_close(x_native.grad, x_reference.grad, atol=3e-5, rtol=3e-5)
for (expected_name, expected_parameter), (actual_name, actual_parameter) in zip(
    reference.named_parameters(), native.named_parameters()
):
    assert actual_name == expected_name
    if expected_parameter.grad is None:
        assert actual_parameter.grad is None
    else:
        assert actual_parameter.grad is not None
        torch.testing.assert_close(
            actual_parameter.grad,
            expected_parameter.grad,
            atol=5e-5,
            rtol=5e-5,
        )
"""
    result = subprocess.run([sys.executable, "-c", program], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_cpu_fp64_and_compiled_backward_hit_cpp_kernels():
    program = r"""
import copy
import torch
from dabsn import DABSNLayerSpec, DABSNModel
from dabsn.kernels import cpu, enable

torch.manual_seed(512)
ref64 = DABSNModel(4, 3, DABSNLayerSpec(6, read_geometry="seq"), output_adapter="token").double()
nat64 = copy.deepcopy(ref64)
x_ref = torch.randn(2, 9, 4, dtype=torch.float64, requires_grad=True)
x_nat = x_ref.detach().clone().requires_grad_(True)
exp64 = ref64.forward_sequence(x_ref)
exp64.square().mean().backward()

enable("cpu", required=True)
ext = cpu._load_ext(required=True)
calls = []
for name in ("dabsn_core_scan_fwd_train", "dabsn_core_scan_fwd_train_t", "dabsn_core_scan_bwd"):
    orig = getattr(ext, name)
    def track(*args, name=name, orig=orig):
        calls.append(name)
        return orig(*args)
    setattr(ext, name, track)

act64 = nat64.forward_sequence(x_nat)
act64.square().mean().backward()
assert "dabsn_core_scan_fwd_train" in calls and "dabsn_core_scan_bwd" in calls
torch.testing.assert_close(act64, exp64, atol=2e-6, rtol=2e-6)
torch.testing.assert_close(x_nat.grad, x_ref.grad, atol=5e-6, rtol=5e-6)
for (name, p_ref), (_, p_nat) in zip(ref64.named_parameters(), nat64.named_parameters()):
    if p_ref.grad is not None:
        torch.testing.assert_close(p_nat.grad, p_ref.grad, atol=5e-6, rtol=5e-6, msg=name)

calls.clear()
with torch.no_grad():
    inf64 = nat64.forward_sequence(x_ref.detach())
assert "dabsn_core_scan_fwd_train_t" in calls
torch.testing.assert_close(inf64, exp64.detach(), atol=2e-6, rtol=2e-6)

calls.clear()
comp_model = DABSNModel(4, 3, DABSNLayerSpec(6, read_geometry="seq"), output_adapter="token")
eager_model = copy.deepcopy(comp_model)
xc = torch.randn(2, 7, 4, requires_grad=True)
xe = xc.detach().clone().requires_grad_(True)
with torch.autocast("cpu", dtype=torch.bfloat16):
    ye = eager_model.forward_sequence(xe)
ye.float().square().mean().backward()
calls.clear()
compiled = torch.compile(comp_model.forward_sequence, backend="aot_eager", fullgraph=True)
with torch.autocast("cpu", dtype=torch.bfloat16):
    yc = compiled(xc)
yc.float().square().mean().backward()
assert "dabsn_core_scan_fwd_train" in calls and "dabsn_core_scan_bwd" in calls
torch.testing.assert_close(yc, ye, atol=2e-3, rtol=2e-2)
torch.testing.assert_close(xc.grad, xe.grad, atol=2e-3, rtol=2e-2)
"""
    result = subprocess.run([sys.executable, "-c", program], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
