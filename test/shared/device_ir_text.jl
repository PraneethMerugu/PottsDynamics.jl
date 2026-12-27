# How the device IR scan (device_ir_scan.jl) finds Float64 in the text of a kernel: its LLVM
# IR, and its PTX on CUDA. No GPU package, so that a host test checks it
# (test_runner_tests.jl).

# the LLVM type token `double`, not part of a name (`%double`, `@julia_double_1`, `.double`)
const DOUBLE = r"(?<![%@.\w\"])double(?![\w.\"])"
# a debug-info node (`!7 = !DIBasicType(...)`); `code_llvm` strips these, so the scan skips
# them
const DEBUG_NODE = r"^!\d+ = (?:distinct )?!DI"

# CUDA: `sin` and `cos` of a Float32 come from NVIDIA's libdevice, whose reduction of a
# large argument multiplies one Float64 by π/2 · 2^-64: `Int64 → Float64`, the product, and
# `Float64 → Float32` (`f(x) = sin(x::Float32)` alone compiles to them). The scan passes
# these three instructions, tied together by their registers, and no other.
const TRIG_PRODUCT = r"(%\S+) = fmul double (%\S+), 0x3BF921FB54442D19"
const TRIG_PTX = r"mul(?:\.rn)?\.f64\s+(%\w+), (%\w+), 0d3BF921FB54442D19;"
function without_trig(lines, product, conversions)
    drop = Set{Int}()
    for (i, l) in enumerate(lines)
        m = match(product, l)
        m === nothing && continue
        js = [findfirst(contains(c), lines) for c in conversions(m[1], m[2])]
        any(isnothing, js) || union!(drop, js, i)
    end
    return lines[setdiff(eachindex(lines), drop)]
end
trig_ir(y, x) = ("$x = sitofp i64 ", "fptrunc double $y to float")
trig_ptx(y, x) = (
    Regex("cvt\\.rn\\.f64\\.s64\\s+\\Q$x\\E,"),
    Regex("cvt\\.rn\\.f32\\.f64\\s+%\\w+, \\Q$y\\E;"),
)

"""
The lines of `ir` that mention `double`, outside debug-info nodes and libdevice's
reduction of a trigonometric argument (CUDA).
"""
function doubles(ir)
    d = filter(l -> occursin(DOUBLE, l) && !occursin(DEBUG_NODE, l), split(ir, '\n'))
    return without_trig(d, TRIG_PRODUCT, trig_ir)
end

"""
The Float64 instructions of a kernel's PTX `code` outside that reduction, and the number of
instructions in such reductions.
"""
function ptx_float64(code)
    all64 = filter(l -> occursin(r"\.f64\b", l), split(code, '\n'))
    f64 = without_trig(all64, TRIG_PTX, trig_ptx)
    return f64, length(all64) - length(f64)
end
