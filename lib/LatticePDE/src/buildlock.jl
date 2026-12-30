# The one lock of symbolic work. `Symbolics.derivative` of a product writes into the
# argument vector of the expression and restores it afterwards. Equal expressions of
# unrelated systems are one object (hash-consing), so another task that reads or
# differentiates an equal product meanwhile gets a wrong factor, with no error (#419). Until
# that is fixed in Symbolics, every place of LatticePDE and PottsDynamics that compiles a
# system or generates code runs under `SYMBOLIC_LOCK`.
#
# The order of locks: `SYMBOLIC_LOCK` first, then the lock of a cache (`cached_build`),
# which is never held while something is built. No field solve and no phase of a run works
# under `SYMBOLIC_LOCK`: a field solve can hold a lock of its solver while it builds an
# implicit operator, which takes `SYMBOLIC_LOCK`, so the opposite order could deadlock. One
# solve does work under it: the initialization of a state in PottsDynamics
# (`_initialize_scope!`), with its nonlinear solve per cell and the user's `nlsolve`. It
# builds no field operator.

const SYMBOLIC_LOCK = ReentrantLock()

"""
    symbolic_build(f)

Run `f()`, which compiles a symbolic system or generates code from one, while no other task
does so.

LatticePDE and PottsDynamics share this one lock, because `Symbolics.derivative` is not safe
on several threads (its result, and the code generated from it, can be silently wrong). The
lock is reentrant. `f` must not wait for another task that builds a system or a problem.

# Arguments
- `f`: a function of no arguments.

# Returns
- The value of `f()`.
"""
symbolic_build(f::F) where {F} = lock(f, SYMBOLIC_LOCK)

"""
    cached_build(build, find, keep, cachelock)

Return the cached value `find()`, or build it once with `build()` under
[`symbolic_build`](@ref) and store it with `keep(value)`.

A value in the cache takes `cachelock` only, so a reader does not wait for the builds of
other tasks. `cachelock` guards the cache and is never held during `build()`.

# Arguments
- `build`: `() -> value`, the symbolic work. The value is not `nothing`.
- `find`: `() -> value` from the cache, or `nothing` when it is not there.
- `keep`: `value -> _`, stores the value.
- `cachelock::ReentrantLock`: the lock of the cache.

# Returns
- The value.
"""
function cached_build(
        build::B, find::F, keep::K, cachelock::ReentrantLock
    ) where {B, F, K}
    hit = lock(find, cachelock)
    hit === nothing || return hit
    return symbolic_build() do
        again = lock(find, cachelock)                # another task may have built it
        again === nothing || return again
        value = build()
        lock(() -> keep(value), cachelock)
        return value
    end
end
