package ts

import (
	"runtime"
	"testing"
	"time"

	"github.com/sugarme/gotch"
	lib "github.com/sugarme/gotch/libtch"
)

// heapSettled is the count of C heap blocks in use once the finalizers of
// everything the test has let go of have run.
func heapSettled() int64 {
	for i := 0; i < 3; i++ {
		runtime.GC()
		time.Sleep(20 * time.Millisecond)
	}
	return lib.AtcHeapBlocks()
}

// blocksLeft is how many C heap blocks one call of step leaves behind, over n
// calls, after as many calls to warm the caches up.
func blocksLeft(t *testing.T, n int, step func()) float64 {
	t.Helper()
	if lib.AtcHeapBlocks() < 0 {
		t.Skip("the C heap is not counted on this platform")
	}
	for i := 0; i < n; i++ {
		step()
	}
	before := heapSettled()
	for i := 0; i < n; i++ {
		step()
	}
	return float64(heapSettled()-before) / float64(n)
}

// A wrapper leaves no C memory behind but the tensors it returns: one result,
// two, three, an in-place op, and the wrappers written by hand.
func TestWrappers_LeaveNoCMemory(t *testing.T) {
	lockThread(t)
	x := MustRandn([]int64{4, 4}, gotch.Float, gotch.CPU)
	defer x.MustDrop()
	target := MustOfSlice([]int64{0, 1, 2, 3})
	defer target.MustDrop()
	zero := FloatScalar(0)
	for name, step := range map[string]func(){
		"one result":  func() { x.MustMul(x, false).MustDrop() },
		"two results": func() { a, b := x.MustSort(1, false, false); a.MustDrop(); b.MustDrop() },
		"three results": func() {
			a, b, c := x.MustSvd(true, true, false)
			a.MustDrop()
			b.MustDrop()
			c.MustDrop()
		},
		"in place":           func() { x.MustAdd_(x); x.MustZero_() },
		"TopK, by hand":      func() { a, b := x.MustTopK(2, 1, true, true); a.MustDrop(); b.MustDrop() },
		"NLLLoss, by hand":   func() { x.MustNLLLoss(target, false).MustDrop() },
		"pad value, by hand": func() { x.MustConstantPadNdWithVal([]int64{1, 1}, zero, false).MustDrop() },
	} {
		if left := blocksLeft(t, 400, step); left > 0.5 {
			t.Errorf("%s: %.2f C heap blocks left a call, want 0", name, left)
		}
	}
}

// Three results are three tensors, each whole: the slots they come back in do
// not run into other memory.
func TestWrappers_ThreeResultsAreWhole(t *testing.T) {
	lockThread(t)
	x := MustRandn([]int64{5, 3}, gotch.Double, gotch.CPU)
	defer x.MustDrop()
	for i := 0; i < 200; i++ {
		u, s, v := x.MustSvd(true, true, false)
		back := u.MustMul(s, false).MustMatmul(v.MustT(false), true)
		if !back.MustAllclose(x, 1e-9, 1e-9, false, true) {
			t.Fatalf("call %d: U·S·Vᵀ is not x", i)
		}
		u.MustDrop()
		s.MustDrop()
		v.MustDrop()
	}
}

// mpsStep is a training-like step on MPS: forward, backward, a read of the loss.
func mpsStep(t *testing.T) (step func(), x *Tensor) {
	t.Helper()
	if !gotch.MPS.IsAvailable() {
		t.Skip("MPS not available")
	}
	MustGradSetEnabled(true)
	dev := gotch.MPSIfAvailable()
	x = MustRandn([]int64{6, 8}, gotch.Float, dev).MustSetRequiresGrad(true, true)
	w := MustRandn([]int64{8, 4}, gotch.Float, dev)
	t.Cleanup(func() { x.MustDrop(); w.MustDrop() })
	return func() {
		x.ZeroGrad()
		y := x.MustMatmul(w, false)
		r := y.MustLeakyRelu(false)
		s := r.MustSum(gotch.Float, false)
		s.MustBackward()
		c := s.MustTo(gotch.CPU, false)
		_ = c.Float64Values()
		for _, v := range []*Tensor{y, r, s, c} {
			v.MustDrop()
		}
	}, x
}

func TestWithStepPool_MPSStepLeavesNoCMemory(t *testing.T) {
	lockThread(t)
	step, _ := mpsStep(t)
	if left := blocksLeft(t, 400, func() { WithStepPool(step) }); left > 0.5 {
		t.Errorf("%.2f C heap blocks left a step, want 0", left)
	}
}

// The gradient is the same inside the pool as outside it, nested pools
// included, and it and a tensor made inside outlive the pool.
func TestWithStepPool_SameGradientAndTensorsOutliveIt(t *testing.T) {
	lockThread(t)
	step, x := mpsStep(t)
	grad := func() *Tensor { return x.MustGrad(false).MustTo(gotch.CPU, false) }
	step()
	want := grad()
	defer want.MustDrop()
	var made *Tensor
	WithStepPool(func() {
		WithStepPool(step)
		step()
		made = x.MustMulScalar(FloatScalar(2), false)
	})
	got := grad()
	defer got.MustDrop()
	if !got.MustAllclose(want, 1e-6, 1e-6, false, false) {
		t.Errorf("gradient in the pool %v, outside it %v", got.Float64Values(), want.Float64Values())
	}
	twice := made.MustTo(gotch.CPU, true)
	defer twice.MustDrop()
	plain := x.MustDetach(false).MustTo(gotch.CPU, true)
	defer plain.MustDrop()
	for i, v := range plain.Float64Values() {
		if g := twice.Float64Values()[i]; g != 2*v {
			t.Fatalf("value %d made in the pool reads %v after it, want %v", i, g, 2*v)
		}
	}
}

// A panic in the step still empties the pool and leaves the thread usable.
func TestWithStepPool_PanicUnwinds(t *testing.T) {
	lockThread(t)
	step, _ := mpsStep(t)
	func() {
		defer func() {
			if recover() == nil {
				t.Error("the step's panic did not reach the caller")
			}
		}()
		WithStepPool(func() { step(); panic("step") })
	}()
	WithStepPool(step)
	step()
}
