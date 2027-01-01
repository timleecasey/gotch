package ts

import (
	"runtime"

	lib "github.com/sugarme/gotch/libtch"
)

// WithStepPool runs f, one step of a loop (a training step, one part's
// inference), and frees the temporary objects the step left on the thread. Call
// it around each step of a loop that runs on MPS.
//
// On macOS libtorch's MPS code leaves autoreleased objects behind on every
// call. An application's run loop empties the pool that holds them; a Go
// thread has no run loop, so without this they stay for the life of the
// process. Each thread has its own pool, and libtorch runs the backward of MPS
// tensors on a thread of its own, out of reach of the caller's; so while f runs,
// its backward calls run on the calling thread.
//
// Tensors are not affected: one made in f is the caller's to drop, as ever, and
// outlives f. f runs on the calling goroutine, locked to its OS thread. Calls
// may nest. Off Apple platforms it only runs f.
func WithStepPool(f func()) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := lib.AtcStepPoolPush()
	defer lib.AtcStepPoolPop(pool)
	f()
}
