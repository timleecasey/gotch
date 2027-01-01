package libtch

//#include "stdbool.h"
//#include "torch_api.h"
//#cgo darwin LDFLAGS: -lobjc
import "C"

import "unsafe"

// StepPool is an open step pool: AtcStepPoolPush returns it and
// AtcStepPoolPop takes it, on the same OS thread.
type StepPool = unsafe.Pointer

// AtcStepPoolPush opens an autorelease pool on the calling OS thread and makes
// the thread's backward calls run on the thread itself. Off Apple platforms it
// does nothing.
func AtcStepPoolPush() StepPool {
	return C.atc_step_pool_push()
}

// AtcStepPoolPop empties the pool AtcStepPoolPush opened and puts the thread's
// backward setting back.
func AtcStepPoolPop(p StepPool) {
	C.atc_step_pool_pop(p)
}

// AtcHeapBlocks is the number of C heap blocks in use in the process, for tests
// that hold a call to leaving none behind; -1 where it is not reported (off
// Apple platforms).
func AtcHeapBlocks() int64 {
	return int64(C.atc_heap_blocks())
}
