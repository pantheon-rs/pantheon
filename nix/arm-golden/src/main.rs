//! Runs atlas's golden bit patterns (`crates/atlas/tests/golden.rs`) on a
//! Cortex-M4F under QEMU, where `f64` is software floating point, and
//! reports through Arm semihosting: one line per mismatch, then exit 0 if
//! every case holds and 1 otherwise.
//!
//! Bare metal with no runtime crate: the vector table, the FPU enable and
//! the semihosting calls are the few lines of assembly below.

#![no_std]
#![no_main]

use core::arch::{asm, global_asm};

#[path = "../../../crates/atlas/tests/golden.rs"]
mod golden;

// The vector table (initial stack pointer, reset handler) and a reset
// handler that turns on the FPU's coprocessors before any Rust runs, since
// the hard-float ABI passes `f64` in FPU registers.
global_asm!(
    r#"
    .section .vector_table, "a"
    .word _stack_top
    .word reset

    .section .text.reset
    .global reset
    .type reset, %function
    .thumb_func
reset:
    ldr r0, =0xE000ED88
    ldr r1, [r0]
    orr r1, r1, #(0xF << 20)
    str r1, [r0]
    dsb
    isb
    bl run
    b .
"#
);

/// Semihosting operation `op` with parameter `arg`.
fn semihost(op: usize, arg: usize) {
    // SAFETY: `bkpt 0xAB` traps to the debugger (QEMU), which reads r0 and
    // r1 and writes a result to r0; no memory is touched but `arg`'s.
    unsafe { asm!("bkpt 0xAB", inout("r0") op => _, in("r1") arg, options(nostack)) };
}

/// A line of output, through a NUL-terminated buffer (`SYS_WRITE0`).
struct Line {
    buffer: [u8; 256],
    len: usize,
}

impl Line {
    fn new() -> Self {
        Self {
            buffer: [0; 256],
            len: 0,
        }
    }

    fn text(mut self, text: &str) -> Self {
        for &byte in text.as_bytes() {
            if self.len < self.buffer.len() - 2 {
                self.buffer[self.len] = byte;
                self.len += 1;
            }
        }
        self
    }

    fn hex(self, value: u64) -> Self {
        let mut digits = [0u8; 18];
        digits[0] = b'0';
        digits[1] = b'x';
        for (i, digit) in digits[2..].iter_mut().enumerate() {
            let nibble = (value >> (60 - 4 * i)) & 0xF;
            *digit = b"0123456789abcdef"[nibble as usize];
        }
        self.text(core::str::from_utf8(&digits).unwrap_or("?"))
    }

    fn print(mut self) {
        self.buffer[self.len] = b'\n';
        self.buffer[self.len + 1] = 0;
        semihost(0x04, self.buffer.as_ptr() as usize);
    }
}

#[unsafe(no_mangle)]
extern "C" fn run() -> ! {
    let cases = golden::cases();
    let mut failures = 0;
    for case in &cases {
        if case.value.to_bits() != case.bits {
            failures += 1;
            Line::new()
                .text("MISMATCH ")
                .text(case.name)
                .text(": got ")
                .hex(case.value.to_bits())
                .text(", pinned ")
                .hex(case.bits)
                .print();
        }
    }
    let summary = if failures == 0 {
        "arm-golden: all cases hold"
    } else {
        "arm-golden: FAILED"
    };
    Line::new().text(summary).print();
    // SYS_EXIT: ADP_Stopped_ApplicationExit exits QEMU with status 0, any
    // other reason with 1.
    semihost(0x18, if failures == 0 { 0x20026 } else { 0x20024 });
    loop {}
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    Line::new().text("arm-golden: panicked").print();
    semihost(0x18, 0x20024);
    loop {}
}
