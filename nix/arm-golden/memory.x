/* QEMU's mps2-an386 (Cortex-M4F): code in SSRAM1 at 0, data in SSRAM2. */
MEMORY
{
  CODE : ORIGIN = 0x00000000, LENGTH = 4M
  RAM  : ORIGIN = 0x20000000, LENGTH = 4M
}

ENTRY(reset);

SECTIONS
{
  .vector_table ORIGIN(CODE) : { KEEP(*(.vector_table)) } > CODE
  .text : { *(.text .text.*) } > CODE
  .rodata : { *(.rodata .rodata.*) } > CODE
  /* QEMU loads these from the ELF and zero-fills .bss, so the binary
     needs no copy loop of its own. */
  .data : { *(.data .data.*) } > RAM
  .bss (NOLOAD) : { *(.bss .bss.* COMMON) } > RAM
  /DISCARD/ : { *(.ARM.exidx .ARM.exidx.* .ARM.extab.*) }
}

_stack_top = ORIGIN(RAM) + LENGTH(RAM);
