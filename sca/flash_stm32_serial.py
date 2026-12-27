"""Flash an external STM32F030F4P6 core board through its ROM serial bootloader (USART1, PA9/PA10) with any
3.3 V-compatible USB-serial adapter, reusing ChipWhisperer's own STM32 bootloader code. UNTESTED on hardware so far.

Why not through the Nano: ChipWhisperer's programmer enters the bootloader by driving BOOT0 (PDIC) and nRST,
which the Nano shares with its own on-board STM32. Both chips would then answer on the same UART lines.

  1. Disconnect the core board from the Nano (or at least its PA9/PA10 wires).
  2. Adapter TX -> PA10 (chip pin 18), adapter RX <- PA9 (pin 17), GND -> GND; power the board at 3.3 V.
  3. BOOT0 = 1 (jumper/switch on the board), press RESET.
  4. python flash_stm32_serial.py COM7            # default hex: the CWNANO SPECK/SIMON firmware
  5. BOOT0 = 0, reconnect to the Nano.

The bootloader runs on the internal 8 MHz RC oscillator, so no external clock is needed for flashing.
"""
import sys

import serial
from chipwhisperer.hardware.naeusb.programmer_stm32fserial import STM32FSerial

import capture


class PySerialPort:
    """Minimal stand-in for ChipWhisperer's serial object (write accepts str/list/bytes, read returns bytes)."""

    def __init__(self, port, baud=115200):
        self.s = serial.Serial(port, baud, parity=serial.PARITY_EVEN, stopbits=1, timeout=1.0)

    @property
    def timeout(self):                      # ChipWhisperer code reads/sets this in milliseconds
        return self.s.timeout * 1000

    @timeout.setter
    def timeout(self, ms):
        self.s.timeout = max(ms / 1000, 1.0)

    def write(self, data):
        if isinstance(data, str):
            data = data.encode("latin-1")
        self.s.write(bytes(data))

    def read(self, n):
        d = self.s.read(n)
        if len(d) < n:
            raise IOError(f"timeout: wanted {n} bytes, got {len(d)}")
        return d

    def flush(self):
        self.s.reset_input_buffer()

    def close(self):
        self.s.close()


class ManualBootSTM32(STM32FSerial):
    """BOOT0 and reset are set by hand on the board, so these hooks only remind the user."""

    def __init__(self, port):
        super().__init__()
        self._port = port

    def open_port(self, baud=115200):
        self.sp = PySerialPort(self._port, baud)

    def close_port(self):
        if hasattr(self, "sp"):
            self.sp.close()

    def reset(self):
        pass

    def set_boot(self, enter_bootloader):
        pass

    def releaseChip(self):
        pass


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    port = sys.argv[1]
    hexfile = sys.argv[2] if len(sys.argv) > 2 else capture.HEX
    p = ManualBootSTM32(port)
    print("Expecting BOOT0 = 1 and a fresh reset of the core board.")
    ok = p.autoProgram(hexfile, erase=True, verify=True)
    print("done; now set BOOT0 = 0 and reset" if ok else "FAILED (check BOOT0, reset, TX/RX swap, 3.3 V, GND)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
